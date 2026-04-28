"""Render-mode push / pop around active sections plus the ``_redraw_view`` helper that forces a hard refresh after a clip-plane equation change. Also owns the diagnostic that reports scene topology counts at section-on time."""

from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from PySide6.QtCore import QTimer

from OCC.Core.AIS import AIS_Shaded, AIS_Shape, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_SOLID
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.Graphic3d import (
    Graphic3d_ClipPlane,
    Graphic3d_MaterialAspect,
)
from OCC.Core.Graphic3d import Graphic3d_NameOfMaterial as _NMat
from OCC.Core.Prs3d import Prs3d_LineAspect
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.part import PartDefinition, PartMetadata
from robotics_olp.domain.model.section import SectionPlaneState, SectionSource

from ._helpers import (
    _CAP_HATCH_ENABLED,
    _DEBUG_SECTION_EDGES,
    _GIZMO_HIT_TOLERANCE_PX,
    _GIZMO_TRANSLATE_RGBA,
    _SKIP_PREVIEW,
    _closest_param_on_axis_to_ray,
    _count_explorer,
    _normalize_vec3,
    _rgba_to_quantity,
    _segment_distance_px,
    _v3_add,
    _v3_cross,
    _v3_dot,
    _v3_norm,
    _v3_scale,
    _v3_sub,
    _v3_unit,
)
from ._types import (
    _CapJob,
    _GizmoHandles,
    _SavedRenderParams,
    _SectionDrag,
    _SectionEntry,
)

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerSectionConfig

log = logging.getLogger(__name__)


class OccViewerSectionRenderModeMixin:
    """``_log_scene_solid_counts`` / ``_enter_section_render_mode`` / ``_exit_section_render_mode`` / ``_redraw_view``."""

    def _log_scene_solid_counts(self) -> None:
        """Summarize shape topology in the scene — solids cap, faces don't.

        We walk ``self._uuid_to_ais`` rather than iterating the OCCT
        context (faster, no API variance) and classify each underlying
        ``TopoDS_Shape`` into solids / shells / compounds-containing-solids
        / other. If the scene has zero solid-like shapes, cap fill
        *cannot* render and the user needs to know it's an import-layer
        issue (STL / GLB / WRL produce open faces, not solids).
        """
        uid_to_ais = getattr(self, "_uuid_to_ais", None)
        if not uid_to_ais:
            return
        try:
            from OCC.Core.TopAbs import (
                TopAbs_COMPOUND,
                TopAbs_SHELL,
                TopAbs_SOLID,
            )
            from OCC.Core.TopExp import TopExp_Explorer
        except ImportError:
            return
        solids = shells = compounds_with_solid = other = 0
        total = 0
        for ais in uid_to_ais.values():
            total += 1
            try:
                shape = ais.Shape()
            except (AttributeError, TypeError, RuntimeError):
                other += 1
                continue
            try:
                stype = shape.ShapeType()
            except (AttributeError, TypeError, RuntimeError):
                other += 1
                continue
            if stype == TopAbs_SOLID:
                solids += 1
            elif stype == TopAbs_SHELL:
                shells += 1
            elif stype == TopAbs_COMPOUND:
                exp = TopExp_Explorer(shape, TopAbs_SOLID)
                if exp.More():
                    compounds_with_solid += 1
                else:
                    other += 1
            else:
                other += 1
        cappable = solids + compounds_with_solid + shells
        log.info(
            "section: scene topology — %d AIS total, cappable=%d "
            "(solids=%d, shells=%d, compounds-with-solid=%d), "
            "non-cappable=%d",
            total, cappable, solids, shells, compounds_with_solid, other,
        )
        if cappable == 0 and total > 0:
            log.warning(
                "section: no cappable shapes in scene — OCCT will clip "
                "geometry but cannot fill the cut because none of the "
                "AIS objects are closed solids or shells (typical for "
                "mesh imports: STL / GLB / WRL / OBJ).",
            )

    def _enter_section_render_mode(self) -> None:
        """Switch view rendering into a cap-compatible configuration.

        OCCT's stencil-based capping is subtly incompatible with a few
        modern rendering features enabled by default in this app:

        * ``TransparencyMethod`` — OIT variants share stencil state
          with their own passes, clobbering cap stencils.
        * ``ToEnableDepthPrepass`` — depth-only prepasses reset the
          stencil cleared value on some drivers, so the cap's counter
          never flips to "inside solid".
        * ``IsShadowEnabled`` — shadow-map passes also use stencil.
        * ``ShadingModel = TOSM_PBR`` — PBR's fragment path in OCCT
          has historically not drawn capping color on macOS GL core
          profile. Switching to ``TOSM_FRAGMENT`` (per-fragment Phong)
          is the standard workaround and draws caps reliably.

        All four are restored verbatim when the last section is gone.
        """
        saved = getattr(self, "_section_saved_params", None)
        if saved is None:
            saved = _SavedRenderParams()
            self._section_saved_params = saved
        if saved.captured:
            return
        view = self._viewport.view
        try:
            params = view.ChangeRenderingParams()
        except (AttributeError, TypeError, RuntimeError):
            log.debug("ChangeRenderingParams failed", exc_info=True)
            return
        try:
            saved.transparency_method = int(params.TransparencyMethod)
            saved.to_enable_depth_prepass = bool(params.ToEnableDepthPrepass)
            saved.is_shadow_enabled = bool(params.IsShadowEnabled)
            try:
                saved.to_enable_alpha_to_coverage = bool(params.ToEnableAlphaToCoverage)
            except AttributeError:
                saved.to_enable_alpha_to_coverage = False
            try:
                saved.shading_model = int(view.ShadingModel())
            except (AttributeError, TypeError, RuntimeError):
                saved.shading_model = 0
            saved.captured = True
        except AttributeError:
            log.debug("RenderingParams attr missing", exc_info=True)
            return
        try:
            from OCC.Core.Graphic3d import Graphic3d_RTM_BLEND_UNORDERED
            params.TransparencyMethod = Graphic3d_RTM_BLEND_UNORDERED
        except (ImportError, AttributeError, TypeError, RuntimeError):
            log.debug("set TransparencyMethod=UNORDERED failed", exc_info=True)
        try:
            params.ToEnableDepthPrepass = False
        except (AttributeError, TypeError):
            pass
        try:
            params.IsShadowEnabled = False
        except (AttributeError, TypeError):
            pass
        try:
            params.ToEnableAlphaToCoverage = False
        except (AttributeError, TypeError):
            pass
        try:
            from OCC.Core.Graphic3d import Graphic3d_TOSM_FRAGMENT
            view.SetShadingModel(Graphic3d_TOSM_FRAGMENT)
        except (ImportError, AttributeError, TypeError, RuntimeError):
            log.debug("SetShadingModel(FRAGMENT) failed", exc_info=True)
        log.info(
            "section: entered cap-compatible render mode "
            "(was: transparency=%s, prepass=%s, shadows=%s, "
            "alpha2cov=%s, shading=%s)",
            saved.transparency_method,
            saved.to_enable_depth_prepass,
            saved.is_shadow_enabled,
            saved.to_enable_alpha_to_coverage,
            saved.shading_model,
        )

    def _exit_section_render_mode(self) -> None:
        """Restore the rendering params saved by :meth:`_enter_section_render_mode`."""
        saved = getattr(self, "_section_saved_params", None)
        if saved is None or not saved.captured:
            return
        view = self._viewport.view
        try:
            params = view.ChangeRenderingParams()
        except (AttributeError, TypeError, RuntimeError):
            return
        try:
            params.TransparencyMethod = saved.transparency_method
        except (AttributeError, TypeError):
            pass
        try:
            params.ToEnableDepthPrepass = saved.to_enable_depth_prepass
        except (AttributeError, TypeError):
            pass
        try:
            params.IsShadowEnabled = saved.is_shadow_enabled
        except (AttributeError, TypeError):
            pass
        try:
            params.ToEnableAlphaToCoverage = saved.to_enable_alpha_to_coverage
        except (AttributeError, TypeError):
            pass
        if saved.shading_model:
            try:
                view.SetShadingModel(saved.shading_model)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("restore SetShadingModel failed", exc_info=True)
        saved.captured = False
        log.info("section: restored original render mode")

    def _redraw_view(self) -> None:
        """Invalidate then redraw so clip-plane updates aren't cached away.

        ``Graphic3d_ClipPlane.SetEquation`` bumps the plane's internal
        modification counter, and a plain ``Redraw`` is *usually*
        enough for the view to pick it up — but on some backends the
        offscreen frame buffer is re-used and we keep seeing the old
        cut. Calling ``Invalidate`` first makes it a hard refresh.
        """
        view = self._viewport.view
        try:
            view.Invalidate()
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            view.Redraw()
        except (AttributeError, TypeError, RuntimeError):
            log.debug("V3d_View.Redraw failed", exc_info=True)
