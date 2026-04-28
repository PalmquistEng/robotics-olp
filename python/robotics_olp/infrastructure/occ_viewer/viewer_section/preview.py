"""Translucent ghost rectangle showing the cut orientation. Built once per state change, location-only updated on drag."""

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


class OccViewerSectionPreviewMixin:
    """``_rebuild_preview_ais`` / ``_refresh_preview_pose`` / ``_remove_preview_ais`` / ``_configure_preview_material``."""

    def _configure_preview_material(
        self, ais: AIS_Shape, cfg: "ViewerSectionConfig",
    ) -> None:
        """Force shaded translucent rendering on the preview AIS.

        Sets a fresh ``Graphic3d_MaterialAspect`` with the preview
        color *and* the transparency value in its own material
        channel. Using the material (not just ``ctx.SetTransparency``)
        is what makes the ghost actually render translucent on every
        OCCT path — SetTransparency alone is ignored for shapes that
        haven't built their shading aspect yet.
        """
        alpha = float(cfg.preview_color[3])
        transparency = max(0.0, min(0.95, 1.0 - alpha))
        color_q = _rgba_to_quantity(cfg.preview_color)
        try:
            mat = Graphic3d_MaterialAspect(_NMat.Graphic3d_NOM_PLASTIC)
            mat.SetAmbientColor(color_q)
            mat.SetDiffuseColor(color_q)
            mat.SetSpecularColor(Quantity_Color(0.0, 0.0, 0.0, Quantity_TOC_RGB))
            mat.SetTransparency(transparency)
            ais.SetMaterial(mat)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("preview material set failed", exc_info=True)
        try:
            ais.SetColor(color_q)
        except (TypeError, RuntimeError, AttributeError):
            pass
        try:
            ais.SetTransparency(transparency)
        except (TypeError, RuntimeError, AttributeError):
            pass

    def _rebuild_preview_ais(self, entry: _SectionEntry) -> None:
        """Rebuild the translucent preview face for *entry* in place."""
        cfg = self._section_config()
        ctx = self._viewport.context

        self._remove_preview_ais(entry)

        if _SKIP_PREVIEW:
            log.info(
                "section: ROBOTICS_OLP_NO_PREVIEW set — skipping preview AIS "
                "to isolate cap rendering",
            )
            return

        # User committed this section ("OK" in the panel) — keep the
        # clip + cap live but don't draw the gizmo. They can bring it
        # back via the same toggle.
        if not entry.state.preview_visible:
            return

        if not entry.scene_bbox_corners:
            entry.scene_bbox_corners = self._scene_bbox_corners()
        if not entry.scene_bbox_corners:
            return
        # Cache corners on the viewer for :meth:`_effective_preview_pln`'s
        # ε-scale heuristic; cleared automatically when load_assembly
        # walks the scene next.
        self._cached_bbox_corners = entry.scene_bbox_corners

        # Size the face from the clip-plane's own frame (so u/v are
        # consistent with the bounds calculation), then shift the
        # whole face into the kept half-space for display.
        clip_pln = self._effective_pln(entry.state)
        bounds = self._preview_face_bounds(entry, clip_pln)
        if bounds is None:
            return
        umin, umax, vmin, vmax = bounds
        preview_pln = self._effective_preview_pln(entry.state)
        try:
            face = BRepBuilderAPI_MakeFace(preview_pln, umin, umax, vmin, vmax).Face()
        except (RuntimeError, TypeError):
            log.debug("preview face build failed", exc_info=True)
            return

        ais = AIS_Shape(face)
        try:
            border = Prs3d_LineAspect(
                _rgba_to_quantity(cfg.preview_border_color),
                Aspect_TOL_SOLID,
                float(cfg.preview_border_px),
            )
            drawer = ais.Attributes()
            drawer.SetFaceBoundaryDraw(True)
            drawer.SetFaceBoundaryAspect(border)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("preview border set failed", exc_info=True)

        # Display in shaded mode *first*: transparency is read from the
        # shading aspect's material, which only exists after the first
        # shaded compute. Setting material + transparency before
        # Display is silently ignored on several OCCT versions.
        try:
            ctx.Display(ais, AIS_Shaded, 0, False)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("preview AIS Display failed", exc_info=True)
            return

        self._configure_preview_material(ais, cfg)
        try:
            ctx.Redisplay(ais, False)
        except (TypeError, RuntimeError, AttributeError):
            pass
        try:
            ctx.Deactivate(ais)   # user shouldn't be able to pick the ghost plane
        except (TypeError, RuntimeError, AttributeError):
            pass
        try:
            ais.SetVisible(entry.state.enabled)
        except (AttributeError, TypeError, RuntimeError):
            pass
        entry.preview_ais = ais
        # Build (or rebuild) the manipulator on top of the ghost
        # plane so the user can grab a handle without first picking
        # a face / spinner. Hidden when ``preview_visible`` is off
        # via the panel's "OK" toggle.
        self._rebuild_section_gizmo(entry)

    def _refresh_preview_pose(self, entry: _SectionEntry) -> None:
        """Update the preview's shape in place when only offset/flip changed."""
        if entry.preview_ais is None:
            self._rebuild_preview_ais(entry)
            return
        clip_pln = self._effective_pln(entry.state)
        bounds = self._preview_face_bounds(entry, clip_pln)
        if bounds is None:
            self._rebuild_preview_ais(entry)
            return
        umin, umax, vmin, vmax = bounds
        preview_pln = self._effective_preview_pln(entry.state)
        try:
            face = BRepBuilderAPI_MakeFace(
                preview_pln, umin, umax, vmin, vmax,
            ).Face()
            entry.preview_ais.SetShape(face)
            self._viewport.context.Redisplay(entry.preview_ais, False)
        except (RuntimeError, TypeError, AttributeError):
            log.debug("preview pose refresh failed", exc_info=True)
        # Keep the manipulator handles aligned with the ghost plane
        # whenever the spinner / Flip button moves the cut, so the
        # user can keep dragging from the panel and the gizmo
        # interchangeably.
        if entry.gizmo.translate_ais is not None:
            self._rebuild_section_gizmo(entry)

    def _remove_preview_ais(self, entry: _SectionEntry) -> None:
        # Manipulator handles share the same lifetime as the ghost
        # plane — drop them whenever the preview is being torn down
        # so we don't leak AIS objects on each rebuild.
        self._remove_section_gizmo(entry)
        if entry.preview_ais is None:
            return
        try:
            self._viewport.context.Remove(entry.preview_ais, False)
        except (TypeError, RuntimeError, AttributeError):
            pass
        entry.preview_ais = None

    # ------------------------------------------------------------------
    # Interactive translation gizmo
    # ------------------------------------------------------------------
    #
    # A single wireframe arrow along ±N through the plane centre.
    # Dragging slides the plane along its own normal, mutating
    # ``state.offset_mm`` exactly like the side-panel spinner does
    # — both readouts always agree mid-drag.
    #
    # We don't use OCCT's built-in ``AIS_Manipulator`` because it
    # translates an attached AIS via ``ctx.SetLocation`` (fine for
    # moving a part), whereas we need to mutate the *clip-plane
    # equation* every frame and keep the cut live without rebuilding
    # cap geometry. Cap fill is recomputed only on mouse release.
    #
    # Hit-testing is done in screen space (project the arrow segment
    # to pixels and compare cursor distance) so the gizmo's picking
    # is independent of the AIS selector pipeline used by the
    # measurement / selection mixins — a section drag must not
    # collide with whichever AIS mode is currently armed.
