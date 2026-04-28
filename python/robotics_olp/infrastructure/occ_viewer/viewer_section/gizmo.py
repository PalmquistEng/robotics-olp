"""Translation manipulator geometry: build, display, rebuild, remove, and visibility for the single-arrow handle that slides the plane along its normal."""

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


class OccViewerSectionGizmoMixin:
    """``_plane_basis_world`` / ``_gizmo_size`` / ``_build_translate_handle_shape`` / ``_display_handle_ais`` / ``_rebuild_section_gizmo`` / ``_remove_section_gizmo`` / ``_set_section_gizmo_visible``."""

    def _plane_basis_world(
        self, state: SectionPlaneState,
    ) -> tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]:
        """Return the world-space gizmo frame ``(C, U, V, N)``.

        ``C`` is the effective plane origin (already includes
        ``offset_mm``); ``N`` is the post-flip unit normal; ``U`` and
        ``V`` are unit in-plane axes chosen deterministically so the
        gizmo doesn't spin under tiny pose changes. ``U`` is taken as
        ``N × ref`` where ``ref`` is whichever world axis is most
        perpendicular to ``N``, which keeps the frame stable across
        the singular zone (``N`` near ``±Z``).
        """
        c = self._effective_origin(state)
        n = self._effective_normal(state)
        # Pick the world reference axis least aligned with N — keeps
        # U well-defined when N is close to one of the world axes.
        ax, ay, az = abs(n[0]), abs(n[1]), abs(n[2])
        if az <= ax and az <= ay:
            ref = (0.0, 0.0, 1.0)
        elif ay <= ax:
            ref = (0.0, 1.0, 0.0)
        else:
            ref = (1.0, 0.0, 0.0)
        u = _v3_unit(_v3_cross(n, ref))
        v = _v3_unit(_v3_cross(n, u))
        return (
            (float(c[0]), float(c[1]), float(c[2])),
            u,
            v,
            (float(n[0]), float(n[1]), float(n[2])),
        )

    def _gizmo_size(self, entry: _SectionEntry) -> float:
        """Return arrow length sized to the scene bbox.

        Scales with the cached scene-bbox diagonal so the gizmo
        stays visible across two orders of magnitude of part sizes
        (small bracket → big assembly). Floor keeps the handle
        clickable on degenerate / empty scenes.
        """
        corners = entry.scene_bbox_corners
        if not corners:
            corners = self._scene_bbox_corners()
            entry.scene_bbox_corners = corners
        if corners:
            xs = [c[0] for c in corners]
            ys = [c[1] for c in corners]
            zs = [c[2] for c in corners]
            diag = (
                (max(xs) - min(xs)) ** 2
                + (max(ys) - min(ys)) ** 2
                + (max(zs) - min(zs)) ** 2
            ) ** 0.5
        else:
            diag = 200.0
        # The arrow pokes ~6 % of the diagonal out each side of the
        # plane — enough to fall outside most cap profiles so it
        # remains pickable without obscuring the section.
        return max(20.0, diag * 0.12)

    def _build_translate_handle_shape(
        self,
        center: tuple[float, float, float],
        n_axis: tuple[float, float, float],
        u_axis: tuple[float, float, float],
        v_axis: tuple[float, float, float],
        length: float,
    ) -> Any | None:
        """Build a wire compound: single arrow along **-N** with V-shaped tip.

        ``+N`` is the kept-half-space direction (per OCCT's clip
        convention), so material is removed along ``-N`` — the
        direction the arrow points. For a face-derived section we set
        ``state.normal`` to the picked face's *inward* direction at
        commit time, which makes ``-N`` come out as the face's outward
        normal (the "surface normal direction" the user reads off the
        picked surface) *and* matches the clipping side that gets
        removed. Flip toggles both together so the invariant
        "arrow == removed-material direction == outward face normal
        when not flipped" holds for any pose.

        Wireframe-only edges keep the manipulator visually consistent
        with the ghost-plane preview; solid cones would force shaded
        display.
        """
        try:
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
            from OCC.Core.TopoDS import TopoDS_Compound
        except ImportError:
            return None
        # Shaft from the plane (``center``) to ``p_tip`` along ``-N``.
        p_tail = center
        p_tip = _v3_sub(center, _v3_scale(n_axis, length))
        tip_back = 0.30 * length
        tip_side_u = 0.10 * length
        tip_side_v = 0.07 * length
        # Tip wings sit a bit *back from* the tip (toward ``+N``, i.e.
        # back toward the plane) and are offset along U / V so the
        # head reads from any viewpoint.
        p_back_u_p = _v3_add(
            _v3_add(p_tip, _v3_scale(u_axis, tip_side_u)),
            _v3_scale(n_axis, tip_back),
        )
        p_back_u_m = _v3_add(
            _v3_sub(p_tip, _v3_scale(u_axis, tip_side_u)),
            _v3_scale(n_axis, tip_back),
        )
        p_back_v_p = _v3_add(
            _v3_add(p_tip, _v3_scale(v_axis, tip_side_v)),
            _v3_scale(n_axis, tip_back),
        )
        p_back_v_m = _v3_add(
            _v3_sub(p_tip, _v3_scale(v_axis, tip_side_v)),
            _v3_scale(n_axis, tip_back),
        )

        comp = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(comp)

        def _add_segment(a: tuple[float, float, float], b: tuple[float, float, float]) -> None:
            try:
                edge = BRepBuilderAPI_MakeEdge(
                    gp_Pnt(*a), gp_Pnt(*b),
                ).Edge()
                builder.Add(comp, edge)
            except (RuntimeError, TypeError):
                log.debug("translate handle edge build failed", exc_info=True)

        _add_segment(p_tail, p_tip)
        _add_segment(p_tip, p_back_u_p)
        _add_segment(p_tip, p_back_u_m)
        _add_segment(p_tip, p_back_v_p)
        _add_segment(p_tip, p_back_v_m)
        return comp

    def _display_handle_ais(
        self,
        shape: Any,
        rgba: tuple[float, float, float, float],
        line_px: float = 3.0,
    ) -> AIS_Shape | None:
        """Wrap *shape* in an AIS_Shape and display it as thick wireframe.

        Handles are wireframe-only and explicitly deactivated for
        AIS picking — the gizmo runs its own screen-space hit-test
        so the shapes must not steal hover / selection.
        """
        if shape is None:
            return None
        ctx = self._viewport.context
        ais = AIS_Shape(shape)
        try:
            ais.SetDisplayMode(AIS_WireFrame)
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            ais.SetColor(_rgba_to_quantity(rgba))
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            ais.SetWidth(float(line_px))
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            ctx.Display(ais, AIS_WireFrame, 0, False)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("gizmo handle Display failed", exc_info=True)
            return None
        try:
            ctx.Deactivate(ais)
        except (TypeError, RuntimeError, AttributeError):
            pass
        # ``ZLayerId_Topmost`` renders on top *and* skips view-level
        # clip planes — without that, half of each handle (the part
        # on the discarded side of the cut) would itself be clipped
        # away by the very section it controls. Falls back to the
        # plain "top" layer on OCCT builds that don't expose Topmost.
        try:
            from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Topmost
            ctx.SetZLayer(ais, Graphic3d_ZLayerId_Topmost)
        except (ImportError, TypeError, RuntimeError, AttributeError):
            try:
                from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Top
                ctx.SetZLayer(ais, Graphic3d_ZLayerId_Top)
            except (ImportError, TypeError, RuntimeError, AttributeError):
                pass
        return ais

    def _rebuild_section_gizmo(self, entry: _SectionEntry) -> None:
        """Rebuild the translation handle for *entry*.

        Called from :meth:`_rebuild_preview_ais` so the gizmo only
        exists when the user has the ghost-plane visible. Hidden
        sections (``preview_visible=False``, the panel's "OK"
        button) keep clipping + cap but no manipulator.
        """
        self._remove_section_gizmo(entry)
        state = entry.state
        if not (state.enabled and state.preview_visible):
            return
        if _SKIP_PREVIEW:
            return
        center, u, v, n = self._plane_basis_world(state)
        arrow_len = self._gizmo_size(entry)
        gz = entry.gizmo
        gz.center_world = center
        gz.u_axis_world = u
        gz.v_axis_world = v
        gz.n_axis_world = n
        gz.arrow_len = arrow_len

        translate_shape = self._build_translate_handle_shape(
            center, n, u, v, arrow_len,
        )
        gz.translate_ais = self._display_handle_ais(
            translate_shape, _GIZMO_TRANSLATE_RGBA, line_px=3.0,
        )

    def _remove_section_gizmo(self, entry: _SectionEntry) -> None:
        ctx = self._viewport.context
        gz = entry.gizmo
        ais = gz.translate_ais
        if ais is not None:
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError, AttributeError):
                pass
            gz.translate_ais = None

    def _set_section_gizmo_visible(
        self, entry: _SectionEntry, visible: bool,
    ) -> None:
        ais = entry.gizmo.translate_ais
        if ais is None:
            return
        try:
            ais.SetVisible(bool(visible))
        except (AttributeError, TypeError, RuntimeError):
            pass

    # ------------------------------------------------------------------
    # Hit-test + drag (called from OccViewport mouse handlers)
    # ------------------------------------------------------------------

