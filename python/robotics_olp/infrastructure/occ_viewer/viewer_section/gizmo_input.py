"""Mouse hit-testing and drag/release routing for the section-translation gizmo. Called from :class:`OccViewport` mouse handlers."""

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


class OccViewerSectionGizmoInputMixin:
    """``section_gizmo_hit_test`` / ``section_gizmo_active`` / ``section_gizmo_press`` / ``section_gizmo_drag`` / ``section_gizmo_release`` / ``section_gizmo_cancel``."""

    def section_gizmo_hit_test(
        self, px: int, py: int,
    ) -> UUID | None:
        """Return the section id of the translation handle under the cursor.

        Returns ``None`` when no handle is within
        :data:`_GIZMO_HIT_TOLERANCE_PX` of the cursor; the viewport
        can then fall back to its normal orbit / pick behaviour.

        Only sections that are *both* enabled and preview-visible
        participate — a hidden gizmo must not steal mouse events.
        """
        planes = self._ensure_section_planes()
        if not planes:
            return None
        view = self._viewport.view
        best: tuple[float, UUID] | None = None
        fpx, fpy = float(px), float(py)
        for sid, entry in planes.items():
            state = entry.state
            if not (state.enabled and state.preview_visible):
                continue
            gz = entry.gizmo
            if gz.translate_ais is None:
                continue

            center = gz.center_world
            n = gz.n_axis_world
            length = gz.arrow_len
            try:
                # Single arrow shaft from ``center`` along ``-N`` —
                # mirrors the geometry built in
                # :meth:`_build_translate_handle_shape`.
                p_tip = _v3_sub(center, _v3_scale(n, length))
                sx, sy = view.Convert(float(center[0]), float(center[1]), float(center[2]))
                ex, ey = view.Convert(float(p_tip[0]), float(p_tip[1]), float(p_tip[2]))
                d_translate = _segment_distance_px(
                    fpx, fpy, float(sx), float(sy), float(ex), float(ey),
                )
            except (AttributeError, TypeError, RuntimeError, ValueError):
                continue
            if d_translate < _GIZMO_HIT_TOLERANCE_PX:
                if best is None or d_translate < best[0]:
                    best = (d_translate, sid)
        if best is None:
            return None
        return best[1]

    def section_gizmo_active(self) -> bool:
        """True while a gizmo drag is in progress.

        ``OccViewport`` queries this to know whether a
        ``mouseMoveEvent`` should be routed to the gizmo or fall
        through to camera orbit.
        """
        return getattr(self, "_section_drag", None) is not None

    def section_gizmo_press(self, px: int, py: int) -> bool:
        """Begin a translation drag if the cursor is on the handle.

        We do *not* re-anchor: the drag mutates ``state.offset_mm``
        only, leaving ``state.origin`` and ``state.normal`` fixed at
        whatever reference surface produced the section. That way
        the offset spinner in the side panel always reads "signed
        perpendicular distance from the reference plane" — both
        when typed and when dragged with the gizmo.
        """
        sid = self.section_gizmo_hit_test(px, py)
        if sid is None:
            return False
        entry = self._ensure_section_planes().get(sid)
        if entry is None:
            return False
        ray = self.screen_ray_world(int(px), int(py))
        if ray is None:
            return False
        ray_o, ray_d = ray
        # Drag axis = reference normal (unflipped). offset_mm
        # already slides along the reference normal in
        # :meth:`_effective_origin`, so deltas in ``t`` map directly
        # to deltas in ``offset_mm``.
        n_ref = _normalize_vec3(entry.state.normal)
        pivot = self._effective_origin(entry.state)
        t = _closest_param_on_axis_to_ray(pivot, n_ref, ray_o, ray_d)
        if t is None:
            return False
        self._section_drag = _SectionDrag(
            sid=sid,
            pivot_world=pivot,
            n_world=n_ref,
            press_t=float(t),
            press_offset_mm=float(entry.state.offset_mm),
        )
        # The cap reflects the *previous* plane position; leaving it
        # on screen during the drag makes the user think the section
        # hasn't moved. Drop the cap (and any debug edges) right away
        # — :meth:`section_gizmo_release` rebuilds them at the new
        # plane on mouse-up.
        self._remove_cap_ais(entry)
        self._remove_debug_edges_ais(entry)
        # Cancel any debounced rebuild that might fire mid-drag; the
        # release handler will issue a fresh one.
        pending = getattr(self, "_cap_rebuild_pending", None)
        if pending is not None:
            pending.discard(sid)
        self._redraw_view()
        return True

    def section_gizmo_drag(self, px: int, py: int) -> None:
        """Update ``state.offset_mm`` from the cursor position.

        Only the fast pose pipeline runs here: clip-plane equation,
        ghost-plane refresh, and gizmo handle reposition. The
        expensive cap-fill rebuild is deferred to
        :meth:`section_gizmo_release` so dragging stays smooth even
        on big assemblies.
        """
        drag = getattr(self, "_section_drag", None)
        if drag is None:
            return
        entry = self._ensure_section_planes().get(drag.sid)
        if entry is None:
            self._section_drag = None
            return
        ray = self.screen_ray_world(int(px), int(py))
        if ray is None:
            return
        ray_o, ray_d = ray
        t = _closest_param_on_axis_to_ray(
            drag.pivot_world, drag.n_world, ray_o, ray_d,
        )
        if t is None:
            return
        new_offset = drag.press_offset_mm + (float(t) - drag.press_t)
        entry.state = entry.state.model_copy(
            update={"offset_mm": float(new_offset)},
        )
        self._apply_state_to_clip(entry)
        self._refresh_preview_pose(entry)
        # Reposition the handle so the gizmo follows the cut in
        # real time. Re-derive U/V from the (unchanged) normal so
        # the visual stays canonical on Flip toggles.
        self._rebuild_section_gizmo(entry)
        self._redraw_view()

    def section_gizmo_release(self, px: int, py: int) -> None:
        """End drag: recompute cap fill against the final plane.

        We trigger an *immediate* rebuild (skipping the offset-
        spinner debounce) because the user just let go: there's no
        further input expected and they'd notice a 150 ms cap-fill
        lag more than they noticed the smooth-drag savings while
        moving the mouse.
        """
        drag = getattr(self, "_section_drag", None)
        if drag is None:
            return
        self._section_drag = None
        # Run a final pose update so the release click position is
        # reflected even if the move events stopped a frame early.
        entry = self._ensure_section_planes().get(drag.sid)
        if entry is None:
            return
        if entry.state.cap_on and entry.state.enabled:
            # Cancel any pending debounced rebuild for this section
            # so we don't end up rebuilding twice.
            pending = getattr(self, "_cap_rebuild_pending", None)
            if pending is not None:
                pending.discard(drag.sid)
            self._rebuild_cap_ais_for_section(entry)
        # Other sections' caps were trimmed against this section's
        # *previous* plane while the gizmo was being dragged; without
        # rebuilding them their BRep topology stays stale (a cap edge
        # along the old cut position lingers on screen).
        self._schedule_cap_rebuild_for_other_sections(drag.sid)
        self._redraw_view()

    def section_gizmo_cancel(self) -> None:
        """Abort an in-flight drag without rebuilding the cap.

        Called by ``OccViewport`` if the widget loses focus or the
        Escape key is pressed mid-drag — the partial state mutations
        already happened so there's nothing to undo, but we don't
        want to charge the user a full cap rebuild for a discarded
        edit. They can move the gizmo again to commit.
        """
        self._section_drag = None

    # ------------------------------------------------------------------
    # Cross-section cap AIS (user-drawn fill for the cut surface)
    # ------------------------------------------------------------------
