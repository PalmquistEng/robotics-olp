"""Public CRUD API for section planes plus the cap-rebuild scheduler. Owns ``_section_planes`` and the debounced ``_flush_pending_cap_rebuilds`` timer."""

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


class OccViewerSectionStateMixin:
    """``add_section`` / ``remove_section`` / ``set_section_*`` and the debounced ``_schedule_cap_rebuild`` machinery."""

    _section_planes: dict[UUID, _SectionEntry]

    # ------------------------------------------------------------------
    # Config accessor — lazy so existing __init__ doesn't have to change
    # when the config is piped through later.
    # ------------------------------------------------------------------

    def _section_config(self) -> "ViewerSectionConfig":
        cfg = getattr(self, "_section_cfg", None)
        if cfg is not None:
            return cfg
        from robotics_olp.config.models import ViewerSectionConfig
        cfg = ViewerSectionConfig()
        self._section_cfg = cfg
        return cfg

    def set_section_config(self, cfg: "ViewerSectionConfig") -> None:
        """Controller hook to inject the project-level ``ViewerSectionConfig``."""
        self._section_cfg = cfg

    def _ensure_section_planes(self) -> dict[UUID, _SectionEntry]:
        planes = getattr(self, "_section_planes", None)
        if planes is None:
            planes = {}
            self._section_planes = planes
        return planes

    # ------------------------------------------------------------------
    # Cap-rebuild debounce
    # ------------------------------------------------------------------
    #
    # Cap geometry is expensive: ``BRepAlgoAPI_Splitter`` runs once per
    # part, and big assemblies (~1700 parts) cost several hundred
    # milliseconds per rebuild. Dragging the offset slider would
    # otherwise trigger dozens of rebuilds per second. We coalesce all
    # pose updates that arrive within ``_CAP_REBUILD_DELAY_MS`` into a
    # single rebuild, so interactive drag only pays the cap cost once
    # after the user pauses.
    _CAP_REBUILD_DELAY_MS = 150

    def _schedule_cap_rebuild_for_other_sections(
        self, exclude_sid: UUID | None,
    ) -> None:
        """Schedule cap-rebuild for every enabled cap-on section other than *exclude_sid*.

        Each cap is now cut against every *other* active section's
        kept half-space (so the cap's BRep topology matches what the
        user can actually see), which means any add / move / flip /
        enable-toggle / remove of one section invalidates the others'
        cap geometry — they need to be re-cut. Reuses the same
        debounced rebuild path as the primary section so back-to-back
        slider changes coalesce into a single rebuild per affected
        section.
        """
        for sid, entry in self._ensure_section_planes().items():
            if sid == exclude_sid:
                continue
            if not (entry.state.enabled and entry.state.cap_on):
                continue
            self._schedule_cap_rebuild(entry)

    def _schedule_cap_rebuild(self, entry: _SectionEntry) -> None:
        pending = getattr(self, "_cap_rebuild_pending", None)
        if pending is None:
            pending = set()
            self._cap_rebuild_pending = pending
        pending.add(entry.state.id)

        timer = getattr(self, "_cap_rebuild_timer", None)
        if timer is None:
            timer = QTimer()
            timer.setSingleShot(True)
            timer.timeout.connect(self._flush_pending_cap_rebuilds)
            self._cap_rebuild_timer = timer
        timer.start(self._CAP_REBUILD_DELAY_MS)

    def _flush_pending_cap_rebuilds(self) -> None:
        pending = getattr(self, "_cap_rebuild_pending", None) or set()
        self._cap_rebuild_pending = set()
        planes = self._ensure_section_planes()
        for sid in pending:
            entry = planes.get(sid)
            if entry is None:
                continue
            if not (entry.state.enabled and entry.state.cap_on):
                continue
            self._rebuild_cap_ais_for_section(entry)
        self._redraw_view()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_section(
        self,
        *,
        origin: Point3,
        normal: Point3,
        name: str = "Section",
        source: SectionSource = SectionSource.CUSTOM,
        offset_mm: float = 0.0,
        flipped: bool = False,
        cap_on: bool = True,
        enabled: bool = True,
        ref_pick: Any | None = None,
    ) -> UUID:
        """Create a new section plane and display it. Returns its id."""
        nx, ny, nz = _normalize_vec3(normal)
        state = SectionPlaneState(
            name=name,
            source=source,
            origin=(float(origin[0]), float(origin[1]), float(origin[2])),
            normal=(nx, ny, nz),
            offset_mm=float(offset_mm),
            flipped=bool(flipped),
            enabled=bool(enabled),
            cap_on=bool(cap_on),
            ref_pick=ref_pick,
        )
        first_section = not self._ensure_section_planes()
        clip = self._build_clip_plane(state)
        entry = _SectionEntry(state=state, clip=clip)
        planes = self._ensure_section_planes()
        # Attach the new plane to every existing cap AIS so those caps
        # are now also clipped by this new section.
        self._attach_clip_to_existing_caps(entry.clip)
        planes[state.id] = entry
        self._attach_clip_plane_to_view(entry)
        if first_section:
            self._enter_section_render_mode()
        self._log_scene_solid_counts()
        self._rebuild_cap_ais_for_section(entry)
        # Pre-existing caps were cut against the previous (smaller) set
        # of sections; the new plane now also clips them, so their BRep
        # topologies need rebuilding to reflect the multi-section cut.
        self._schedule_cap_rebuild_for_other_sections(state.id)
        self._rebuild_preview_ais(entry)
        self._redraw_view()
        return state.id

    def list_sections(self) -> list[SectionPlaneState]:
        """Snapshot of current section states (stable order: insertion)."""
        return [e.state for e in self._ensure_section_planes().values()]

    def set_section_offset(self, sid: UUID, mm: float) -> None:
        self._update_state(sid, lambda s: s.model_copy(update={"offset_mm": float(mm)}))

    def flip_section(self, sid: UUID) -> None:
        self._update_state(
            sid, lambda s: s.model_copy(update={"flipped": not s.flipped}),
        )

    def set_section_flipped(self, sid: UUID, flipped: bool) -> None:
        self._update_state(
            sid, lambda s: s.model_copy(update={"flipped": bool(flipped)}),
        )

    def set_section_enabled(self, sid: UUID, on: bool) -> None:
        self._update_state(
            sid, lambda s: s.model_copy(update={"enabled": bool(on)}),
        )

    def set_section_cap(self, sid: UUID, on: bool) -> None:
        self._update_state(
            sid, lambda s: s.model_copy(update={"cap_on": bool(on)}),
        )

    def set_section_preview_visible(self, sid: UUID, on: bool) -> None:
        """Show / hide the translucent plane-rectangle gizmo for one section.

        Independent of :meth:`set_section_enabled` — clipping and cap
        fill stay live while the gizmo is hidden, giving the user a
        clean section view via the panel's "OK" button.
        """
        self._update_state(
            sid,
            lambda s: s.model_copy(update={"preview_visible": bool(on)}),
        )

    def remove_section(self, sid: UUID) -> None:
        planes = self._ensure_section_planes()
        entry = planes.pop(sid, None)
        if entry is None:
            return
        pending = getattr(self, "_cap_rebuild_pending", None)
        if pending is not None:
            pending.discard(sid)
        self._detach_clip_plane_from_view(entry)
        self._remove_cap_ais(entry)
        self._remove_debug_edges_ais(entry)
        self._remove_preview_ais(entry)
        # Detach the removed section's clip plane from remaining caps —
        # otherwise they'd still be clipped by a section that no longer
        # exists.
        self._detach_clip_from_existing_caps(entry.clip)
        # Remaining caps were cut against this (now-deleted) section's
        # half-space; without rebuilding their BRep topology would stay
        # over-trimmed — visible artefact: a stray inner edge along the
        # removed section's old position.
        self._schedule_cap_rebuild_for_other_sections(None)
        if not planes:
            self._exit_section_render_mode()
        self._redraw_view()

    def clear_sections(self) -> None:
        planes = self._ensure_section_planes()
        # Cache references concrete TopoDS_TShape handles from the
        # outgoing scene; flushing them now releases their C++
        # memory and prevents next-rebuild lookups from matching
        # stale shapes against fresh ones.
        self.invalidate_section_geom_cache()
        if not planes:
            return
        pending = getattr(self, "_cap_rebuild_pending", None)
        if pending is not None:
            pending.clear()
        timer = getattr(self, "_cap_rebuild_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except (AttributeError, RuntimeError):
                pass
        for entry in list(planes.values()):
            self._detach_clip_plane_from_view(entry)
            self._remove_cap_ais(entry)
            self._remove_debug_edges_ais(entry)
            self._remove_preview_ais(entry)
        planes.clear()
        self._exit_section_render_mode()
        self._redraw_view()

    def refresh_section_previews(self) -> None:
        """Re-size plane-preview AIS when the scene bbox might have changed.

        Call after ``load_assembly`` / isolation changes so the ghost
        plane covers the newly visible content. The boolean cross-
        section geometry is rebuilt for the new scene too.
        """
        for entry in self._ensure_section_planes().values():
            self._rebuild_cap_ais_for_section(entry)
            self._rebuild_preview_ais(entry)
        self._redraw_view()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _update_state(
        self,
        sid: UUID,
        mutate,  # Callable[[SectionPlaneState], SectionPlaneState]
    ) -> None:
        planes = self._ensure_section_planes()
        entry = planes.get(sid)
        if entry is None:
            return
        old = entry.state
        new = mutate(old)
        entry.state = new
        self._apply_state_to_clip(entry)
        pose_changed = (
            old.origin != new.origin
            or old.normal != new.normal
            or old.offset_mm != new.offset_mm
            or old.flipped != new.flipped
        )
        if new.cap_on and (pose_changed or not entry.cap_ais):
            # Debounce so dragging the offset slider doesn't trigger
            # a full boolean rebuild per pixel of mouse movement. The
            # GPU clip plane still follows the slider instantly; only
            # the cap-fill geometry waits for the pause.
            self._schedule_cap_rebuild(entry)
        elif not new.cap_on and entry.cap_ais:
            self._remove_cap_ais(entry)
            self._remove_debug_edges_ais(entry)
        # Multi-section topology dependency: any change to this
        # section's plane (pose) or whether it actually clips
        # geometry (enabled toggle) invalidates the cap topology of
        # every *other* enabled section, since each of them was cut
        # against this section's previous half-space.
        if pose_changed or (old.enabled != new.enabled):
            self._schedule_cap_rebuild_for_other_sections(new.id)
        self._set_cap_ais_visible(entry, bool(new.enabled and new.cap_on))
        if (old.origin != new.origin) or (old.normal != new.normal):
            self._rebuild_preview_ais(entry)
        elif old.preview_visible != new.preview_visible:
            # Toggling the OK / Show-plane button: drop or rebuild the
            # gizmo entirely so a hidden one releases its AIS resources
            # and a re-shown one reflects any pose drift since hiding.
            if new.preview_visible:
                self._rebuild_preview_ais(entry)
            else:
                self._remove_preview_ais(entry)
        else:
            self._refresh_preview_pose(entry)
        self._redraw_view()
