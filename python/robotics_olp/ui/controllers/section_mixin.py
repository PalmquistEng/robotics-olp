"""Section mode: controller-side glue between the Section panel and the viewer.

Mixed into :class:`MainController`. Owns the small amount of state
needed to drive the :class:`SectionPanel` and route a single face
click into a new section plane:

* ``_section_mode_active`` — whether the Section toolbar button is
  checked.
* ``_section_pick_face_armed`` — whether the next viewport click should
  be consumed to create a face-aligned section (instead of going
  through the normal selection pipeline).

The :class:`OccViewerSectionMixin` owns the live OCCT clip planes;
this mixin is only about UX: toggling the mode, arming a face pick,
translating panel edits into viewer calls, and rebuilding the panel
state after each change.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from uuid import UUID

from robotics_olp.domain.model.section import SectionSource
from robotics_olp.domain.model.selection import PickMode
from robotics_olp.ui.controllers.measurement_face_anchors import is_planar_face

if TYPE_CHECKING:
    from robotics_olp.domain.model.section import SectionPlaneState

log = logging.getLogger(__name__)

_AXIS_NORMAL_FOR_SOURCE: dict[SectionSource, tuple[float, float, float]] = {
    SectionSource.WORLD_AXIS_X: (1.0, 0.0, 0.0),
    SectionSource.WORLD_AXIS_Y: (0.0, 1.0, 0.0),
    SectionSource.WORLD_AXIS_Z: (0.0, 0.0, 1.0),
}
_AXIS_LABEL_FOR_SOURCE: dict[SectionSource, str] = {
    SectionSource.WORLD_AXIS_X: "World X",
    SectionSource.WORLD_AXIS_Y: "World Y",
    SectionSource.WORLD_AXIS_Z: "World Z",
}


class SectionMixin:
    """Mode toggle + face-pick arming + panel ↔ viewer plumbing."""

    # Initialised lazily in :meth:`_ensure_section_state` so the mixin
    # doesn't need to touch the (already busy) ``MainController.__init__``.

    def _ensure_section_state(self) -> None:
        if not hasattr(self, "_section_mode_active"):
            self._section_mode_active = False
            self._section_pick_face_armed = False
            self._section_name_counter = 0

    # ------------------------------------------------------------------
    # Initial wiring (called from MainController after the UI exists)
    # ------------------------------------------------------------------

    def _connect_section_panel(self) -> None:
        """Hook panel signals to this mixin. Idempotent.

        Called from ``MainController._connect_signals`` (or the
        constructor) once the main window has been built and the
        :class:`SectionPanel` lives on ``self._window.section_panel``.
        """
        self._ensure_section_state()
        panel = getattr(self._window, "section_panel", None)
        if panel is None:
            return
        panel.pick_face_requested.connect(self._on_section_pick_face_clicked)
        panel.create_axis_requested.connect(self._on_section_create_axis)
        panel.clear_all_requested.connect(self._on_section_clear_all)
        panel.section_offset_changed.connect(self._on_section_offset_changed)
        panel.section_flip_requested.connect(self._on_section_flip)
        panel.section_enabled_changed.connect(self._on_section_enabled_changed)
        panel.section_cap_changed.connect(self._on_section_cap_changed)
        panel.section_preview_changed.connect(self._on_section_preview_changed)
        panel.section_remove_requested.connect(self._on_section_remove)

    # ------------------------------------------------------------------
    # Toolbar callback (wired in MainController._connect_signals)
    # ------------------------------------------------------------------

    def _on_section_toggled(self) -> None:
        """Enter / leave Section mode. Mutually exclusive with Measure."""
        self._ensure_section_state()
        active = bool(self._window.action_section_mode.isChecked())
        self._section_mode_active = active

        if active:
            # Turn off Measurement mode so the two don't fight for clicks.
            mact = getattr(self._window, "action_measurement_mode", None)
            if mact is not None and mact.isChecked():
                mact.setChecked(False)
                # Manually invoke the toggle handler since setChecked
                # won't emit ``triggered`` (reserved for user clicks).
                handler = getattr(self, "_on_measurement_toggled", None)
                if handler is not None:
                    handler()
            self._window.widget.statusBar().showMessage(
                "Section mode: pick a flat face or choose an axis. Drag the "
                "offset spinner or type a value to slide the cut.",
                6000,
            )
        else:
            # Disarm any pending face pick on exit.
            self._section_pick_face_armed = False

        swap = getattr(self._window, "set_section_panel_active", None)
        if swap is not None:
            swap(active)
        self._refresh_section_panel()

    # ------------------------------------------------------------------
    # Panel → controller handlers
    # ------------------------------------------------------------------

    def _on_section_pick_face_clicked(self) -> None:
        """Toggle the armed-pick state when the user clicks 'Pick flat face…'."""
        self._ensure_section_state()
        self._section_pick_face_armed = not self._section_pick_face_armed
        panel = getattr(self._window, "section_panel", None)
        if panel is not None:
            panel.set_pick_face_armed(self._section_pick_face_armed)
        if self._section_pick_face_armed:
            self._window.widget.statusBar().showMessage(
                "Section: click a flat (planar) face to create a plane aligned to it.",
                6000,
            )

    def _on_section_create_axis(self, source: SectionSource) -> None:
        normal = _AXIS_NORMAL_FOR_SOURCE.get(source)
        if normal is None:
            return
        center = self._section_scene_center()
        if center is None:
            self._window.widget.statusBar().showMessage(
                "Section: load geometry before creating an axis section.", 3000,
            )
            return
        self._section_name_counter += 1
        sid = self._viewer.add_section(
            origin=center,
            normal=normal,
            name=f"{_AXIS_LABEL_FOR_SOURCE[source]} #{self._section_name_counter}",
            source=source,
        )
        log.debug("Created axis section %s on %s", sid, source)
        self._refresh_section_panel()

    def _on_section_clear_all(self) -> None:
        self._viewer.clear_sections()
        self._refresh_section_panel()

    def _on_section_offset_changed(self, sid: UUID, mm: float) -> None:
        self._viewer.set_section_offset(sid, float(mm))

    def _on_section_flip(self, sid: UUID) -> None:
        self._viewer.flip_section(sid)
        self._refresh_section_panel()

    def _on_section_enabled_changed(self, sid: UUID, on: bool) -> None:
        self._viewer.set_section_enabled(sid, bool(on))

    def _on_section_cap_changed(self, sid: UUID, on: bool) -> None:
        self._viewer.set_section_cap(sid, bool(on))

    def _on_section_preview_changed(self, sid: UUID, show_gizmo: bool) -> None:
        """Show / hide the translucent plane gizmo (the "OK" toggle).

        Flipping this only affects the visual indicator — clipping and
        cap fill remain governed by ``enabled`` and ``cap_on``.
        """
        self._viewer.set_section_preview_visible(sid, bool(show_gizmo))
        self._refresh_section_panel()

    def _on_section_remove(self, sid: UUID) -> None:
        self._viewer.remove_section(sid)
        self._refresh_section_panel()

    # ------------------------------------------------------------------
    # Viewport pick interception (runs before SelectionMixin)
    # ------------------------------------------------------------------

    def _on_pick(self, px: int, py: int) -> None:  # type: ignore[override]
        self._ensure_section_state()
        if self._section_mode_active and self._section_pick_face_armed:
            if self._handle_section_face_pick(int(px), int(py)):
                return
            # Empty click while armed: disarm and fall through so the
            # user isn't stuck.
            self._section_pick_face_armed = False
            panel = getattr(self._window, "section_panel", None)
            if panel is not None:
                panel.set_pick_face_armed(False)
        super()._on_pick(px, py)  # type: ignore[misc]

    def _handle_section_face_pick(self, px: int, py: int) -> bool:
        """Resolve a click into a planar-face section. Returns True on success."""
        viewer = self._viewer
        try:
            viewer.sync_ais_pick_at(px, py)
        except (AttributeError, TypeError, RuntimeError):
            pass
        pick = viewer.pick_topology_priority()
        if pick is None or pick.mode != PickMode.FACE:
            self._window.widget.statusBar().showMessage(
                "Section: click a planar face — edges / vertices / curved "
                "surfaces can't define a plane.",
                4000,
            )
            return False

        # Stamp the precise click point so ``_pick_anchor_world`` lands
        # where the user clicked, not at the face centroid. Mirrors the
        # measurement face-pick flow.
        if pick.pick_world_point is None:
            ray_hit = None
            hit_fn = getattr(viewer, "face_pick_world_hit", None)
            if hit_fn is not None:
                try:
                    ray_hit = hit_fn(pick, int(px), int(py))
                except (AttributeError, TypeError, RuntimeError):
                    ray_hit = None
            if ray_hit is None:
                fallback = getattr(viewer, "picked_world_point", None)
                if fallback is not None:
                    try:
                        ray_hit = fallback(int(px), int(py))
                    except (AttributeError, TypeError, RuntimeError):
                        ray_hit = None
            if ray_hit is not None:
                pick = pick.model_copy(update={"pick_world_point": ray_hit})

        face_info = self._face_surface_world(pick)  # type: ignore[attr-defined]
        if not is_planar_face(face_info) or face_info.plane_normal is None:
            self._window.widget.statusBar().showMessage(
                "Section: that face isn't planar — pick a flat face.",
                4000,
            )
            return False

        inst = self._find_instance(pick.instance_id)  # type: ignore[attr-defined]
        if inst is None:
            return False
        origin = self._pick_anchor_world(inst, pick)  # type: ignore[attr-defined]
        if origin is None:
            # Fall back to the face's plane_point if _pick_anchor_world
            # doesn't resolve (rare).
            origin = getattr(face_info, "plane_point", None)
        if origin is None:
            return False

        part_name = (
            (inst.part.metadata.name if inst.part.metadata else None)
            or "Face"
        )
        self._section_name_counter += 1
        sid = self._viewer.add_section(
            origin=origin,
            normal=face_info.plane_normal,
            name=f"{part_name} #{self._section_name_counter}",
            source=SectionSource.FACE,
            ref_pick=pick,
        )
        log.debug("Created face section %s on %s", sid, part_name)

        # One-shot: disarm after a successful pick.
        self._section_pick_face_armed = False
        panel = getattr(self._window, "section_panel", None)
        if panel is not None:
            panel.set_pick_face_armed(False)
        self._refresh_section_panel()
        self._window.widget.statusBar().showMessage(
            f"Section created from face on '{part_name}'.", 3000,
        )
        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _section_scene_center(self) -> tuple[float, float, float] | None:
        """Center of currently visible (or whole-scene) bbox in world space."""
        viewer = self._viewer
        center_fn = getattr(viewer, "_isolation_visible_bbox_center_world", None)
        if center_fn is not None:
            try:
                pnt = center_fn()
                if pnt is not None:
                    return (float(pnt.X()), float(pnt.Y()), float(pnt.Z()))
            except (AttributeError, TypeError, RuntimeError):
                pass
        bbox_fn = getattr(viewer, "_scene_bbox_center_and_diag", None)
        if bbox_fn is not None:
            try:
                result = bbox_fn()
                if result is not None:
                    center, _diag = result
                    return center
            except (AttributeError, TypeError, RuntimeError):
                pass
        return None

    def _refresh_section_panel(self) -> None:
        panel = getattr(self._window, "section_panel", None)
        if panel is None:
            return
        sections: list[SectionPlaneState] = self._viewer.list_sections()
        panel.set_sections(sections)
