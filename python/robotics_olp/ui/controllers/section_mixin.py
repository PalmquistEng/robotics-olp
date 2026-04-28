"""Section mode: controller-side glue between the Section panel and the viewer.

Mixed into :class:`MainController`. Owns the small amount of state
needed to drive the :class:`SectionPanel`, arm one-shot plane picks,
and route POI clicks into "slide the active plane through this
point":

* ``_section_mode_active`` — whether the Section toolbar button is
  checked.
* ``_section_pick_face_armed`` — whether the next viewport click(s)
  should be consumed to create a new section plane.
* ``_section_pick_accum`` — in-progress accumulator for multi-click
  plane creation (3 points or 2 straight edges).

When the Pick toggle is armed, clicks dispatch implicitly on the
picked primitive:

* Planar face                  → plane = face plane (1 click).
* Circular / elliptical edge   → plane = circle plane (1 click).
* Straight edge                → accumulate; need 2 non-parallel.
* Vertex / POI                 → accumulate; need 3 non-collinear.

Mixing types resets the opposite branch so the state machine is
always either "building a 3-point plane" or "building a 2-edge
plane".

Hover and POI snapping (vertex / edge mid / arc centre / surface
centre) reuse the Measurement-mode infrastructure
(``_apply_hover_visuals`` / ``_resolve_effective_pick`` /
``_pick_anchor_world``) — same yellow-marker UX in both modes, no
duplicate snap pipeline.

The :class:`OccViewerSectionMixin` owns the live OCCT clip planes;
this mixin is only about UX: toggling the mode, arming a face pick,
translating panel edits into viewer calls, and rebuilding the panel
state after each change.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import UUID

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import CurveType
from robotics_olp.domain.model.section import SectionSource
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.ui.controllers.measurement_face_anchors import is_planar_face
from robotics_olp.ui.controllers.measurement_geometry import (
    transform_direction,
    transform_point,
)

_SUBSHAPE_PICK_MODES: frozenset[PickMode] = frozenset(
    {PickMode.FACE, PickMode.EDGE, PickMode.VERTEX},
)

# Below this magnitude two cross products are considered degenerate
# (parallel directions / collinear points). The cross has units of
# (mm)² for a triangle's edges, so 1e-6 is conservative across the
# millimetre / metre ranges we work with.
_DEGEN_EPS = 1e-6

if TYPE_CHECKING:
    from robotics_olp.domain.model.assembly import ComponentInstance
    from robotics_olp.domain.model.brep_model import Edge as BrepEdge
    from robotics_olp.domain.model.section import SectionPlaneState

log = logging.getLogger(__name__)


@dataclass
class _StraightEdgeRef:
    """A straight edge resolved to a world-space ray."""

    pick: PickResult      # kept so we can re-tint the edge in green
    origin: Point3        # any point on the edge (we use mid_point)
    direction: Point3     # unit-length world-space direction
    instance_name: str    # for naming the resulting plane


@dataclass
class _PointRef:
    """A vertex or POI resolved to a world-space point."""

    pick: PickResult      # kept so we can render a green cross at ``world``
    world: Point3
    label: str            # short user-visible description (e.g. "vertex", "arc center")


@dataclass
class _SectionPickAccum:
    """Selection accumulator for plane creation while ``Pick…`` is armed.

    Only one of ``points`` / ``edges`` is non-empty at a time — clicking
    a primitive of a different kind discards the previous accumulation
    so the user always knows which "branch" of the state machine is in
    progress (3-points vs. 2-edges).
    """

    points: list[_PointRef] = field(default_factory=list)
    edges: list[_StraightEdgeRef] = field(default_factory=list)

    def reset(self) -> None:
        self.points.clear()
        self.edges.clear()

    def is_empty(self) -> bool:
        return not self.points and not self.edges


def _cross(a: Point3, b: Point3) -> Point3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_len(v: Point3) -> float:
    return (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5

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
            self._section_pick_accum = _SectionPickAccum()
            # Picks that defined each section, kept so we can show
            # them in green until the user clicks "OK" (i.e. hides
            # the plane gizmo). One entry per section UUID.
            self._section_kept_picks: dict[
                UUID, list[tuple[PickResult, Point3 | None]],
            ] = {}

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
        # The viewport emits ``section_gizmo_changed`` on every gizmo
        # drag step (and on release). Refresh the panel so the
        # offset spinner mirrors the live ``state.offset_mm`` —
        # the same value the gizmo drives — without polling.
        viewport = getattr(self._window, "viewport", None)
        if viewport is not None:
            sig = getattr(viewport, "section_gizmo_changed", None)
            if sig is not None:
                sig.connect(self._refresh_section_panel)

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
            # Switch the AIS context to global topology picking so
            # hover/pick detect Faces / Edges / Vertices instead of
            # whole instances — exactly the same wiring Measurement
            # mode uses.
            self._viewer.set_measurement_topology_picking(True)
            self._viewer.set_hover_highlight(None)
            # Repaint kept-pick highlights so re-entering Section
            # mode (e.g. after a Measurement-mode detour) shows the
            # green markers again — Measurement may have repurposed
            # the shared anchor pool while we were away.
            self._repaint_section_highlights()
            self._window.widget.statusBar().showMessage(
                "Section mode: pick a face / circle edge / 2 edges / 3 "
                "points to create a plane, or choose an axis. Drag the "
                "offset spinner or the gizmo arrow to slide the cut.",
                6000,
            )
        else:
            # Disarm any pending face pick on exit.
            self._section_pick_face_armed = False
            self._section_pick_accum.reset()
            # Restore default whole-instance AIS picking so Browse
            # mode's instance hover and selection work again.
            self._viewer.set_measurement_topology_picking(False)
            self._viewer.set_hover_highlight(None)
            # Clear any POI snap markers left over from the last hover
            # frame (yellow / white crosses).
            self._viewer.set_snap_hover_and_points(None, [], None)
            # Drop our green pick highlights so they don't bleed into
            # Browse / Measurement mode. Kept picks stay in the
            # internal dict and re-appear on the next Section-mode
            # entry.
            self._viewer.clear_measurement_anchor_highlights()

        swap = getattr(self._window, "set_section_panel_active", None)
        if swap is not None:
            swap(active)
        self._refresh_section_panel()

    # ------------------------------------------------------------------
    # Panel → controller handlers
    # ------------------------------------------------------------------

    def _on_section_pick_face_clicked(self) -> None:
        """Toggle the armed-pick state when the user clicks 'Pick…'."""
        self._ensure_section_state()
        self._section_pick_face_armed = not self._section_pick_face_armed
        self._section_pick_accum.reset()
        panel = getattr(self._window, "section_panel", None)
        if panel is not None:
            panel.set_pick_face_armed(self._section_pick_face_armed)
        # Drop accumulator highlights (kept-section ones survive).
        self._repaint_section_highlights()
        if self._section_pick_face_armed:
            self._show_section_status(
                "Section: " + self._section_creation_status_hint(), 8000,
            )
        else:
            self._show_section_status("Section: pick cancelled.", 2500)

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
        self._section_kept_picks.clear()
        self._refresh_section_panel()
        self._repaint_section_highlights()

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

        The green selection-pick markers tied to this section also
        ride along: hidden when the user clicks OK (clean section
        view), restored when they click Show plane.
        """
        self._viewer.set_section_preview_visible(sid, bool(show_gizmo))
        self._refresh_section_panel()
        self._repaint_section_highlights()

    def _on_section_remove(self, sid: UUID) -> None:
        self._viewer.remove_section(sid)
        self._section_kept_picks.pop(sid, None)
        self._refresh_section_panel()
        self._repaint_section_highlights()

    # ------------------------------------------------------------------
    # Viewport pick / hover interception (runs before SelectionMixin)
    # ------------------------------------------------------------------

    def _on_hover(self, px: int, py: int) -> None:  # type: ignore[override]
        """Section-mode hover: Faces / Edges / Vertices + POI markers.

        Reuses the Measurement-mode hover machinery so the user gets
        the same yellow boundary highlight + white POI crosses
        (mid-edge, arc-centre, face-centre). Whole-instance hover (the
        "entire part glows" behaviour from Browse mode) stays
        suppressed — the AIS context only exposes Face / Edge / Vertex
        modes while section mode is active.

        ``_apply_hover_visuals`` reads ``_measurement_first_pick`` (we
        leave it ``None``, so no anchor-suppression kicks in) and
        writes ``_measurement_visual_hr``; both are harmless to share
        between the two modes.
        """
        self._ensure_section_state()
        if not self._section_mode_active:
            super()._on_hover(px, py)  # type: ignore[misc]
            return
        if self._window.viewport.is_navigating:
            return
        apply_visuals = getattr(self, "_apply_hover_visuals", None)
        if apply_visuals is not None:
            apply_visuals(int(px), int(py))
            return
        # Fallback (measurement mixin missing — shouldn't happen): basic
        # sub-item-only highlight, no POI markers.
        viewer = self._viewer
        result: PickResult | None = viewer.pick_topology_priority()
        if result is not None and result.mode in _SUBSHAPE_PICK_MODES:
            viewer.set_hover_highlight(result)
        else:
            viewer.set_hover_highlight(None)

    def _on_hover_clear(self) -> None:  # type: ignore[override]
        self._ensure_section_state()
        if self._section_mode_active:
            self._viewer.set_hover_highlight(None)
            self._viewer.set_snap_hover_and_points(None, [], None)
            return
        super()._on_hover_clear()  # type: ignore[misc]

    def _on_pick(self, px: int, py: int) -> None:  # type: ignore[override]
        self._ensure_section_state()
        if self._section_mode_active:
            # Section mode mirrors Measurement mode: clicks NEVER
            # promote into "select this whole instance".
            #
            # Three cases handled here, in priority order:
            #   * Armed → the next click creates a face-aligned
            #     section (existing flow). A miss disarms and the
            #     click is still swallowed.
            #   * Active section exists (gizmo visible) → the click
            #     resolves to a snapped world point (vertex, edge mid,
            #     arc centre, face centre, or arbitrary face hit) and
            #     slides the active plane along its reference normal
            #     so it passes through that point. Same orientation,
            #     just a translation.
            #   * Otherwise → swallow the click. Use the "Pick flat
            #     face…" button or an axis shortcut to make a plane
            #     before clicks become draggable.
            if self._section_pick_face_armed:
                self._handle_section_creation_pick(int(px), int(py))
                return
            self._handle_section_translate_pick(int(px), int(py))
            return
        super()._on_pick(px, py)  # type: ignore[misc]

    def _handle_section_translate_pick(self, px: int, py: int) -> bool:
        """Click → slide the active section plane through the picked POI.

        Resolution priority (matches Measurement-mode hover):
          1. Vertex / edge-mid / arc-centre / face-centre POI snap.
          2. Exact ray-hit world point on a Face (anywhere on the
             surface, not just the centre).
          3. Ray-pick fallback for Edge clicks away from the snap
             radius (point on the edge / nearest geometry under the
             cursor).

        Returns True iff a translation happened. Either way the click
        is considered consumed by section mode (no fall-through to
        instance selection).
        """
        sid = self._active_section_id()
        if sid is None:
            return False
        viewer = self._viewer
        try:
            viewer.sync_ais_pick_at(int(px), int(py))
        except (AttributeError, TypeError, RuntimeError):
            pass
        resolve = getattr(self, "_resolve_effective_pick", None)
        find_inst = getattr(self, "_find_instance", None)
        anchor_fn = getattr(self, "_pick_anchor_world", None)

        world_pt: tuple[float, float, float] | None = None
        if resolve is not None and find_inst is not None and anchor_fn is not None:
            pick = resolve(int(px), int(py))
            if pick is not None and pick.mode != PickMode.INSTANCE:
                # Stamp the precise click point for FACE picks (when
                # not on the surface-centre snap radius) so the plane
                # lands exactly under the cursor.
                if pick.mode == PickMode.FACE and pick.pick_world_point is None:
                    ray_hit_fn = getattr(self, "_face_ray_hit_world", None)
                    ray_hit = (
                        ray_hit_fn(pick, int(px), int(py))
                        if ray_hit_fn is not None else None
                    )
                    if ray_hit is not None:
                        pick = pick.model_copy(
                            update={"pick_world_point": ray_hit},
                        )
                inst = find_inst(pick.instance_id)
                if inst is not None:
                    world_pt = anchor_fn(inst, pick)

        # Edge clicks (and any other case where the anchor resolver
        # bows out, e.g. EDGE mode without a POI snap) fall back to
        # the raw ray-hit point under the cursor — that's the closest
        # thing to "the point the user clicked on" for non-POI hits.
        if world_pt is None:
            ray_fn = getattr(viewer, "picked_world_point", None)
            if ray_fn is not None:
                try:
                    world_pt = ray_fn(int(px), int(py))
                except (AttributeError, TypeError, RuntimeError):
                    world_pt = None

        if world_pt is None:
            return False
        return self._translate_section_to_world_point(sid, world_pt)

    def _active_section_id(self) -> UUID | None:
        """The section whose preview gizmo is currently visible.

        If multiple sections still have their gizmos showing (the user
        hasn't clicked OK on them yet), the most recently-created one
        wins — that's the one the user is actively editing. After
        pressing OK the section becomes "frozen" and clicks no longer
        translate it; hover snaps still work, they just have nowhere
        to go.
        """
        sections: list[SectionPlaneState] = self._viewer.list_sections()
        for state in reversed(sections):
            if getattr(state, "preview_visible", True):
                return state.id
        return None

    def _translate_section_to_world_point(
        self, sid: UUID, world_point: tuple[float, float, float],
    ) -> bool:
        """Slide section ``sid`` along its reference normal through ``world_point``.

        Orientation (``state.normal``) and reference origin
        (``state.origin``) are preserved; only ``offset_mm`` is
        rewritten so the effective plane equation
        ``normal · (P − (origin + offset_mm * normal)) = 0`` passes
        through ``world_point``.
        """
        sections = {s.id: s for s in self._viewer.list_sections()}
        state = sections.get(sid)
        if state is None:
            return False
        nx, ny, nz = state.normal
        ox, oy, oz = state.origin
        nlen = (nx * nx + ny * ny + nz * nz) ** 0.5
        if nlen <= 1e-12:
            return False
        # Project (P - origin) onto normal in millimetres — same
        # convention the offset spinner / gizmo drag use.
        new_offset = (
            (world_point[0] - ox) * nx
            + (world_point[1] - oy) * ny
            + (world_point[2] - oz) * nz
        ) / nlen
        self._viewer.set_section_offset(sid, float(new_offset))
        self._refresh_section_panel()
        return True

    # ==================================================================
    # Plane creation: implicit dispatch on the picked primitive.
    #
    # Cases the user can trigger while the Pick… button is armed:
    #
    # 1. Planar face                → plane = face plane.
    # 2. Circular / elliptical edge → plane = circle's plane (centre,
    #    normal = circle axis).
    # 3. Three vertices / POIs      → plane through the three points
    #    (must not be collinear).
    # 4. Two straight edges         → plane orthogonal to (d1 × d2);
    #    edges must not be parallel.
    #
    # Faces and circular edges fire immediately; line edges and points
    # accumulate in ``self._section_pick_accum`` until enough is
    # gathered. Mixing types (e.g. two points + one edge) discards the
    # opposite branch so the state machine is always either "building
    # a 3-point plane" or "building a 2-edge plane".
    # ==================================================================

    def _handle_section_creation_pick(self, px: int, py: int) -> None:
        """Route an armed click to the correct plane-creation strategy."""
        viewer = self._viewer
        try:
            viewer.sync_ais_pick_at(int(px), int(py))
        except (AttributeError, TypeError, RuntimeError):
            pass

        resolve = getattr(self, "_resolve_effective_pick", None)
        pick = resolve(int(px), int(py)) if resolve is not None else None

        if pick is None or pick.mode == PickMode.INSTANCE:
            # Empty click: reset the in-progress accumulation so the
            # next click starts a fresh state machine. We stay armed
            # so the user can keep trying without re-pressing the
            # button.
            self._section_pick_accum.reset()
            self._repaint_section_highlights()
            self._show_section_status(
                "Section: nothing under the cursor. " + self._section_creation_status_hint(),
            )
            return

        find_inst = getattr(self, "_find_instance", None)
        inst = find_inst(pick.instance_id) if find_inst is not None else None
        if inst is None:
            self._show_section_status(
                "Section: couldn't resolve the picked instance.",
            )
            return

        if pick.mode == PickMode.FACE:
            self._try_create_section_from_face(pick, inst, int(px), int(py))
            return

        if pick.mode == PickMode.EDGE and pick.edge_index is not None:
            self._handle_section_edge_pick(pick, inst)
            return

        # Vertex or POI snap → accumulate as a point for the 3-point
        # plane branch.
        if pick.mode in (PickMode.VERTEX, PickMode.POI):
            self._handle_section_point_pick(pick, inst)
            return

        self._show_section_status(
            "Section: this primitive can't define a plane.",
        )

    # ------------------------------------------------------------------
    # Per-case dispatch
    # ------------------------------------------------------------------

    def _try_create_section_from_face(
        self,
        pick: PickResult,
        inst: ComponentInstance,
        px: int,
        py: int,
    ) -> None:
        """Case 1: planar face → plane = face plane."""
        viewer = self._viewer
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
            self._show_section_status(
                "Section: that face isn't planar — pick a flat face, "
                "circular edge, 2 edges, or 3 points.",
            )
            return

        origin = self._pick_anchor_world(inst, pick)  # type: ignore[attr-defined]
        if origin is None:
            origin = getattr(face_info, "plane_point", None)
        if origin is None:
            self._show_section_status("Section: could not resolve face origin.")
            return

        part_name = self._instance_short_name(inst)
        # Use the face's *inward* direction as ``state.normal`` so OCCT
        # (which keeps the ``+N`` half-space) preserves the body
        # underneath the picked face by default. The gizmo arrow is
        # drawn along ``-N`` (see ``_build_translate_handle_shape``),
        # which then comes out as the outward face normal — i.e. the
        # arrow points to the material being removed and matches the
        # surface normal users read off the picked face. Flip toggles
        # both together.
        outward_n = face_info.plane_normal
        inward_n: Point3 = (-outward_n[0], -outward_n[1], -outward_n[2])
        self._commit_new_section(
            origin=origin,
            normal=inward_n,
            name=f"{part_name} #{self._section_name_counter + 1}",
            source=SectionSource.FACE,
            ref_pick=pick,
            kept_picks=[(pick, None)],
            success_msg=f"Section created from face on '{part_name}'.",
        )

    def _handle_section_edge_pick(
        self, pick: PickResult, inst: ComponentInstance,
    ) -> None:
        """Edge branch: circular → instant plane, line → accumulate (2 needed)."""
        edge = self._brep_edge_for_pick(pick, inst)
        if edge is None:
            self._show_section_status(
                "Section: couldn't resolve that edge. "
                + self._section_creation_status_hint(),
            )
            return

        ct = edge.curve_type
        if ct in (CurveType.CIRCLE, CurveType.ELLIPSE):
            if edge.circle_center is None or edge.circle_normal is None:
                self._show_section_status(
                    "Section: circular edge missing centre / axis data.",
                )
                return
            mat = self._instance_world_matrix(inst)  # type: ignore[attr-defined]
            origin = transform_point(edge.circle_center, mat)
            normal = transform_direction(edge.circle_normal, mat)
            part_name = self._instance_short_name(inst)
            self._section_pick_accum.reset()
            self._commit_new_section(
                origin=origin,
                normal=normal,
                name=f"Circle on {part_name} #{self._section_name_counter + 1}",
                source=SectionSource.CIRCULAR_EDGE,
                ref_pick=pick,
                kept_picks=[(pick, None)],
                success_msg=(
                    f"Section created from circular edge on '{part_name}'."
                ),
            )
            return

        if ct != CurveType.LINE:
            self._show_section_status(
                f"Section: {ct.value} edges aren't supported. Pick a "
                "circular edge or two straight edges.",
            )
            return

        if edge.direction is None:
            self._show_section_status(
                "Section: straight edge missing direction data.",
            )
            return

        # Origin: prefer mid_point, fall back to the polyline midpoint
        # so degenerate / non-extracted mid_points still work.
        local_origin = edge.mid_point
        if local_origin is None and edge.polyline:
            poly = edge.polyline
            a, b = poly[0], poly[-1]
            local_origin = (
                0.5 * (a[0] + b[0]),
                0.5 * (a[1] + b[1]),
                0.5 * (a[2] + b[2]),
            )
        if local_origin is None:
            self._show_section_status(
                "Section: couldn't sample a point on that edge.",
            )
            return

        mat = self._instance_world_matrix(inst)  # type: ignore[attr-defined]
        origin_world = transform_point(local_origin, mat)
        direction_world = transform_direction(edge.direction, mat)

        # Mixed branch: clicking an edge after collecting points
        # restarts the state machine on the 2-edge branch.
        if self._section_pick_accum.points:
            self._section_pick_accum.reset()

        part_name = self._instance_short_name(inst)
        self._section_pick_accum.edges.append(
            _StraightEdgeRef(
                pick=pick,
                origin=origin_world,
                direction=direction_world,
                instance_name=part_name,
            ),
        )

        if len(self._section_pick_accum.edges) >= 2:
            self._try_create_section_from_two_edges(pick)
            return

        self._repaint_section_highlights()
        self._show_section_status(
            f"Section: 1 straight edge on '{part_name}' selected — pick "
            "a second non-parallel edge to define the plane.",
        )

    def _handle_section_point_pick(
        self, pick: PickResult, inst: ComponentInstance,
    ) -> None:
        """Vertex / POI branch: accumulate, fire on 3 non-collinear points."""
        world_pt = self._pick_anchor_world(inst, pick)  # type: ignore[attr-defined]
        if world_pt is None:
            self._show_section_status(
                "Section: couldn't resolve that point.",
            )
            return

        # Mixed branch: clicking a point after collecting edges
        # restarts the state machine on the 3-point branch.
        if self._section_pick_accum.edges:
            self._section_pick_accum.reset()

        label = self._point_label_for_pick(pick)
        self._section_pick_accum.points.append(
            _PointRef(pick=pick, world=world_pt, label=label),
        )

        if len(self._section_pick_accum.points) >= 3:
            self._try_create_section_from_three_points(pick)
            return

        self._repaint_section_highlights()
        n = len(self._section_pick_accum.points)
        if n == 1:
            self._show_section_status(
                "Section: 1 point selected — pick 2 more points (or click "
                "a flat face / circular edge / 2 straight edges).",
            )
        else:
            self._show_section_status(
                "Section: 2 points selected — pick a third point that "
                "doesn't lie on the same line as the first two.",
            )

    def _try_create_section_from_two_edges(self, last_pick: PickResult) -> None:
        """Case 4: two non-parallel straight edges → plane normal = d1 × d2."""
        e1, e2 = self._section_pick_accum.edges[0], self._section_pick_accum.edges[1]
        normal = _cross(e1.direction, e2.direction)
        nlen = _vec_len(normal)
        if nlen <= _DEGEN_EPS:
            # Parallel: drop the second pick, keep waiting.
            self._section_pick_accum.edges.pop()
            self._repaint_section_highlights()
            self._show_section_status(
                "Section: those two edges are parallel — pick an edge in "
                "a different direction.",
            )
            return
        normal_unit = (normal[0] / nlen, normal[1] / nlen, normal[2] / nlen)
        # Origin: midpoint between the two edges' anchor points so the
        # gizmo lands somewhere visually between them.
        origin = (
            0.5 * (e1.origin[0] + e2.origin[0]),
            0.5 * (e1.origin[1] + e2.origin[1]),
            0.5 * (e1.origin[2] + e2.origin[2]),
        )
        name = f"2-edges #{self._section_name_counter + 1}"
        kept = [(e1.pick, None), (e2.pick, None)]
        self._section_pick_accum.reset()
        self._commit_new_section(
            origin=origin,
            normal=normal_unit,
            name=name,
            source=SectionSource.TWO_EDGES,
            ref_pick=last_pick,
            kept_picks=kept,
            success_msg=(
                f"Section created from edges on "
                f"'{e1.instance_name}' / '{e2.instance_name}'."
            ),
        )

    def _try_create_section_from_three_points(
        self, last_pick: PickResult,
    ) -> None:
        """Case 3: three non-collinear points → plane through them."""
        pts = self._section_pick_accum.points
        p1, p2, p3 = pts[0].world, pts[1].world, pts[2].world
        v12 = (p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2])
        v13 = (p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2])
        normal = _cross(v12, v13)
        nlen = _vec_len(normal)
        if nlen <= _DEGEN_EPS:
            # Collinear: drop the third, keep the first two.
            self._section_pick_accum.points.pop()
            self._repaint_section_highlights()
            self._show_section_status(
                "Section: those three points are collinear — pick a "
                "third point off the line.",
            )
            return
        normal_unit = (normal[0] / nlen, normal[1] / nlen, normal[2] / nlen)
        # Origin: centroid for a stable, visible gizmo position.
        origin = (
            (p1[0] + p2[0] + p3[0]) / 3.0,
            (p1[1] + p2[1] + p3[1]) / 3.0,
            (p1[2] + p2[2] + p3[2]) / 3.0,
        )
        name = f"3-points #{self._section_name_counter + 1}"
        kept: list[tuple[PickResult, Point3 | None]] = [
            (pr.pick, pr.world) for pr in pts
        ]
        self._section_pick_accum.reset()
        self._commit_new_section(
            origin=origin,
            normal=normal_unit,
            name=name,
            source=SectionSource.THREE_POINTS,
            ref_pick=last_pick,
            kept_picks=kept,
            success_msg="Section created from 3 points.",
        )

    # ------------------------------------------------------------------
    # Section-creation plumbing shared by every case
    # ------------------------------------------------------------------

    def _commit_new_section(
        self,
        *,
        origin: Point3,
        normal: Point3,
        name: str,
        source: SectionSource,
        ref_pick: PickResult | None,
        kept_picks: list[tuple[PickResult, Point3 | None]],
        success_msg: str,
    ) -> None:
        """Add a section, disarm the Pick toggle, refresh the panel.

        ``kept_picks`` is the list of (pick, world|None) anchors that
        defined the plane; they're persisted in
        :attr:`_section_kept_picks` so the green selection markers
        stay visible until the user clicks "OK" on the section panel.
        """
        self._section_name_counter += 1
        sid = self._viewer.add_section(
            origin=origin,
            normal=normal,
            name=name,
            source=source,
            ref_pick=ref_pick,
        )
        log.debug("Created %s section %s (%s)", source.value, sid, name)

        self._section_kept_picks[sid] = list(kept_picks)

        # Successful creation: disarm. The user can re-press the
        # button to chain another plane.
        self._section_pick_face_armed = False
        self._section_pick_accum.reset()
        panel = getattr(self._window, "section_panel", None)
        if panel is not None:
            panel.set_pick_face_armed(False)

        self._refresh_section_panel()
        self._repaint_section_highlights()
        self._show_section_status(success_msg)

    # ------------------------------------------------------------------
    # Resolution / labelling helpers
    # ------------------------------------------------------------------

    def _brep_edge_for_pick(
        self, pick: PickResult, inst: ComponentInstance,
    ) -> BrepEdge | None:
        if pick.edge_index is None:
            return None
        brep_i = self._viewer.resolve_brep_edge_index(inst.part, pick.edge_index)
        brep = getattr(inst.part, "brep", None)
        if brep is None or brep_i is None or brep_i < 0 or brep_i >= len(brep.edges):
            return None
        return brep.edges[brep_i]

    def _instance_short_name(self, inst: ComponentInstance) -> str:
        meta = inst.part.metadata
        return (meta.name if meta else None) or "Part"

    def _point_label_for_pick(self, pick: PickResult) -> str:
        """Short label for a vertex / POI pick used in status messages."""
        if pick.mode == PickMode.VERTEX:
            return "vertex"
        kind = getattr(pick, "poi_kind", None)
        if kind in ("center", "circle_center"):
            return "arc centre"
        if kind == "midpoint":
            return "edge midpoint"
        if kind == "face_centroid":
            return "face centre"
        return "point"

    def _show_section_status(self, message: str, msec: int = 5000) -> None:
        try:
            self._window.widget.statusBar().showMessage(message, int(msec))
        except (AttributeError, RuntimeError):
            log.debug("status bar unavailable for section hint", exc_info=True)

    def _section_creation_status_hint(self) -> str:
        """Human-friendly description of the current accumulator state."""
        accum = getattr(self, "_section_pick_accum", None)
        if accum is None or accum.is_empty():
            return (
                "Pick a flat face, circular edge, 2 straight edges, or 3 "
                "points (vertex / mid-edge / arc centre / face centre)."
            )
        if accum.points:
            n = len(accum.points)
            if n == 1:
                return "1 point selected — pick 2 more points."
            return (
                "2 points selected — pick a third point off the line "
                "between the first two."
            )
        if accum.edges:
            return (
                "1 straight edge selected — pick a second non-parallel "
                "straight edge."
            )
        return ""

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

    # ------------------------------------------------------------------
    # Green-pick highlight bookkeeping
    # ------------------------------------------------------------------

    def _accum_anchors(self) -> list[tuple[PickResult, Point3 | None]]:
        """Anchor list (pick, world|None) for picks currently being collected.

        ``world=None`` for FACE / EDGE picks tells
        ``set_measurement_anchor_highlights`` to tint the whole face
        / edge in green; ``world!=None`` draws a green cross at the
        snapped point.
        """
        anchors: list[tuple[PickResult, Point3 | None]] = []
        for er in self._section_pick_accum.edges:
            anchors.append((er.pick, None))
        for pr in self._section_pick_accum.points:
            anchors.append((pr.pick, pr.world))
        return anchors

    def _kept_anchors_for_visible_sections(
        self,
    ) -> list[tuple[PickResult, Point3 | None]]:
        """Anchors of every section whose plane gizmo is still showing.

        Sections that have been "OK"d (``preview_visible=False``) are
        skipped — the user said they want a clean view at that point.
        Removed sections drop out via ``_section_kept_picks.pop`` in
        :meth:`_on_section_remove`.
        """
        anchors: list[tuple[PickResult, Point3 | None]] = []
        sections = self._viewer.list_sections()
        for state in sections:
            if not getattr(state, "preview_visible", True):
                continue
            kept = self._section_kept_picks.get(state.id)
            if kept:
                anchors.extend(kept)
        return anchors

    def _repaint_section_highlights(self) -> None:
        """Redraw the green pick markers shared with measurement-anchor pool.

        Combines the in-progress accumulator with every "still
        previewing" section and pushes them to the viewer in one go.
        Outside Section mode this is a no-op (the pool would just
        get cleared anyway by Browse / Measurement transitions).
        """
        if not self._section_mode_active:
            return
        viewer = self._viewer
        anchors = self._accum_anchors() + self._kept_anchors_for_visible_sections()
        if not anchors:
            try:
                viewer.clear_measurement_anchor_highlights()
            except (AttributeError, RuntimeError):
                log.debug("clear_measurement_anchor_highlights failed", exc_info=True)
            return
        try:
            viewer.set_measurement_anchor_highlights(anchors)
        except (AttributeError, TypeError, RuntimeError):
            log.debug(
                "set_measurement_anchor_highlights failed for section highlights",
                exc_info=True,
            )
