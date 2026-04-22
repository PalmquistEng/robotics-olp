"""Measure mode: pick-event dispatch + two-/three-anchor state machine.

This is the facade mixin that :class:`MainController` inherits from.
It handles top-level Qt hover / click dispatch while in measure mode
and owns the small amount of glue state that the three concern
mixins share:

* :class:`MeasurementHoverMixin` — hover resolution, yellow / white
  hints, snap points. See :mod:`measurement_hover_mixin`.
* :class:`MeasurementAnchorsMixin` — world-space anchor resolution,
  edge nearest-point, projection formatting. See
  :mod:`measurement_anchors_mixin`.
* :class:`MeasurementCommitMixin` — distance / angle / three-point
  angle commits, committed-dim dict. See :mod:`measurement_commit_mixin`.

What lives *here* is the cross-cutting logic that doesn't fit
cleanly into any one of the three:

* ``_effective_pick_from_hr`` / ``_resolve_effective_pick`` — bridge
  from the hover state to the click-committed pick.
* ``_is_point_pick`` / ``_measurement_picks_same_anchor`` — pick-flavour
  predicates used by both the hover pipeline and the 3-point upgrade.
* ``_on_measurement_pick`` — the main pick handler, driving the
  IDLE / FIRST_SELECTED / second-commit state machine.
* ``_on_hover`` / ``_on_pick`` / ``_on_hover_clear`` — Qt entry points
  that route to measure-mode siblings or to ``super()`` depending on
  whether measure mode is active.
"""

from __future__ import annotations

import logging
import time

from robotics_olp.domain.measurement.interaction_state_machine import (
    MeasurementPickEvent,
    MeasurementPickState,
    transition_measurement_pick,
)
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.infrastructure.occ_viewer.viewer_constants import topology_pick_key
from robotics_olp.ui.controllers.measurement_anchors_mixin import (
    MeasurementAnchorsMixin,
)
from robotics_olp.ui.controllers.measurement_commit_mixin import (
    MeasurementCommitMixin,
)
from robotics_olp.ui.controllers.measurement_compat_mixin import (
    MeasurementCompatMixin,
)
from robotics_olp.ui.controllers.measurement_hover_mixin import (
    MeasurementHoverMixin,
    _HoverYellowKind,
    _MeasurementHoverResolved,
)

log = logging.getLogger(__name__)


class MeasurementMixin(
    MeasurementHoverMixin,
    MeasurementAnchorsMixin,
    MeasurementCompatMixin,
    MeasurementCommitMixin,
):
    """Measure toolbar: global topology picks, IDLE → FIRST_SELECTED → commit."""

    _HOVER_INTERVAL_S = 0.033

    # ------------------------------------------------------------------
    # Pick-flavour predicates
    # ------------------------------------------------------------------

    @staticmethod
    def _is_point_pick(pick: PickResult | None) -> bool:
        """True when *pick* qualifies as a 3-point-angle anchor.

        Restricted to :attr:`PickMode.VERTEX` (analytic vertex
        position) and :attr:`PickMode.POI` (edge midpoint / circle
        centre / face surface-centre). Arbitrary face-surface clicks
        and edge picks are intentionally excluded: a 3-point angle
        only makes sense when all three anchors are semantically
        *named* points on the model. An arbitrary click on a face is
        visually indistinguishable from a dense grid of alternatives,
        so promoting a pair that includes one into a 3-point angle
        would be ambiguous from the user's viewpoint.

        Consequences (both 2-pick eligibility and 3-pick upgrade):

        * Two VERTEX / POI picks followed by a VERTEX / POI click
          → the distance is replaced by a 3-point angle.
        * Any other pair (edge / face involvement) → the 3-point
          candidate window never opens; a third click starts a fresh
          measurement.
        """
        return pick is not None and pick.mode in (PickMode.VERTEX, PickMode.POI)

    @staticmethod
    def _measurement_picks_same_anchor(a: PickResult, b: PickResult) -> bool:
        """True when *a* and *b* commit the same measurement anchor.

        Topology equality alone isn't enough for FACE picks with an
        explicit ``pick_world_point`` — two clicks on the *same* face
        at *different* surface points are two different anchors. For
        all other pick flavours the legacy ``topology_pick_key``
        equality remains the truth.
        """
        if topology_pick_key(a) != topology_pick_key(b):
            return False
        if (
            a.mode == PickMode.FACE
            and b.mode == PickMode.FACE
            and a.pick_world_point is not None
            and b.pick_world_point is not None
        ):
            p1, p2 = a.pick_world_point, b.pick_world_point
            dx = float(p1[0]) - float(p2[0])
            dy = float(p1[1]) - float(p2[1])
            dz = float(p1[2]) - float(p2[2])
            # 1 µm in mm — far below any visible click resolution;
            # avoids double-commit on duplicated pixel clicks.
            return (dx * dx + dy * dy + dz * dz) ** 0.5 <= 1e-3
        return True

    def _replace_first_poi_same_edge(
        self, first: PickResult, new_pick: PickResult,
    ) -> bool:
        if first.mode != PickMode.EDGE or new_pick.mode != PickMode.POI:
            return False
        return self._same_physical_edge(first, new_pick)

    # ------------------------------------------------------------------
    # Hover → click resolution
    # ------------------------------------------------------------------

    def _effective_pick_from_hr(
        self,
        hr: _MeasurementHoverResolved,
        px: int,
        py: int,
    ) -> PickResult | None:
        """Resolve click from finalized hover (must match what
        ``_apply_hover_visuals`` showed).

        Note: callers that need the exact 3D click point on a FACE
        pick (for anchoring outside the POI snap radius) should stamp
        :class:`PickResult.pick_world_point` after this returns — the
        hit point is captured in ``_on_measurement_pick`` while the
        OCC selector is guaranteed fresh, not here.
        """
        if (
            hr.yellow_kind == _HoverYellowKind.VERTEX
            and hr.topology_for_wire is not None
        ):
            return hr.topology_for_wire

        # Face fill hover is a separate AIS on top of the body; MoveTo
        # may miss the part, so commit the same face we showed rather
        # than relying on pick-through.
        if (
            hr.yellow_kind == _HoverYellowKind.FACE_BOUNDARY
            and hr.topology_for_wire is not None
        ):
            tw = hr.topology_for_wire
            if tw.mode == PickMode.FACE:
                return tw.model_copy(update={"measurement_face_boundary_only": False})

        topo = self._viewer.pick_topology_priority()
        if topo is None or topo.mode == PickMode.INSTANCE:
            return None
        inst = self._find_instance(topo.instance_id)
        if inst is None:
            return None

        if (
            hr.yellow_kind == _HoverYellowKind.POI_ONLY
            and hr.snap_yellow_world is not None
        ):
            # Edge: yellow at POI means midpoint/centre snap — click
            # always commits that POI.
            if topo.mode == PickMode.EDGE and topo.edge_index is not None:
                brep_i = self._viewer.resolve_brep_edge_index(
                    inst.part, topo.edge_index,
                )
                loc = (
                    self._edge_poi_local(inst.part, brep_i)
                    if brep_i is not None else None
                )
                if loc is None:
                    return topo
                _p, kind = loc
                return self._make_poi_pick(inst.id, topo.edge_index, kind)
            # Face: ``_resolve_hover`` already chose POI_ONLY when the
            # cursor is within the centroid screen threshold — commit
            # that centroid POI (same idea as edge midpoint / centre).
            if topo.mode == PickMode.FACE and topo.face_index is not None:
                brep_fi = self._viewer.resolve_brep_face_index(
                    inst.part, topo.face_index,
                )
                if (
                    brep_fi is not None
                    and self._brep_face_surface_center(inst.part, brep_fi) is not None
                ):
                    return self._make_face_centroid_poi_pick(
                        inst.id, topo.face_index,
                    )
                return topo.model_copy(
                    update={"measurement_face_boundary_only": False},
                )
            return topo
        return topo

    def _resolve_effective_pick(self, px: int, py: int) -> PickResult | None:
        """Geometry-only effective pick.

        Used for demotion checks where the hover UI may differ after
        demotion.
        """
        return self._effective_pick_from_hr(self._resolve_hover(px, py), px, py)

    # ------------------------------------------------------------------
    # Main pick handler (IDLE → FIRST_SELECTED → commit)
    # ------------------------------------------------------------------

    def _on_measurement_pick(self, px: int, py: int) -> None:
        # Face fill + POI crosses sit above the body; clear them
        # before MoveTo so picking matches the part.
        self._viewer.clear_transient_topology_hover_for_pick()

        # Click-on-dimension: when no pick is in progress and the click
        # lands on an existing committed measurement, make it the
        # *active* measurement (reflected in the side panel) —
        # projection changes come from the panel radio, not from
        # cycling via the click. We still consume the click so the
        # user's selection is stable.
        state = getattr(self, "_measurement_pick_state", MeasurementPickState.IDLE)
        if state == MeasurementPickState.IDLE:
            hit_test = getattr(self._viewer, "hit_test_committed_measurement", None)
            if hit_test is not None:
                hit_id = hit_test(float(px), float(py))
                if hit_id is not None:
                    activate = getattr(self, "_activate_measurement", None)
                    if activate is not None:
                        activate(hit_id)
                    self._apply_hover_visuals(px, py)
                    return

        self._viewer.sync_ais_pick_at(px, py)
        # Snapshot the picked 3D hit while overlays are cleared and
        # the selector is fresh from ``sync_ais_pick_at``. Kept as a
        # fallback for non-planar face clicks; analytic ray-face
        # intersection (below) is preferred because it's independent
        # of AIS state.
        fallback_hit = self._viewer_picked_world_point(px, py)
        self._apply_hover_visuals(px, py)
        eff = self._effective_pick_from_hr(self._measurement_visual_hr, px, py)
        # For FACE clicks outside the POI snap radius: stamp the
        # exact 3D click on the surface so the anchor (and green
        # cross) lands where the user clicked, not at the face
        # centroid.
        if (
            eff is not None
            and eff.mode == PickMode.FACE
            and eff.pick_world_point is None
        ):
            face_hit_world = self._face_ray_hit_world(eff, px, py)
            if face_hit_world is None:
                face_hit_world = fallback_hit
            if face_hit_world is not None:
                eff = eff.model_copy(update={"pick_world_point": face_hit_world})
        if eff is None or eff.mode == PickMode.INSTANCE:
            self._handle_empty_pick(state, px, py)
            return

        state = getattr(self, "_measurement_pick_state", MeasurementPickState.IDLE)
        first = getattr(self, "_measurement_first_pick", None)

        if state == MeasurementPickState.IDLE:
            self._handle_first_pick(eff, state, px, py)
        elif state == MeasurementPickState.FIRST_SELECTED and first is not None:
            self._handle_second_pick(first, eff, state)

        self._refresh_measurement_anchors()
        self._apply_hover_visuals(px, py)
        self._notify_measurement_panel()

    def _handle_empty_pick(
        self,
        prev_state: MeasurementPickState,
        px: int,
        py: int,
    ) -> None:
        t = transition_measurement_pick(prev_state, MeasurementPickEvent.CLICK_EMPTY)
        self._measurement_pick_state = t.new_state
        # Empty click signals the user has moved on — close any
        # 3-point promote window so the next *vertex* pick starts a
        # fresh measurement instead of replacing the distance.
        self._clear_three_point_angle_candidate()
        if t.new_state == MeasurementPickState.IDLE:
            self._measurement_first_pick = None
            clear_completed = prev_state == MeasurementPickState.FIRST_SELECTED or (
                prev_state == MeasurementPickState.IDLE
                and len(getattr(self, "_measurement_shown_anchors", []) or []) >= 2
            )
            if clear_completed:
                self._measurement_shown_anchors = []
                self._refresh_measurement_anchors()
        self._apply_hover_visuals(px, py)
        self._notify_measurement_panel()

    def _handle_first_pick(
        self,
        eff: PickResult,
        state: MeasurementPickState,
        px: int,
        py: int,
    ) -> None:
        # 3-point angle upgrade: if the most recent committed dim was
        # vertex–vertex and *eff* is another point-pick, replace the
        # distance with a 3-point angle (apex = the 2nd vertex). The
        # attempt is consumed either way — failing cases (not a point
        # pick / collinear / same anchor / etc.) fall through to
        # normal single-pick handling.
        if self._try_promote_to_three_point_angle(eff):
            self._measurement_shown_anchors = []
            self._measurement_first_pick = None
            self._refresh_measurement_anchors()
            self._apply_hover_visuals(px, py)
            self._notify_measurement_panel()
            return

        self._measurement_first_pick = eff
        self._measurement_shown_anchors = [eff]
        self._measurement_pick_state = transition_measurement_pick(
            state, MeasurementPickEvent.CLICK_FIRST_ANCHOR,
        ).new_state
        # Optional edge-preview hook: if the first pick is a supported
        # single-edge measurement (line / arc / circle) the panel
        # mixin provisions an ephemeral preview dim. Any other pick
        # flavour (vertex, POI, face, freeform edge) leaves this a
        # no-op and the user continues to the normal two-pick
        # distance flow.
        start_preview = getattr(self, "_maybe_begin_edge_preview", None)
        if start_preview is not None:
            try:
                start_preview(eff)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("edge-preview start failed", exc_info=True)

    def _handle_second_pick(
        self,
        first: PickResult,
        eff: PickResult,
        state: MeasurementPickState,
    ) -> None:
        if self._replace_first_poi_same_edge(first, eff):
            self._measurement_pick_state = transition_measurement_pick(
                state, MeasurementPickEvent.REPLACE_FIRST_ANCHOR,
            ).new_state
            self._measurement_first_pick = eff
            self._measurement_shown_anchors = [eff]
        elif not self._measurement_picks_same_anchor(first, eff):
            t = transition_measurement_pick(
                state, MeasurementPickEvent.CLICK_SECOND_ANCHOR_COMPLETE,
            )
            if t.emit_measurement_pair:
                self._commit_distance_measurement(first, eff)
            self._measurement_shown_anchors = []
            self._measurement_first_pick = None
            self._measurement_pick_state = t.new_state

    def _notify_measurement_panel(self) -> None:
        """Ask the panel mixin to repaint if it's mixed in. No-op otherwise.

        Called after every state-change in the pick flow; the panel
        mixin is optional (the measurement flow works without it) so
        we gate on ``hasattr``.
        """
        fn = getattr(self, "_update_measurement_panel", None)
        if fn is not None:
            fn()

    # ------------------------------------------------------------------
    # Interaction reset
    # ------------------------------------------------------------------

    def _reset_measurement_interaction(self) -> None:
        st = getattr(self, "_measurement_pick_state", MeasurementPickState.IDLE)
        self._measurement_pick_state = transition_measurement_pick(
            st, MeasurementPickEvent.DEACTIVATE_MODE,
        ).new_state
        self._measurement_first_pick = None
        self._measurement_shown_anchors = []
        # Interaction reset closes any outstanding 3-point promote
        # window — either the user left measure mode, hit Clear, or
        # dropped a mid-pick sequence, none of which should silently
        # upgrade later.
        self._clear_three_point_angle_candidate()
        self._viewer.clear_measurement_anchor_highlights()
        self._viewer.set_snap_hover_and_points(None, [], None)
        self._viewer.set_hover_highlight(None)
        self._measurement_prev_shift = False

    # ------------------------------------------------------------------
    # Qt entry points
    # ------------------------------------------------------------------

    def _on_hover(self, px: int, py: int) -> None:
        if getattr(self, "_measurement_mode_active", False):
            now = time.monotonic()
            shift = self._measurement_shift_pressed()
            prev_shift = getattr(self, "_measurement_prev_shift", False)
            shift_changed = shift != prev_shift
            if (
                not shift_changed
                and now - getattr(self, "_measurement_hover_time", 0)
                < self._HOVER_INTERVAL_S
            ):
                return
            self._measurement_prev_shift = shift
            self._measurement_hover_time = now
            self._on_measurement_hover(px, py)
        else:
            super()._on_hover(px, py)

    def _on_pick(self, px: int, py: int) -> None:
        if getattr(self, "_measurement_mode_active", False):
            self._on_measurement_pick(px, py)
        else:
            super()._on_pick(px, py)

    def _on_hover_clear(self) -> None:
        if getattr(self, "_measurement_mode_active", False):
            self._on_measurement_hover_clear()
        else:
            super()._on_hover_clear()
