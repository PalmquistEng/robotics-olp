"""Step-back behaviour behind the Measurement panel's Undo button.

Extracted from :mod:`measurement_panel_actions_mixin` so the
non-trivial undo branch logic (edge-preview / in-flight first pick /
committed dim with / without second anchor / 3-point angle demotion)
lives in its own module and the Actions mixin stays within the 500-
line budget.

The mixin is composed into :class:`MeasurementPanelMixin`; it reaches
into sibling mixin state (``_committed_measurements``,
``_pinned_measurement_ids``, ``_measurement_first_pick``,
``_edge_preview_id`` …) via ``getattr`` / attribute access so there's
no forward / circular-import requirement.
"""

from __future__ import annotations

import logging
from uuid import UUID

from robotics_olp.domain.measurement.interaction_state_machine import (
    MeasurementPickEvent,
    MeasurementPickState,
    transition_measurement_pick,
)
from robotics_olp.domain.model.measurement import (
    Measurement,
    MeasurementType,
)
from robotics_olp.domain.model.selection import PickResult
from robotics_olp.ui.widgets.measurement_panel import MeasurementPanel

log = logging.getLogger(__name__)


class MeasurementPanelUndoMixin:
    """Panel Undo handler — step the pick flow back by one user action."""

    def _connect_measurement_panel_undo(self, panel: MeasurementPanel) -> None:
        """Wire the panel's ``undo_requested`` signal. Called from the
        Actions mixin's ``_connect_measurement_panel`` so all panel
        wiring happens in one init pass.
        """
        panel.undo_requested.connect(self._on_measurement_panel_undo)

    def _on_measurement_panel_undo(self) -> None:
        """Step one pick back in the measurement flow.

        Priority (matches the user's action history, most-recent first):

        1. **Edge preview live** — the most recent action was the first
           click that spawned it; tear it down.
        2. **First pick in flight (no preview)** — cancel it.
        3. **Active 3-point ANGLE** — the most recent action was the
           third click that upgraded the underlying distance; demote
           back to the 2-point distance from ``ref1 + ref2``.
        4. **Active two-anchor dim** (DISTANCE, 2-line ANGLE, face-
           centric) — remove the commit and restore ``ref1`` as an
           in-flight first pick so the user can re-click the second
           anchor without losing the first.
        5. **Active single-anchor preview dim** (LENGTH, RADIUS,
           DIAMETER) — the most recent action was the pin; un-pin by
           removing the commit and restoring ``ref1`` as the first
           pick (which re-starts the edge preview).
        6. **Nothing to undo** — no-op.
        """
        self._ensure_measurement_panel_state()
        # An outstanding 3-point promote window doesn't survive a step-
        # back — the user is explicitly walking away from the last
        # 2-pick commit, so the follow-up upgrade opportunity is moot.
        clear_cand = getattr(self, "_clear_three_point_angle_candidate", None)
        if clear_cand is not None:
            clear_cand()

        if getattr(self, "_edge_preview_id", None) is not None:
            self._tear_down_edge_preview()
            if hasattr(self, "_reset_measurement_interaction"):
                self._reset_measurement_interaction()
            self._refresh_anchors_if_possible()
            self._update_measurement_panel()
            return

        first = getattr(self, "_measurement_first_pick", None)
        if first is not None and hasattr(self, "_reset_measurement_interaction"):
            self._reset_measurement_interaction()
            self._refresh_anchors_if_possible()
            self._update_measurement_panel()
            return

        mid = getattr(self, "_active_measurement_id", None)
        committed: dict[UUID, Measurement] | None = getattr(
            self, "_committed_measurements", None,
        )
        if mid is None or committed is None or mid not in committed:
            self._update_measurement_panel()
            return

        measurement = committed[mid]
        # 3-point angle → demote to the stored 2-point distance.
        if (
            measurement.values
            and measurement.values[0].type == MeasurementType.ANGLE
            and measurement.ref1 is not None
            and measurement.ref2 is not None
            and measurement.ref3 is not None
        ):
            self._undo_remove_active(mid, committed)
            commit = getattr(self, "_commit_distance_measurement", None)
            if commit is not None:
                commit(measurement.ref1, measurement.ref2)
            self._refresh_anchors_if_possible()
            self._update_measurement_panel()
            return

        # Two-anchor dim → remove and restore ref1 as first pick.
        if measurement.ref2 is not None and measurement.ref1 is not None:
            ref1 = measurement.ref1
            self._undo_remove_active(mid, committed)
            self._undo_restore_first_pick(ref1, begin_preview=False)
            self._update_measurement_panel()
            return

        # Single-anchor preview dim (LENGTH / RADIUS / DIAMETER) →
        # re-show the edge preview from ref1.
        if measurement.ref1 is not None:
            ref1 = measurement.ref1
            self._undo_remove_active(mid, committed)
            self._undo_restore_first_pick(ref1, begin_preview=True)
            self._update_measurement_panel()
            return

        self._undo_remove_active(mid, committed)
        self._update_measurement_panel()

    def _undo_remove_active(
        self,
        mid: UUID,
        committed: dict[UUID, Measurement],
    ) -> None:
        """Pop *mid* from the committed + pinned sets and the viewer.

        Shared teardown for :meth:`_on_measurement_panel_undo`: mirrors
        the Clear-case-3 path but leaves panel refresh / first-pick
        restoration to the caller so each undo branch owns its own
        post-state.
        """
        committed.pop(mid, None)
        self._pinned_measurement_ids.discard(mid)
        precisions = getattr(self, "_measurement_precisions", None)
        if precisions is not None:
            precisions.pop(mid, None)
        coord_systems = getattr(self, "_measurement_coord_systems", None)
        if coord_systems is not None:
            coord_systems.pop(mid, None)
        remove = getattr(self._viewer, "remove_measurement", None)
        if remove is not None:
            remove(mid)
        self._active_measurement_id = (
            next(reversed(committed)) if committed else None
        )

    def _undo_restore_first_pick(
        self,
        ref1: PickResult,
        *,
        begin_preview: bool,
    ) -> None:
        """Put the pick state machine back into FIRST_SELECTED with *ref1*.

        Mirrors :meth:`MeasurementMixin._handle_first_pick` without the
        3-point-angle promote attempt (we've just undone a commit, so
        there is no candidate window). When *begin_preview* is ``True``
        we also call the edge-preview hook so single-edge pinned dims
        (LENGTH / RADIUS / DIAMETER) re-enter their preview state.
        """
        self._measurement_first_pick = ref1
        self._measurement_shown_anchors = [ref1]
        prev_state = getattr(
            self, "_measurement_pick_state", MeasurementPickState.IDLE,
        )
        self._measurement_pick_state = transition_measurement_pick(
            prev_state, MeasurementPickEvent.CLICK_FIRST_ANCHOR,
        ).new_state
        if begin_preview:
            start_preview = getattr(self, "_maybe_begin_edge_preview", None)
            if start_preview is not None:
                try:
                    start_preview(ref1)
                except (AttributeError, TypeError, RuntimeError):
                    log.debug("undo: edge-preview restart failed", exc_info=True)
        self._refresh_anchors_if_possible()
