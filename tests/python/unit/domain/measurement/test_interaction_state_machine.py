"""Unit tests for the measurement pick state machine.

:func:`transition_measurement_pick` drives the viewport interaction for
measurement mode. It's a pure function — deterministic transitions from
``(state, event)`` to a :class:`MeasurementPickTransition` — so we cover
every legal edge and the no-op behaviour when events arrive in the wrong
state.
"""

from __future__ import annotations

import pytest

from robotics_olp.domain.measurement.interaction_state_machine import (
    MeasurementPickEvent,
    MeasurementPickState,
    MeasurementPickTransition,
    transition_measurement_pick,
)


class TestResetEvents:
    """Events that unconditionally return the state machine to IDLE."""

    @pytest.mark.parametrize(
        "start_state",
        [
            MeasurementPickState.IDLE,
            MeasurementPickState.FIRST_SELECTED,
            MeasurementPickState.SECOND_SELECTED,
        ],
    )
    def test_activate_resets_to_idle(self, start_state):
        t = transition_measurement_pick(
            start_state, MeasurementPickEvent.ACTIVATE_MODE,
        )
        assert t.new_state == MeasurementPickState.IDLE
        assert t.emit_measurement_pair is False
        assert t.emit_measurement_triple is False

    @pytest.mark.parametrize(
        "start_state",
        [
            MeasurementPickState.IDLE,
            MeasurementPickState.FIRST_SELECTED,
            MeasurementPickState.SECOND_SELECTED,
        ],
    )
    def test_deactivate_resets_to_idle(self, start_state):
        t = transition_measurement_pick(
            start_state, MeasurementPickEvent.DEACTIVATE_MODE,
        )
        assert t.new_state == MeasurementPickState.IDLE
        assert t.emit_measurement_pair is False
        assert t.emit_measurement_triple is False

    @pytest.mark.parametrize(
        "start_state",
        [
            MeasurementPickState.IDLE,
            MeasurementPickState.FIRST_SELECTED,
            MeasurementPickState.SECOND_SELECTED,
        ],
    )
    def test_load_reset_returns_to_idle(self, start_state):
        t = transition_measurement_pick(
            start_state, MeasurementPickEvent.LOAD_RESET,
        )
        assert t.new_state == MeasurementPickState.IDLE
        assert t.emit_measurement_pair is False


class TestClickEmpty:
    """Clicking empty space resets an in-flight pick but does nothing in IDLE."""

    def test_idle_click_empty_stays_idle(self):
        t = transition_measurement_pick(
            MeasurementPickState.IDLE, MeasurementPickEvent.CLICK_EMPTY,
        )
        assert t.new_state == MeasurementPickState.IDLE
        assert t.emit_measurement_pair is False

    def test_first_selected_click_empty_returns_to_idle(self):
        t = transition_measurement_pick(
            MeasurementPickState.FIRST_SELECTED,
            MeasurementPickEvent.CLICK_EMPTY,
        )
        assert t.new_state == MeasurementPickState.IDLE
        assert t.emit_measurement_pair is False

    def test_second_selected_click_empty_returns_to_idle(self):
        t = transition_measurement_pick(
            MeasurementPickState.SECOND_SELECTED,
            MeasurementPickEvent.CLICK_EMPTY,
        )
        assert t.new_state == MeasurementPickState.IDLE
        assert t.emit_measurement_pair is False
        assert t.emit_measurement_triple is False


class TestDistancePickFlow:
    """Two-click DISTANCE measurement: FIRST_SELECTED → IDLE + emit pair."""

    def test_idle_to_first_selected_on_first_click(self):
        t = transition_measurement_pick(
            MeasurementPickState.IDLE,
            MeasurementPickEvent.CLICK_FIRST_ANCHOR,
        )
        assert t.new_state == MeasurementPickState.FIRST_SELECTED
        assert t.emit_measurement_pair is False

    def test_second_click_commits_pair(self):
        t = transition_measurement_pick(
            MeasurementPickState.FIRST_SELECTED,
            MeasurementPickEvent.CLICK_SECOND_ANCHOR_COMPLETE,
        )
        assert t.new_state == MeasurementPickState.IDLE
        assert t.emit_measurement_pair is True
        assert t.emit_measurement_triple is False

    def test_second_click_in_wrong_state_is_noop(self):
        # Firing CLICK_SECOND_ANCHOR_COMPLETE from IDLE / SECOND_SELECTED
        # is a no-op — no emission, state preserved.
        for s in (MeasurementPickState.IDLE,
                  MeasurementPickState.SECOND_SELECTED):
            t = transition_measurement_pick(
                s, MeasurementPickEvent.CLICK_SECOND_ANCHOR_COMPLETE,
            )
            assert t.new_state == s
            assert t.emit_measurement_pair is False

    def test_replace_first_anchor_stays_first_selected(self):
        # Used when the user picks a POI on the same edge they just clicked.
        t = transition_measurement_pick(
            MeasurementPickState.FIRST_SELECTED,
            MeasurementPickEvent.REPLACE_FIRST_ANCHOR,
        )
        assert t.new_state == MeasurementPickState.FIRST_SELECTED
        assert t.emit_measurement_pair is False

    def test_click_first_anchor_from_first_selected_overwrites(self):
        # Two consecutive first-anchor picks: old anchor replaced, stays in
        # FIRST_SELECTED without emitting anything.
        t = transition_measurement_pick(
            MeasurementPickState.FIRST_SELECTED,
            MeasurementPickEvent.CLICK_FIRST_ANCHOR,
        )
        assert t.new_state == MeasurementPickState.FIRST_SELECTED
        assert t.emit_measurement_pair is False


class TestThreePickFlow:
    """Three-click flow (reserved for 3-point angle, etc.)."""

    def test_continue_moves_to_second_selected(self):
        t = transition_measurement_pick(
            MeasurementPickState.FIRST_SELECTED,
            MeasurementPickEvent.CLICK_SECOND_ANCHOR_CONTINUE,
        )
        assert t.new_state == MeasurementPickState.SECOND_SELECTED
        assert t.emit_measurement_pair is False
        assert t.emit_measurement_triple is False

    def test_continue_from_wrong_state_is_noop(self):
        for s in (MeasurementPickState.IDLE,
                  MeasurementPickState.SECOND_SELECTED):
            t = transition_measurement_pick(
                s, MeasurementPickEvent.CLICK_SECOND_ANCHOR_CONTINUE,
            )
            assert t.new_state == s
            assert t.emit_measurement_pair is False

    def test_third_click_commits_triple(self):
        t = transition_measurement_pick(
            MeasurementPickState.SECOND_SELECTED,
            MeasurementPickEvent.CLICK_THIRD_ANCHOR_COMPLETE,
        )
        assert t.new_state == MeasurementPickState.IDLE
        assert t.emit_measurement_pair is False
        assert t.emit_measurement_triple is True

    def test_third_click_from_wrong_state_is_noop(self):
        for s in (MeasurementPickState.IDLE,
                  MeasurementPickState.FIRST_SELECTED):
            t = transition_measurement_pick(
                s, MeasurementPickEvent.CLICK_THIRD_ANCHOR_COMPLETE,
            )
            assert t.new_state == s
            assert t.emit_measurement_triple is False


class TestTransitionShape:
    """Frozen dataclass: transitions carry exactly (new_state, emit_pair, emit_triple)."""

    def test_transition_fields_default_triple_false(self):
        t = MeasurementPickTransition(
            new_state=MeasurementPickState.IDLE,
            emit_measurement_pair=False,
        )
        assert t.emit_measurement_triple is False
