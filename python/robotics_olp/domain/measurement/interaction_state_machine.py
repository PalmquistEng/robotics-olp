"""Measurement viewport interaction: up to three anchors (DISTANCE = 2, ANGLE = 3).

Current transitions commit a DISTANCE pair on the second click. The ``SECOND_SELECTED``
state and ``CLICK_THIRD_ANCHOR_COMPLETE`` event are in place so a 3-pick flow (angle,
radius-with-plane, …) can be wired later without reshaping the state set.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class MeasurementPickState(Enum):
    IDLE = auto()
    FIRST_SELECTED = auto()
    SECOND_SELECTED = auto()
    """Reserved for 3-pick measurements (e.g. angle); DISTANCE commits on the 2nd click."""


class MeasurementPickEvent(Enum):
    ACTIVATE_MODE = auto()
    DEACTIVATE_MODE = auto()
    LOAD_RESET = auto()
    CLICK_EMPTY = auto()
    CLICK_FIRST_ANCHOR = auto()
    CLICK_SECOND_ANCHOR_COMPLETE = auto()
    """Distance-style commit: second click finishes a 2-anchor measurement."""
    CLICK_SECOND_ANCHOR_CONTINUE = auto()
    """3-pick variants (future): second click stores anchor, waits for third."""
    CLICK_THIRD_ANCHOR_COMPLETE = auto()
    """3-pick commit (future): third click finishes."""
    REPLACE_FIRST_ANCHOR = auto()
    """First anchor was edge; user picks POI on same edge (linear or arc)."""


@dataclass(frozen=True)
class MeasurementPickTransition:
    new_state: MeasurementPickState
    emit_measurement_pair: bool
    """True when the transition just completed a 2-anchor DISTANCE measurement."""
    emit_measurement_triple: bool = False
    """True when the transition just completed a 3-anchor measurement (future)."""


def transition_measurement_pick(
    state: MeasurementPickState,
    event: MeasurementPickEvent,
) -> MeasurementPickTransition:
    match event:
        case MeasurementPickEvent.DEACTIVATE_MODE | MeasurementPickEvent.LOAD_RESET:
            return MeasurementPickTransition(MeasurementPickState.IDLE, False)
        case MeasurementPickEvent.ACTIVATE_MODE:
            return MeasurementPickTransition(MeasurementPickState.IDLE, False)
        case MeasurementPickEvent.CLICK_EMPTY:
            if state != MeasurementPickState.IDLE:
                return MeasurementPickTransition(MeasurementPickState.IDLE, False)
            return MeasurementPickTransition(state, False)
        case MeasurementPickEvent.CLICK_FIRST_ANCHOR:
            return MeasurementPickTransition(MeasurementPickState.FIRST_SELECTED, False)
        case MeasurementPickEvent.REPLACE_FIRST_ANCHOR:
            return MeasurementPickTransition(MeasurementPickState.FIRST_SELECTED, False)
        case MeasurementPickEvent.CLICK_SECOND_ANCHOR_COMPLETE:
            if state == MeasurementPickState.FIRST_SELECTED:
                return MeasurementPickTransition(MeasurementPickState.IDLE, True)
            return MeasurementPickTransition(state, False)
        case MeasurementPickEvent.CLICK_SECOND_ANCHOR_CONTINUE:
            if state == MeasurementPickState.FIRST_SELECTED:
                return MeasurementPickTransition(MeasurementPickState.SECOND_SELECTED, False)
            return MeasurementPickTransition(state, False)
        case MeasurementPickEvent.CLICK_THIRD_ANCHOR_COMPLETE:
            if state == MeasurementPickState.SECOND_SELECTED:
                return MeasurementPickTransition(
                    MeasurementPickState.IDLE, False, emit_measurement_triple=True,
                )
            return MeasurementPickTransition(state, False)
    return MeasurementPickTransition(state, False)
