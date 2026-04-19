"""Measurement viewport interaction (two anchors; SHIFT selects POI on edge/face)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class MeasurementPickState(Enum):
    IDLE = auto()
    FIRST_SELECTED = auto()


class MeasurementPickEvent(Enum):
    ACTIVATE_MODE = auto()
    DEACTIVATE_MODE = auto()
    LOAD_RESET = auto()
    CLICK_EMPTY = auto()
    CLICK_FIRST_ANCHOR = auto()
    CLICK_SECOND_ANCHOR_COMPLETE = auto()
    REPLACE_FIRST_ANCHOR = auto()
    """First anchor was edge; user picks POI on same edge (linear or arc)."""


@dataclass(frozen=True)
class MeasurementPickTransition:
    new_state: MeasurementPickState
    emit_measurement_pair: bool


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
            if state == MeasurementPickState.FIRST_SELECTED:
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
    return MeasurementPickTransition(state, False)
