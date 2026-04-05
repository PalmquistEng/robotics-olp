"""Selection domain: pure-logic state machine for scoped selection."""

from robotics_olp.domain.selection.state_machine import (
    Action,
    EventType,
    SelectionEvent,
    SelectionTransition,
    transition,
)

__all__ = [
    "Action",
    "EventType",
    "SelectionEvent",
    "SelectionTransition",
    "transition",
]
