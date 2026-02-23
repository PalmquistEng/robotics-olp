"""Backward-compat shim — state machine moved to domain.selection."""

from robotics_olp.domain.selection.state_machine import (  # noqa: F401
    Action,
    EventType,
    SelectionEvent,
    SelectionTransition,
    transition,
)
