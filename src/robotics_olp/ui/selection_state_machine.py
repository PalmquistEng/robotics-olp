"""Minimal state machine for scoped selection: states, events, transition, actions."""

from __future__ import annotations

from enum import Enum
from typing import Any, Callable

from pydantic import ConfigDict

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.domain.model.selection import PickMode, PickResult, SelectionScope


class EventType(Enum):
    VIEWPORT_PICK = 1
    TREE_SELECT_ASSEMBLY = 2
    TREE_SELECT_INSTANCE = 3
    CLICK_EMPTY = 4


class SelectionEvent(StrictBaseModel):
    """Immutable event payload for the selection state machine."""

    model_config = ConfigDict(frozen=True)

    type: EventType
    pick_result: PickResult | None = None
    assembly: Assembly | None = None
    instance: ComponentInstance | None = None


class Action(Enum):
    APPLY_GHOST = 1
    SET_SELECTION_HIGHLIGHT = 2
    CLEAR_TREE_SELECTION = 3
    SYNC_TREE_TO_INSTANCE = 4
    SYNC_TREE_TO_ASSEMBLY = 5
    SHOW_PICK_RESULT = 6
    SHOW_ROOT_OR_EMPTY = 7
    SHOW_FILE_METADATA = 8
    CLEAR_PROPERTIES = 9


class SelectionTransition(StrictBaseModel):
    """Result of a state machine transition: new scope, active node, and actions to run."""

    model_config = ConfigDict(frozen=True)

    scope: SelectionScope
    active_node_id: object | None
    actions: list[tuple[Action, Any]]


def transition(
    scope: SelectionScope,
    active_node_id: object | None,
    event: SelectionEvent,
    *,
    root_assembly_id: object | None,
    instances_in_subtree: Callable[[object], set[object]],
) -> SelectionTransition:
    """Single transition function: (state, event, context) -> (new_state, actions)."""

    def noop() -> SelectionTransition:
        return SelectionTransition(scope=scope, active_node_id=active_node_id, actions=[])

    def go_global(
        *actions: tuple[Action, Any],
    ) -> SelectionTransition:
        return SelectionTransition(scope=SelectionScope.GLOBAL, active_node_id=None, actions=list(actions))

    def go_subassembly(
        asm_id: object,
        *actions: tuple[Action, Any],
    ) -> SelectionTransition:
        return SelectionTransition(scope=SelectionScope.SUBASSEMBLY, active_node_id=asm_id, actions=list(actions))

    def go_instance(
        inst_id: object,
        *actions: tuple[Action, Any],
    ) -> SelectionTransition:
        return SelectionTransition(scope=SelectionScope.INSTANCE, active_node_id=inst_id, actions=list(actions))

    # --- CLICK_EMPTY (same from any state) ---
    if event.type == EventType.CLICK_EMPTY:
        return go_global(
            (Action.APPLY_GHOST, None),
            (Action.SET_SELECTION_HIGHLIGHT, None),
            (Action.CLEAR_TREE_SELECTION, None),
            (Action.SHOW_ROOT_OR_EMPTY, None),
        )

    # --- VIEWPORT_PICK ---
    if event.type == EventType.VIEWPORT_PICK:
        result = event.pick_result
        if result is None:
            return go_global(
                (Action.APPLY_GHOST, None),
                (Action.SET_SELECTION_HIGHLIGHT, None),
                (Action.CLEAR_TREE_SELECTION, None),
                (Action.SHOW_ROOT_OR_EMPTY, None),
            )

        if scope == SelectionScope.GLOBAL:
            if result.mode != PickMode.INSTANCE:
                return noop()
            return go_instance(
                result.instance_id,
                (Action.APPLY_GHOST, None),
                (Action.SET_SELECTION_HIGHLIGHT, result),
                (Action.SYNC_TREE_TO_INSTANCE, result.instance_id),
                (Action.SHOW_PICK_RESULT, result),
            )

        if scope == SelectionScope.SUBASSEMBLY:
            if result.mode != PickMode.INSTANCE:
                return noop()
            if active_node_id is None or result.instance_id not in instances_in_subtree(active_node_id):
                return noop()
            return go_instance(
                result.instance_id,
                (Action.APPLY_GHOST, None),
                (Action.SET_SELECTION_HIGHLIGHT, result),
                (Action.SYNC_TREE_TO_INSTANCE, result.instance_id),
                (Action.SHOW_PICK_RESULT, result),
            )

        if scope == SelectionScope.INSTANCE:
            if result.instance_id != active_node_id:
                return go_global(
                    (Action.APPLY_GHOST, None),
                    (Action.SET_SELECTION_HIGHLIGHT, None),
                    (Action.CLEAR_TREE_SELECTION, None),
                    (Action.SHOW_ROOT_OR_EMPTY, None),
                )
            if result.mode not in (PickMode.FACE, PickMode.EDGE, PickMode.VERTEX, PickMode.INSTANCE):
                return noop()
            return SelectionTransition(
                scope=SelectionScope.INSTANCE,
                active_node_id=active_node_id,
                actions=[
                    (Action.SET_SELECTION_HIGHLIGHT, result),
                    (Action.SYNC_TREE_TO_INSTANCE, result.instance_id),
                    (Action.SHOW_PICK_RESULT, result),
                ],
            )

    # --- TREE_SELECT_ASSEMBLY ---
    if event.type == EventType.TREE_SELECT_ASSEMBLY:
        asm = event.assembly
        if asm is None:
            return noop()
        props_action = (Action.SHOW_FILE_METADATA, asm)
        if asm.id == root_assembly_id:
            # Selecting top assembly only makes sense when something else is selected (deselect / show all).
            if scope == SelectionScope.GLOBAL:
                return noop()
            return go_global(
                (Action.APPLY_GHOST, None),
                (Action.SET_SELECTION_HIGHLIGHT, None),
                (Action.CLEAR_TREE_SELECTION, None),
                props_action,
            )
        return go_subassembly(
            asm.id,
            (Action.APPLY_GHOST, None),
            (Action.SET_SELECTION_HIGHLIGHT, None),
            (Action.SYNC_TREE_TO_ASSEMBLY, asm.id),
            props_action,
        )

    # --- TREE_SELECT_INSTANCE ---
    if event.type == EventType.TREE_SELECT_INSTANCE:
        inst = event.instance
        if inst is None:
            return noop()
        result = PickResult(mode=PickMode.INSTANCE, instance_id=inst.id)
        return go_instance(
            inst.id,
            (Action.APPLY_GHOST, None),
            (Action.SET_SELECTION_HIGHLIGHT, result),
            (Action.SYNC_TREE_TO_INSTANCE, inst.id),
            (Action.SHOW_PICK_RESULT, result),
        )

    return noop()
