"""Minimal state machine for scoped selection: states, events, transition, actions.

Pure domain logic — no Qt, no I/O, no rendering.  The UI layer feeds
``SelectionEvent`` instances and interprets the returned ``Action`` list.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Callable

from pydantic import ConfigDict

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.domain.model.selection import PickMode, PickResult, SelectionScope, VisibilityMode, InspectionMode


class EventType(Enum):
    VIEWPORT_PICK = 1
    TREE_SELECT_ASSEMBLY = 2
    TREE_SELECT_INSTANCE = 3
    CLICK_EMPTY = 4
    TREE_ISOLATE = 5
    TREE_SHOW_ALL = 6
    TOGGLE_INSPECTION = 7


class SelectionEvent(StrictBaseModel):
    """Immutable event payload for the selection state machine."""

    model_config = ConfigDict(frozen=True)

    type: EventType
    pick_result: PickResult | None = None
    assembly: Assembly | None = None
    instance: ComponentInstance | None = None
    #: True when the event originates from the assembly tree (not context menu / programmatic).
    from_tree: bool = False


class Action(Enum):
    APPLY_GHOST = 1
    APPLY_ISOLATE = 2
    SET_SELECTION_HIGHLIGHT = 3
    CLEAR_TREE_SELECTION = 4
    SYNC_TREE_TO_INSTANCE = 5
    SYNC_TREE_TO_ASSEMBLY = 6
    SHOW_PICK_RESULT = 7
    SHOW_ROOT_OR_EMPTY = 8
    SHOW_FILE_METADATA = 9
    CLEAR_PROPERTIES = 10


class SelectionTransition(StrictBaseModel):
    """Result of a state machine transition: scope, active node, visibility mode, inspection mode, and actions."""

    model_config = ConfigDict(frozen=True)

    scope: SelectionScope
    active_node_id: object | None
    visibility_mode: VisibilityMode
    inspection_mode: InspectionMode
    actions: list[tuple[Action, Any]]


def transition(
    scope: SelectionScope,
    active_node_id: object | None,
    visibility_mode: VisibilityMode,
    inspection_mode: InspectionMode,
    event: SelectionEvent,
    *,
    root_assembly_id: object | None,
    instances_in_subtree: Callable[[object], set[object]],
) -> SelectionTransition:
    """Single transition: (scope, active_node_id, visibility_mode, inspection_mode) + event -> (new_state, actions)."""

    def noop() -> SelectionTransition:
        return SelectionTransition(
            scope=scope, active_node_id=active_node_id, visibility_mode=visibility_mode,
            inspection_mode=inspection_mode, actions=[]
        )

    def go_global(*actions: tuple[Action, Any]) -> SelectionTransition:
        return SelectionTransition(
            scope=SelectionScope.GLOBAL,
            active_node_id=None,
            visibility_mode=VisibilityMode.NORMAL,
            inspection_mode=inspection_mode,
            actions=list(actions),
        )

    def go_subassembly(asm_id: object, *actions: tuple[Action, Any]) -> SelectionTransition:
        return SelectionTransition(
            scope=SelectionScope.SUBASSEMBLY,
            active_node_id=asm_id,
            visibility_mode=VisibilityMode.GHOST,
            inspection_mode=inspection_mode,
            actions=list(actions),
        )

    def go_instance(inst_id: object, *actions: tuple[Action, Any]) -> SelectionTransition:
        return SelectionTransition(
            scope=SelectionScope.INSTANCE,
            active_node_id=inst_id,
            visibility_mode=VisibilityMode.GHOST,
            inspection_mode=inspection_mode,
            actions=list(actions),
        )

    def _visible_ids_for_isolate() -> set[object] | None:
        if scope == SelectionScope.INSTANCE and active_node_id is not None:
            return {active_node_id}
        if scope == SelectionScope.SUBASSEMBLY and active_node_id is not None:
            return instances_in_subtree(active_node_id)
        return None

    def go_subassembly_isolated(asm_id: object, *actions: tuple[Action, Any]) -> SelectionTransition:
        visible = instances_in_subtree(asm_id)
        return SelectionTransition(
            scope=SelectionScope.SUBASSEMBLY,
            active_node_id=asm_id,
            visibility_mode=VisibilityMode.ISOLATED,
            inspection_mode=inspection_mode,
            actions=[(Action.APPLY_ISOLATE, visible), (Action.APPLY_GHOST, None), *actions],
        )

    def go_instance_isolated(inst_id: object, *actions: tuple[Action, Any]) -> SelectionTransition:
        return SelectionTransition(
            scope=SelectionScope.INSTANCE,
            active_node_id=inst_id,
            visibility_mode=VisibilityMode.ISOLATED,
            inspection_mode=inspection_mode,
            actions=[(Action.APPLY_ISOLATE, {inst_id}), (Action.APPLY_GHOST, None), *actions],
        )

    # --- Empty click (CLICK_EMPTY or VIEWPORT_PICK with no result) ---
    def _handle_empty_click() -> SelectionTransition:
        if visibility_mode == VisibilityMode.ISOLATED:
            # Isolation is a visibility mode: clear picks only; exit via Show all / tree / ESC (UI).
            return SelectionTransition(
                scope=scope,
                active_node_id=active_node_id,
                visibility_mode=VisibilityMode.ISOLATED,
                inspection_mode=inspection_mode,
                actions=[
                    (Action.SET_SELECTION_HIGHLIGHT, None),
                    (Action.CLEAR_TREE_SELECTION, None),
                    (Action.SHOW_ROOT_OR_EMPTY, None),
                ],
            )
        return go_global(
            (Action.APPLY_ISOLATE, None),
            (Action.APPLY_GHOST, None),
            (Action.SET_SELECTION_HIGHLIGHT, None),
            (Action.CLEAR_TREE_SELECTION, None),
            (Action.SHOW_ROOT_OR_EMPTY, None),
        )

    match event.type:
        case EventType.CLICK_EMPTY:
            return _handle_empty_click()

        case EventType.VIEWPORT_PICK:
            result = event.pick_result
            if result is None:
                return _handle_empty_click()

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
                if visibility_mode == VisibilityMode.ISOLATED:
                    return go_instance_isolated(
                        result.instance_id,
                        (Action.SET_SELECTION_HIGHLIGHT, result),
                        (Action.SYNC_TREE_TO_INSTANCE, result.instance_id),
                        (Action.SHOW_PICK_RESULT, result),
                    )
                return go_instance(
                    result.instance_id,
                    (Action.APPLY_GHOST, None),
                    (Action.SET_SELECTION_HIGHLIGHT, result),
                    (Action.SYNC_TREE_TO_INSTANCE, result.instance_id),
                    (Action.SHOW_PICK_RESULT, result),
                )

            if scope == SelectionScope.INSTANCE:
                # Clicked another instance (ghosted): switch focus, stay in INSTANCE scope.
                # Topology selection on ghosted is never allowed; we switch instance instead.
                if result.instance_id != active_node_id:
                    if visibility_mode == VisibilityMode.ISOLATED:
                        return noop()
                    return go_instance(
                        result.instance_id,
                        (Action.APPLY_GHOST, None),
                        (Action.SET_SELECTION_HIGHLIGHT, None),
                        (Action.SYNC_TREE_TO_INSTANCE, result.instance_id),
                        (Action.SHOW_PICK_RESULT, PickResult(mode=PickMode.INSTANCE, instance_id=result.instance_id)),
                    )
                if result.mode not in (PickMode.FACE, PickMode.EDGE, PickMode.VERTEX, PickMode.INSTANCE):
                    return noop()
                return SelectionTransition(
                    scope=SelectionScope.INSTANCE,
                    active_node_id=active_node_id,
                    visibility_mode=visibility_mode,
                    inspection_mode=inspection_mode,
                    actions=[
                        (Action.SET_SELECTION_HIGHLIGHT, result),
                        (Action.SYNC_TREE_TO_INSTANCE, result.instance_id),
                        (Action.SHOW_PICK_RESULT, result),
                    ],
                )

            return noop()

        case EventType.TREE_ISOLATE:
            visible = _visible_ids_for_isolate()
            if visible is None:
                return noop()
            return SelectionTransition(
                scope=scope,
                active_node_id=active_node_id,
                visibility_mode=VisibilityMode.ISOLATED,
                inspection_mode=inspection_mode,
                actions=[(Action.APPLY_ISOLATE, visible), (Action.APPLY_GHOST, None)],
            )

        case EventType.TREE_SHOW_ALL:
            return SelectionTransition(
                scope=scope,
                active_node_id=active_node_id,
                visibility_mode=VisibilityMode.NORMAL,
                inspection_mode=inspection_mode,
                actions=[
                    (Action.APPLY_ISOLATE, None),
                    (Action.APPLY_GHOST, None),
                ],
            )

        case EventType.TREE_SELECT_ASSEMBLY:
            asm = event.assembly
            if asm is None:
                return noop()
            props_action = (Action.SHOW_FILE_METADATA, asm)
            if asm.id == root_assembly_id:
                if scope == SelectionScope.GLOBAL:
                    return SelectionTransition(
                        scope=scope,
                        active_node_id=active_node_id,
                        visibility_mode=visibility_mode,
                        inspection_mode=inspection_mode,
                        actions=[
                            (Action.SYNC_TREE_TO_ASSEMBLY, asm.id),
                            props_action,
                        ],
                    )
                if visibility_mode == VisibilityMode.ISOLATED:
                    # Stay in isolate mode; isolate the whole assembly (root = all instances)
                    return go_subassembly_isolated(
                        asm.id,
                        (Action.SET_SELECTION_HIGHLIGHT, None),
                        (Action.SYNC_TREE_TO_ASSEMBLY, asm.id),
                        props_action,
                    )
                return go_global(
                    (Action.APPLY_GHOST, None),
                    (Action.SET_SELECTION_HIGHLIGHT, None),
                    (Action.CLEAR_TREE_SELECTION, None),
                    props_action,
                )
            if visibility_mode == VisibilityMode.ISOLATED:
                return go_subassembly_isolated(
                    asm.id,
                    (Action.SET_SELECTION_HIGHLIGHT, None),
                    (Action.SYNC_TREE_TO_ASSEMBLY, asm.id),
                    props_action,
                )
            return go_subassembly(
                asm.id,
                (Action.APPLY_GHOST, None),
                (Action.SET_SELECTION_HIGHLIGHT, None),
                (Action.SYNC_TREE_TO_ASSEMBLY, asm.id),
                props_action,
            )

        case EventType.TREE_SELECT_INSTANCE:
            inst = event.instance
            if inst is None:
                return noop()
            result = PickResult(mode=PickMode.INSTANCE, instance_id=inst.id)
            if visibility_mode == VisibilityMode.ISOLATED:
                if scope == SelectionScope.SUBASSEMBLY and active_node_id is not None:
                    visible = instances_in_subtree(active_node_id)
                    if inst.id not in visible:
                        return noop()
                    return SelectionTransition(
                        scope=SelectionScope.INSTANCE,
                        active_node_id=inst.id,
                        visibility_mode=VisibilityMode.ISOLATED,
                        inspection_mode=inspection_mode,
                        actions=[
                            (Action.APPLY_ISOLATE, visible),
                            (Action.APPLY_GHOST, None),
                            (Action.SET_SELECTION_HIGHLIGHT, result),
                            (Action.SYNC_TREE_TO_INSTANCE, inst.id),
                            (Action.SHOW_PICK_RESULT, result),
                        ],
                    )
                return go_instance_isolated(
                    inst.id,
                    (Action.SET_SELECTION_HIGHLIGHT, result),
                    (Action.SYNC_TREE_TO_INSTANCE, inst.id),
                    (Action.SHOW_PICK_RESULT, result),
                )
            return go_instance(
                inst.id,
                (Action.APPLY_GHOST, None),
                (Action.SET_SELECTION_HIGHLIGHT, result),
                (Action.SYNC_TREE_TO_INSTANCE, inst.id),
                (Action.SHOW_PICK_RESULT, result),
            )

        case EventType.TOGGLE_INSPECTION:
            new_mode = InspectionMode.ON if inspection_mode == InspectionMode.OFF else InspectionMode.OFF
            return SelectionTransition(
                scope=scope,
                active_node_id=active_node_id,
                visibility_mode=visibility_mode,
                inspection_mode=new_mode,
                actions=[(Action.APPLY_GHOST, None)],
            )

        case _:
            return noop()
