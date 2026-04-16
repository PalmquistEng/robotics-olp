"""Unit tests for the selection state machine (transition logic)."""

from __future__ import annotations

from uuid import uuid4

import pytest

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.model.selection import (
    InspectionMode,
    PickMode,
    PickResult,
    SelectionScope,
    VisibilityMode,
)
from robotics_olp.domain.selection.state_machine import (
    Action,
    EventType,
    SelectionEvent,
    transition,
)


def _make_part() -> PartDefinition:
    return PartDefinition()


def _make_instance(instance_id) -> ComponentInstance:
    return ComponentInstance(id=instance_id, part=_make_part())


def _subtree(*ids):
    """Return a callable that returns the given IDs as the subtree."""
    return lambda _: set(ids)


class TestTransitionClickEmpty:
    """CLICK_EMPTY: when not isolated goes to GLOBAL; when isolated clears selection only."""

    def test_from_global(self, root_assembly_id, instance_id):
        event = SelectionEvent(type=EventType.CLICK_EMPTY)
        t = transition(
            SelectionScope.GLOBAL,
            None,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.GLOBAL
        assert t.active_node_id is None
        assert (Action.APPLY_GHOST, None) in t.actions
        assert (Action.SHOW_ROOT_OR_EMPTY, None) in t.actions

    def test_from_subassembly(self, root_assembly_id, instance_id):
        asm_id = object()
        event = SelectionEvent(type=EventType.CLICK_EMPTY)
        t = transition(
            SelectionScope.SUBASSEMBLY,
            asm_id,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.GLOBAL
        assert t.active_node_id is None

    def test_from_instance_click_empty_resets_to_global(self, root_assembly_id, instance_id):
        """CLICK_EMPTY in INSTANCE scope fully resets to GLOBAL so re-selection works."""
        event = SelectionEvent(type=EventType.CLICK_EMPTY)
        t = transition(
            SelectionScope.INSTANCE,
            instance_id,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.GLOBAL
        assert t.active_node_id is None
        assert (Action.SET_SELECTION_HIGHLIGHT, None) in t.actions
        assert (Action.CLEAR_TREE_SELECTION, None) in t.actions

    def test_from_instance_when_isolated_click_empty_clears_selection_only(
        self, root_assembly_id, instance_id
    ):
        """Isolation is a mode: CLICK_EMPTY clears selection but stays isolated."""
        event = SelectionEvent(type=EventType.CLICK_EMPTY)
        t = transition(
            SelectionScope.INSTANCE,
            instance_id,
            VisibilityMode.ISOLATED,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == instance_id
        assert t.visibility_mode == VisibilityMode.ISOLATED
        assert (Action.SET_SELECTION_HIGHLIGHT, None) in t.actions
        assert (Action.CLEAR_TREE_SELECTION, None) in t.actions
        assert (Action.APPLY_ISOLATE, None) not in t.actions


class TestTransitionViewportPick:
    """VIEWPORT_PICK: result drives scope and actions."""

    def test_none_result_from_global_goes_global(self, root_assembly_id, instance_id):
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=None)
        t = transition(
            SelectionScope.GLOBAL,
            None,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.GLOBAL
        assert t.active_node_id is None

    def test_none_result_from_instance_resets_to_global(self, root_assembly_id, instance_id):
        """Clicking empty in INSTANCE scope fully resets to GLOBAL so re-selection works."""
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=None)
        t = transition(
            SelectionScope.INSTANCE,
            instance_id,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.GLOBAL
        assert t.active_node_id is None
        assert (Action.SET_SELECTION_HIGHLIGHT, None) in t.actions
        assert (Action.CLEAR_TREE_SELECTION, None) in t.actions

    def test_none_result_from_instance_isolated_clears_selection_only(
        self, root_assembly_id, instance_id
    ):
        """Empty pick in INSTANCE+ISOLATED clears selection; isolation unchanged."""
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=None)
        t = transition(
            SelectionScope.INSTANCE,
            instance_id,
            VisibilityMode.ISOLATED,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == instance_id
        assert t.visibility_mode == VisibilityMode.ISOLATED
        assert (Action.SET_SELECTION_HIGHLIGHT, None) in t.actions

    def test_global_instance_pick_goes_instance(self, root_assembly_id, instance_id):
        result = PickResult(mode=PickMode.INSTANCE, instance_id=instance_id)
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result)
        t = transition(
            SelectionScope.GLOBAL,
            None,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == instance_id
        assert any(a[0] == Action.SHOW_PICK_RESULT for a in t.actions)

    def test_global_non_instance_pick_noop(self, root_assembly_id, instance_id):
        result = PickResult(mode=PickMode.FACE, instance_id=instance_id, face_index=0)
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result)
        t = transition(
            SelectionScope.GLOBAL,
            None,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.GLOBAL
        assert t.active_node_id is None
        assert t.actions == []

    def test_subassembly_pick_outside_subtree_noop(self, root_assembly_id, instance_id):
        asm_id = uuid4()
        other_id = uuid4()
        result = PickResult(mode=PickMode.INSTANCE, instance_id=other_id)
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result)
        t = transition(
            SelectionScope.SUBASSEMBLY,
            asm_id,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.SUBASSEMBLY
        assert t.active_node_id == asm_id
        assert t.actions == []

    def test_subassembly_pick_inside_subtree_goes_instance(self, root_assembly_id, instance_id):
        asm_id = object()
        result = PickResult(mode=PickMode.INSTANCE, instance_id=instance_id)
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result)
        t = transition(
            SelectionScope.SUBASSEMBLY,
            asm_id,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == instance_id

    def test_instance_pick_other_instance_switches_instance(self, root_assembly_id, instance_id):
        """Clicking ghosted instance switches focus; stays in INSTANCE scope."""
        other_id = uuid4()
        result = PickResult(mode=PickMode.INSTANCE, instance_id=other_id)
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result)
        t = transition(
            SelectionScope.INSTANCE,
            instance_id,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id, other_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == other_id

    def test_instance_pick_ghosted_face_switches_instance(self, root_assembly_id, instance_id):
        """Clicking ghosted instance (FACE mode from topology pick) switches focus."""
        other_id = uuid4()
        result = PickResult(
            mode=PickMode.FACE,
            instance_id=other_id,
            face_index=0,
        )
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result)
        t = transition(
            SelectionScope.INSTANCE,
            instance_id,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id, other_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == other_id

    def test_instance_pick_same_instance_topology_stays_instance(self, root_assembly_id, instance_id):
        result = PickResult(
            mode=PickMode.FACE,
            instance_id=instance_id,
            face_index=1,
        )
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result)
        t = transition(
            SelectionScope.INSTANCE,
            instance_id,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == instance_id
        assert any(
            a[0] == Action.SET_SELECTION_HIGHLIGHT and a[1] == result for a in t.actions
        )

    def test_instance_pick_same_instance_edge_stays_instance(self, root_assembly_id, instance_id):
        result = PickResult(
            mode=PickMode.EDGE,
            instance_id=instance_id,
            edge_index=0,
        )
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result)
        t = transition(
            SelectionScope.INSTANCE,
            instance_id,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == instance_id
        assert any(a[0] == Action.SHOW_PICK_RESULT for a in t.actions)

    def test_instance_pick_same_instance_vertex_stays_instance(self, root_assembly_id, instance_id):
        result = PickResult(
            mode=PickMode.VERTEX,
            instance_id=instance_id,
            vertex_index=0,
        )
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result)
        t = transition(
            SelectionScope.INSTANCE,
            instance_id,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert any(a[0] == Action.SET_SELECTION_HIGHLIGHT for a in t.actions)

    def test_instance_pick_other_instance_when_isolated_noop(self, root_assembly_id, instance_id):
        """In ISOLATED mode, only active instance is visible; picking other is noop."""
        other_id = uuid4()
        result = PickResult(mode=PickMode.INSTANCE, instance_id=other_id)
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result)
        t = transition(
            SelectionScope.INSTANCE,
            instance_id,
            VisibilityMode.ISOLATED,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id, other_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == instance_id
        assert t.actions == []

    def test_subassembly_active_node_none_pick_noop(self, root_assembly_id, instance_id):
        """When in SUBASSEMBLY but active_node_id is None, instance pick is noop (safety)."""
        result = PickResult(mode=PickMode.INSTANCE, instance_id=instance_id)
        event = SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result)
        t = transition(
            SelectionScope.SUBASSEMBLY,
            None,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.SUBASSEMBLY
        assert t.active_node_id is None
        assert t.actions == []


class TestTransitionTreeSelect:
    """TREE_SELECT_ASSEMBLY and TREE_SELECT_INSTANCE."""

    def test_tree_select_assembly_root_goes_global(self, root_assembly_id):
        asm = Assembly(id=root_assembly_id, name="Root")
        event = SelectionEvent(type=EventType.TREE_SELECT_ASSEMBLY, assembly=asm)
        t = transition(
            SelectionScope.INSTANCE,
            uuid4(),
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=lambda _: set(),
        )
        assert t.scope == SelectionScope.GLOBAL
        assert t.active_node_id is None

    def test_tree_select_assembly_child_goes_subassembly(self, root_assembly_id, instance_id):
        asm_id = uuid4()
        asm = Assembly(id=asm_id, name="Sub")
        event = SelectionEvent(type=EventType.TREE_SELECT_ASSEMBLY, assembly=asm)
        t = transition(
            SelectionScope.GLOBAL,
            None,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.SUBASSEMBLY
        assert t.active_node_id == asm_id

    def test_tree_select_assembly_none_noop(self, root_assembly_id):
        event = SelectionEvent(type=EventType.TREE_SELECT_ASSEMBLY, assembly=None)
        t = transition(
            SelectionScope.GLOBAL,
            None,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=lambda _: set(),
        )
        assert t.scope == SelectionScope.GLOBAL
        assert t.actions == []

    def test_tree_select_instance_goes_instance(self, root_assembly_id, instance_id):
        inst = _make_instance(instance_id)
        event = SelectionEvent(type=EventType.TREE_SELECT_INSTANCE, instance=inst)
        t = transition(
            SelectionScope.GLOBAL,
            None,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == instance_id
        assert any(a[0] == Action.SHOW_PICK_RESULT for a in t.actions)

    def test_tree_select_instance_none_noop(self, root_assembly_id):
        event = SelectionEvent(type=EventType.TREE_SELECT_INSTANCE, instance=None)
        t = transition(
            SelectionScope.GLOBAL,
            None,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=lambda _: set(),
        )
        assert t.scope == SelectionScope.GLOBAL
        assert t.actions == []

    def test_tree_select_instance_isolated_subassembly_keeps_visible_set(
        self, root_assembly_id, instance_id
    ):
        """Tree-picking another part under an isolated subtree must not shrink the isolate set."""
        asm_id = uuid4()
        other_id = uuid4()
        inst = _make_instance(other_id)
        event = SelectionEvent(type=EventType.TREE_SELECT_INSTANCE, instance=inst)
        t = transition(
            SelectionScope.SUBASSEMBLY,
            asm_id,
            VisibilityMode.ISOLATED,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id, other_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == other_id
        assert t.visibility_mode == VisibilityMode.ISOLATED
        assert (Action.APPLY_GHOST, None) in t.actions
        visible = next(a[1] for a in t.actions if a[0] == Action.APPLY_ISOLATE)
        assert visible == {instance_id, other_id}

    def test_tree_select_instance_isolated_subassembly_outside_subtree_noop(
        self, root_assembly_id, instance_id
    ):
        asm_id = uuid4()
        outside_id = uuid4()
        inst = _make_instance(outside_id)
        event = SelectionEvent(type=EventType.TREE_SELECT_INSTANCE, instance=inst)
        t = transition(
            SelectionScope.SUBASSEMBLY,
            asm_id,
            VisibilityMode.ISOLATED,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.actions == []


class TestTransitionIsolate:
    """TREE_ISOLATE and TREE_SHOW_ALL."""

    def test_tree_isolate_from_instance(self, root_assembly_id, instance_id):
        event = SelectionEvent(type=EventType.TREE_ISOLATE)
        t = transition(
            SelectionScope.INSTANCE,
            instance_id,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == instance_id
        assert t.visibility_mode == VisibilityMode.ISOLATED
        assert any(a[0] == Action.APPLY_ISOLATE for a in t.actions)
        assert (Action.APPLY_GHOST, None) in t.actions
        visible = next(a[1] for a in t.actions if a[0] == Action.APPLY_ISOLATE)
        assert visible == {instance_id}

    def test_tree_isolate_from_subassembly(self, root_assembly_id, instance_id):
        asm_id = uuid4()
        event = SelectionEvent(type=EventType.TREE_ISOLATE)
        t = transition(
            SelectionScope.SUBASSEMBLY,
            asm_id,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.SUBASSEMBLY
        assert t.active_node_id == asm_id
        assert t.visibility_mode == VisibilityMode.ISOLATED
        assert (Action.APPLY_GHOST, None) in t.actions
        visible = next(a[1] for a in t.actions if a[0] == Action.APPLY_ISOLATE)
        assert visible == {instance_id}

    def test_tree_isolate_from_global_noop(self, root_assembly_id):
        event = SelectionEvent(type=EventType.TREE_ISOLATE)
        t = transition(
            SelectionScope.GLOBAL,
            None,
            VisibilityMode.NORMAL,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=lambda _: set(),
        )
        assert t.scope == SelectionScope.GLOBAL
        assert t.actions == []

    def test_tree_show_all_keeps_scope_clears_isolate(self, root_assembly_id, instance_id):
        """TREE_SHOW_ALL clears isolate and restores ghost for current scope; does not reset scope."""
        event = SelectionEvent(type=EventType.TREE_SHOW_ALL)
        t = transition(
            SelectionScope.INSTANCE,
            instance_id,
            VisibilityMode.ISOLATED,
            InspectionMode.OFF,
            event,
            root_assembly_id=root_assembly_id,
            instances_in_subtree=_subtree(instance_id),
        )
        assert t.scope == SelectionScope.INSTANCE
        assert t.active_node_id == instance_id
        assert t.visibility_mode == VisibilityMode.NORMAL
        assert (Action.APPLY_ISOLATE, None) in t.actions
        assert (Action.APPLY_GHOST, None) in t.actions
