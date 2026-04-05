"""Unit tests for selection mixin filter and resolve logic."""

from __future__ import annotations

from uuid import uuid4

import pytest

from robotics_olp.domain.model.selection import PickMode, PickResult, SelectionScope, VisibilityMode
from robotics_olp.ui.controllers.selection_mixin import SelectionMixin


def _subtree(*ids):
    """Return a callable that returns the given IDs as the subtree."""
    return lambda _: set(ids)


class _MinimalSelectionMixin(SelectionMixin):
    """Minimal mixin instance for testing filter/resolve logic."""

    def __init__(
        self,
        scope: SelectionScope,
        active_node_id: object | None,
        visibility_mode: VisibilityMode,
        instances_in_subtree,
    ) -> None:
        self._selection_scope = scope
        self._active_node_id = active_node_id
        self._visibility_mode = visibility_mode
        self._instances_in_subtree = instances_in_subtree


class TestFilterPickResultsByScope:
    """_filter_pick_results_by_scope: scope and visibility filtering."""

    def test_global_keeps_only_instance(self):
        mixin = _MinimalSelectionMixin(
            SelectionScope.GLOBAL, None, VisibilityMode.NORMAL, lambda _: set()
        )
        face = PickResult(mode=PickMode.FACE, instance_id=uuid4(), face_index=0)
        inst = PickResult(mode=PickMode.INSTANCE, instance_id=uuid4())
        filtered = mixin._filter_pick_results_by_scope([face, inst])
        assert filtered == [inst]

    def test_global_filters_out_topology(self):
        mixin = _MinimalSelectionMixin(
            SelectionScope.GLOBAL, None, VisibilityMode.NORMAL, lambda _: set()
        )
        face = PickResult(mode=PickMode.FACE, instance_id=uuid4(), face_index=0)
        filtered = mixin._filter_pick_results_by_scope([face])
        assert filtered == []

    def test_subassembly_keeps_instance_in_subtree(self):
        inst_id = uuid4()
        asm_id = object()
        mixin = _MinimalSelectionMixin(
            SelectionScope.SUBASSEMBLY, asm_id, VisibilityMode.NORMAL, _subtree(inst_id)
        )
        inst = PickResult(mode=PickMode.INSTANCE, instance_id=inst_id)
        filtered = mixin._filter_pick_results_by_scope([inst])
        assert filtered == [inst]

    def test_subassembly_filters_instance_outside_subtree(self):
        other_id = uuid4()
        asm_id = object()
        mixin = _MinimalSelectionMixin(
            SelectionScope.SUBASSEMBLY, asm_id, VisibilityMode.NORMAL, _subtree(uuid4())
        )
        inst = PickResult(mode=PickMode.INSTANCE, instance_id=other_id)
        filtered = mixin._filter_pick_results_by_scope([inst])
        assert filtered == []

    def test_instance_keeps_ghosted_instances_and_active_topology(self):
        active_id = uuid4()
        ghost_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.NORMAL, _subtree(active_id, ghost_id)
        )
        face_active = PickResult(mode=PickMode.FACE, instance_id=active_id, face_index=0)
        face_ghost = PickResult(mode=PickMode.FACE, instance_id=ghost_id, face_index=0)
        inst_ghost = PickResult(mode=PickMode.INSTANCE, instance_id=ghost_id)
        inst_active = PickResult(mode=PickMode.INSTANCE, instance_id=active_id)
        filtered = mixin._filter_pick_results_by_scope([face_active, face_ghost, inst_ghost, inst_active])
        assert face_active in filtered
        assert inst_ghost in filtered
        assert face_ghost not in filtered
        assert inst_active not in filtered, "Active instance INSTANCE-mode result is redundant"

    def test_instance_filters_topology_from_ghosted(self):
        active_id = uuid4()
        ghost_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.NORMAL, _subtree(active_id, ghost_id)
        )
        face_ghost = PickResult(mode=PickMode.FACE, instance_id=ghost_id, face_index=0)
        filtered = mixin._filter_pick_results_by_scope([face_ghost])
        assert filtered == []


class TestVisibleInstanceIds:
    """_visible_instance_ids: isolation visibility."""

    def test_normal_returns_none(self):
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, uuid4(), VisibilityMode.NORMAL, lambda _: set()
        )
        assert mixin._visible_instance_ids() is None

    def test_isolated_instance_returns_active_only(self):
        active_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.ISOLATED, _subtree(active_id)
        )
        assert mixin._visible_instance_ids() == {active_id}

    def test_isolated_subassembly_returns_subtree(self):
        asm_id = object()
        inst_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.SUBASSEMBLY, asm_id, VisibilityMode.ISOLATED, _subtree(inst_id)
        )
        assert mixin._visible_instance_ids() == {inst_id}

    def test_isolated_no_active_returns_empty(self):
        mixin = _MinimalSelectionMixin(
            SelectionScope.GLOBAL, None, VisibilityMode.ISOLATED, lambda _: set()
        )
        assert mixin._visible_instance_ids() == set()


class TestFilterWithIsolation:
    """Filter + isolation: only visible instances in popup."""

    def test_isolated_filters_out_non_visible_instance(self):
        active_id = uuid4()
        hidden_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.ISOLATED, _subtree(active_id)
        )
        inst_hidden = PickResult(mode=PickMode.INSTANCE, instance_id=hidden_id)
        filtered = mixin._filter_pick_results_by_scope([inst_hidden])
        assert filtered == []

    def test_isolated_filters_active_instance_mode(self):
        active_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.ISOLATED, _subtree(active_id)
        )
        inst = PickResult(mode=PickMode.INSTANCE, instance_id=active_id)
        filtered = mixin._filter_pick_results_by_scope([inst])
        assert filtered == [], "Active instance INSTANCE-mode result is filtered out"

    def test_isolated_keeps_active_topology(self):
        active_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.ISOLATED, _subtree(active_id)
        )
        face = PickResult(mode=PickMode.FACE, instance_id=active_id, face_index=0)
        filtered = mixin._filter_pick_results_by_scope([face])
        assert filtered == [face]


class TestResolveSingleWhenAllOnActive:
    """_resolve_single_when_all_on_active: direct topology select, no popup."""

    def test_returns_none_when_not_instance_scope(self):
        active_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.GLOBAL, None, VisibilityMode.NORMAL, lambda _: set()
        )
        results = [PickResult(mode=PickMode.FACE, instance_id=active_id, face_index=0)]
        assert mixin._resolve_single_when_all_on_active(results) is None

    def test_returns_none_when_mixed_instances(self):
        active_id = uuid4()
        ghost_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.NORMAL, _subtree(active_id, ghost_id)
        )
        results = [
            PickResult(mode=PickMode.FACE, instance_id=active_id, face_index=0),
            PickResult(mode=PickMode.INSTANCE, instance_id=ghost_id),
        ]
        assert mixin._resolve_single_when_all_on_active(results) is None

    def test_returns_vertex_first_when_all_on_active(self):
        active_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.NORMAL, _subtree(active_id)
        )
        face = PickResult(mode=PickMode.FACE, instance_id=active_id, face_index=0)
        vertex = PickResult(mode=PickMode.VERTEX, instance_id=active_id, vertex_index=0)
        edge = PickResult(mode=PickMode.EDGE, instance_id=active_id, edge_index=0)
        inst = PickResult(mode=PickMode.INSTANCE, instance_id=active_id)
        results = [inst, face, edge, vertex]
        resolved = mixin._resolve_single_when_all_on_active(results)
        assert resolved == vertex

    def test_returns_edge_when_no_vertex(self):
        active_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.NORMAL, _subtree(active_id)
        )
        face = PickResult(mode=PickMode.FACE, instance_id=active_id, face_index=0)
        edge = PickResult(mode=PickMode.EDGE, instance_id=active_id, edge_index=0)
        results = [face, edge]
        resolved = mixin._resolve_single_when_all_on_active(results)
        assert resolved == edge

    def test_returns_face_when_only_face_and_instance(self):
        active_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.NORMAL, _subtree(active_id)
        )
        face = PickResult(mode=PickMode.FACE, instance_id=active_id, face_index=0)
        inst = PickResult(mode=PickMode.INSTANCE, instance_id=active_id)
        results = [inst, face]
        resolved = mixin._resolve_single_when_all_on_active(results)
        assert resolved == face

    def test_returns_instance_when_only_instance(self):
        active_id = uuid4()
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.NORMAL, _subtree(active_id)
        )
        inst = PickResult(mode=PickMode.INSTANCE, instance_id=active_id)
        results = [inst]
        resolved = mixin._resolve_single_when_all_on_active(results)
        assert resolved == inst


class TestPickKey:
    """_pick_key: stable key for deduplication."""

    def test_none_returns_none(self):
        assert SelectionMixin._pick_key(None) is None

    def test_instance_key(self):
        inst_id = uuid4()
        result = PickResult(mode=PickMode.INSTANCE, instance_id=inst_id)
        key = SelectionMixin._pick_key(result)
        assert key == (PickMode.INSTANCE, inst_id, None, None, None)

    def test_face_key(self):
        inst_id = uuid4()
        result = PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=5)
        key = SelectionMixin._pick_key(result)
        assert key == (PickMode.FACE, inst_id, 5, None, None)
