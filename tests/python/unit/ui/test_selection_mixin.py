"""Unit tests for selection mixin filter and resolve logic."""

from __future__ import annotations

from uuid import uuid4

import pytest

from robotics_olp.domain.model.selection import PickMode, PickResult, SelectionScope, VisibilityMode
from robotics_olp.ui.controllers.selection_mixin import SelectionMixin


def _subtree(*ids):
    """Return a callable that returns the given IDs as the subtree."""
    return lambda _: set(ids)


class _FakeViewer:
    """Records the hit list passed to ``_choose_pick_from_ordered_hits`` and
    returns a caller-controlled pick. Lets these tests exercise the mixin
    gating logic without standing up a real OCC viewer — the priority /
    adjacency rules live in the viewer and are tested separately.
    """

    def __init__(self, to_return: PickResult | None = None) -> None:
        self.to_return = to_return
        self.calls: list[list[PickResult]] = []

    def _choose_pick_from_ordered_hits(
        self, hits: list[PickResult],
    ) -> PickResult | None:
        self.calls.append(list(hits))
        return self.to_return


class _MinimalSelectionMixin(SelectionMixin):
    """Minimal mixin instance for testing filter/resolve logic."""

    def __init__(
        self,
        scope: SelectionScope,
        active_node_id: object | None,
        visibility_mode: VisibilityMode,
        instances_in_subtree,
        viewer: _FakeViewer | None = None,
    ) -> None:
        self._selection_scope = scope
        self._active_node_id = active_node_id
        self._visibility_mode = visibility_mode
        self._instances_in_subtree = instances_in_subtree
        self._viewer = viewer if viewer is not None else _FakeViewer()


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
    """_resolve_single_when_all_on_active: gate + delegation to viewer.

    The priority rule (vertex > edge > face, face/edge adjacency etc.)
    moved into ``viewer._choose_pick_from_ordered_hits`` because it
    needs access to OCC subshapes to test adjacency. These unit tests
    therefore only verify the **gating** behaviour (scope, same-instance
    check) and that the gate-passing call delegates to the viewer.
    The priority rule itself is covered by the viewer-level tests.
    """

    def test_returns_none_when_not_instance_scope(self):
        active_id = uuid4()
        viewer = _FakeViewer(to_return=object())
        mixin = _MinimalSelectionMixin(
            SelectionScope.GLOBAL, None, VisibilityMode.NORMAL,
            lambda _: set(), viewer=viewer,
        )
        results = [PickResult(mode=PickMode.FACE, instance_id=active_id, face_index=0)]
        assert mixin._resolve_single_when_all_on_active(results) is None
        assert viewer.calls == [], "must not reach viewer when gate fails"

    def test_returns_none_when_mixed_instances(self):
        active_id = uuid4()
        ghost_id = uuid4()
        viewer = _FakeViewer(to_return=object())
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.NORMAL,
            _subtree(active_id, ghost_id), viewer=viewer,
        )
        results = [
            PickResult(mode=PickMode.FACE, instance_id=active_id, face_index=0),
            PickResult(mode=PickMode.INSTANCE, instance_id=ghost_id),
        ]
        assert mixin._resolve_single_when_all_on_active(results) is None
        assert viewer.calls == [], "must not reach viewer when gate fails"

    def test_delegates_to_viewer_when_all_on_active(self):
        active_id = uuid4()
        expected = PickResult(
            mode=PickMode.VERTEX, instance_id=active_id, vertex_index=0,
        )
        viewer = _FakeViewer(to_return=expected)
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.NORMAL,
            _subtree(active_id), viewer=viewer,
        )
        results = [
            PickResult(mode=PickMode.INSTANCE, instance_id=active_id),
            PickResult(mode=PickMode.FACE, instance_id=active_id, face_index=0),
            PickResult(mode=PickMode.EDGE, instance_id=active_id, edge_index=0),
            expected,
        ]

        resolved = mixin._resolve_single_when_all_on_active(results)

        assert resolved is expected
        assert viewer.calls == [results], "mixin must pass the hit list through unchanged"

    def test_delegates_even_when_viewer_returns_none(self):
        active_id = uuid4()
        viewer = _FakeViewer(to_return=None)
        mixin = _MinimalSelectionMixin(
            SelectionScope.INSTANCE, active_id, VisibilityMode.NORMAL,
            _subtree(active_id), viewer=viewer,
        )
        results = [PickResult(mode=PickMode.INSTANCE, instance_id=active_id)]

        assert mixin._resolve_single_when_all_on_active(results) is None
        assert viewer.calls == [results]


class TestPickKey:
    """_pick_key: stable dedup key covering every discriminating PickResult field.

    The tuple grew as PickResult gained POI / source / measurement fields;
    these tests pin the full shape so accidental shrinks (which would
    cause pick de-duplication to collapse distinct hits) stay loud.
    """

    def test_none_returns_none(self):
        assert SelectionMixin._pick_key(None) is None

    def test_instance_key(self):
        inst_id = uuid4()
        result = PickResult(mode=PickMode.INSTANCE, instance_id=inst_id)
        key = SelectionMixin._pick_key(result)
        assert key == (
            PickMode.INSTANCE,
            inst_id,
            None,  # face_index
            None,  # edge_index
            None,  # vertex_index
            None,  # poi_kind
            None,  # source_edge_index
            None,  # source_face_index
            False,  # measurement_face_boundary_only
        )

    def test_face_key(self):
        inst_id = uuid4()
        result = PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=5)
        key = SelectionMixin._pick_key(result)
        assert key == (
            PickMode.FACE,
            inst_id,
            5,
            None,
            None,
            None,
            None,
            None,
            False,
        )

    def test_boundary_only_face_has_distinct_key(self):
        """Same face-index but boundary_only=True must not dedup with the regular hit."""
        inst_id = uuid4()
        face = PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=5)
        face_boundary = PickResult(
            mode=PickMode.FACE,
            instance_id=inst_id,
            face_index=5,
            measurement_face_boundary_only=True,
        )
        assert SelectionMixin._pick_key(face) != SelectionMixin._pick_key(face_boundary)
