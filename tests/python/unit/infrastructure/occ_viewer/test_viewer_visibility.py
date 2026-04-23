"""Regression tests for ``OccViewerVisibilityMixin.set_isolated_instances``.

Covers two guarantees that together fix "hidden components reappear when I
click in empty space":

1. Manual-hide respected — a component erased via the assembly-tree eye
   (``update_visibility(id, False)``) must stay erased when the controller
   calls ``set_isolated_instances(None)`` to leave isolation / clear picks.
2. Fast-path — calling ``set_isolated_instances`` with an isolation set
   equal to the current one emits zero OCC calls, so repeated empty-space
   clicks in the default (non-isolated) scope pay no per-instance cost on
   large assemblies.
"""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from robotics_olp.infrastructure.occ_viewer.viewer_visibility import (
    OccViewerVisibilityMixin,
)


class _RecordingContext:
    """Captures every Display/Erase call; no real OCC required."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def Display(self, ais: object, _immediate: bool) -> None:  # noqa: N802
        self.calls.append(("Display", ais))

    def Erase(self, ais: object, _immediate: bool) -> None:  # noqa: N802
        self.calls.append(("Erase", ais))

    def UpdateCurrentViewer(self) -> None:  # noqa: N802
        self.calls.append(("UpdateCurrentViewer", None))

    def SetTransparency(self, *_args, **_kwargs) -> None:  # noqa: N802
        pass

    def UnsetTransparency(self, *_args, **_kwargs) -> None:  # noqa: N802
        pass


class _Viewport:
    def __init__(self) -> None:
        self.context = _RecordingContext()


class _Harness(OccViewerVisibilityMixin):
    """Minimal stand-in with just the collaborators the mixin touches."""

    def __init__(self, instance_ids: list[UUID]) -> None:
        self._viewport = _Viewport()
        # AIS handle is opaque to the mixin; use strings so calls are
        # easy to assert on.
        self._uuid_to_ais = {uid: f"ais-{uid}" for uid in instance_ids}
        self._uuid_to_instance: dict[UUID, object] = {}
        self._manual_hidden_instance_ids: set[UUID] = set()
        self._isolation_visible_ids: set[UUID] | None = None
        self._ghosted_uids: set[UUID] = set()

    def _sync_wireframe_overlay_visibility(self) -> None:
        pass

    def _update_scene_coordinate_axes(self) -> None:
        pass


@pytest.fixture
def harness() -> _Harness:
    return _Harness([uuid4() for _ in range(3)])


class TestSetIsolatedInstancesManualHide:
    """``set_isolated_instances(None)`` must not resurrect tree-hidden parts."""

    def test_manual_hide_survives_show_all(self, harness: _Harness) -> None:
        a, b, c = list(harness._uuid_to_ais.keys())
        harness._manual_hidden_instance_ids = {b}
        harness._isolation_visible_ids = {a, c}

        harness.set_isolated_instances(None)

        erases = {call[1] for call in harness._viewport.context.calls if call[0] == "Erase"}
        displays = {call[1] for call in harness._viewport.context.calls if call[0] == "Display"}
        assert harness._uuid_to_ais[b] in erases
        assert harness._uuid_to_ais[a] in displays
        assert harness._uuid_to_ais[c] in displays

    def test_manual_hide_survives_entering_isolation(self, harness: _Harness) -> None:
        a, b, _c = list(harness._uuid_to_ais.keys())
        harness._manual_hidden_instance_ids = {a}

        harness.set_isolated_instances({a, b})

        calls = harness._viewport.context.calls
        erases = {call[1] for call in calls if call[0] == "Erase"}
        displays = {call[1] for call in calls if call[0] == "Display"}
        assert harness._uuid_to_ais[a] in erases
        assert harness._uuid_to_ais[b] in displays


class TestSetIsolatedInstancesFastPath:
    """Equal isolation state must emit no OCC calls."""

    def test_none_to_none_is_noop(self, harness: _Harness) -> None:
        harness._isolation_visible_ids = None
        harness.set_isolated_instances(None)
        assert harness._viewport.context.calls == []

    def test_same_set_is_noop(self, harness: _Harness) -> None:
        a, b, _c = list(harness._uuid_to_ais.keys())
        harness._isolation_visible_ids = {a, b}
        harness.set_isolated_instances({a, b})
        assert harness._viewport.context.calls == []

    def test_different_set_still_runs(self, harness: _Harness) -> None:
        a, b, _c = list(harness._uuid_to_ais.keys())
        harness._isolation_visible_ids = {a}
        harness.set_isolated_instances({b})
        assert harness._viewport.context.calls, "expected Display/Erase on state change"
