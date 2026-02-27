"""Unit tests for SnapResolver."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest

from robotics_olp.domain.model.brep_model import BRepModel, Edge, Face, Vertex
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.model.poi import POIGeometryCache, POITopologyType, POIType
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.domain.services.snap_resolver import SnapMode, SnapResolver

_SNAP = 20
_LOCK = 40
_SNAP_FALLBACK = 40


def _resolver(cache) -> SnapResolver:
    return SnapResolver(
        cache,
        snap_radius_px=_SNAP,
        lock_radius_px=_LOCK,
        snap_radius_fallback_px=_SNAP_FALLBACK,
    )


def _part_with_pois() -> PartDefinition:
    """Part with vertex, edge midpoint, and face centroid POIs."""
    brep = BRepModel(
        vertices=[Vertex(occ_index=0, position=(10.0, 0.0, 0.0))],
        edges=[
            Edge(
                occ_index=0,
                mid_point=(5.0, 0.0, 0.0),
                circle_center=None,
            ),
        ],
        faces=[
            Face(
                occ_index=0,
                centroid=(2.5, 0.0, 0.0),
                centerline=None,
            ),
        ],
    )
    return PartDefinition(brep=brep)


class TestSnapResolverBasics:
    """Basic SnapResolver behaviour."""

    def test_disabled_returns_none(self):
        cache = POIGeometryCache()
        resolver = _resolver(cache)
        part = _part_with_pois()
        inst_id = uuid4()

        result = resolver.resolve(
            pick_result=PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=0),
            mouse_screen_pos=(100, 100),
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.DISABLED,
            project_to_screen=lambda p: (100.0, 100.0),
        )
        assert result is None

    def test_no_pick_returns_none(self):
        cache = POIGeometryCache()
        resolver = _resolver(cache)
        part = _part_with_pois()
        inst_id = uuid4()

        result = resolver.resolve(
            pick_result=None,
            mouse_screen_pos=(100, 100),
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.SELECTION,
            project_to_screen=lambda p: (100.0, 100.0),
        )
        assert result is None

    def test_no_part_returns_none(self):
        cache = POIGeometryCache()
        resolver = _resolver(cache)
        inst_id = uuid4()

        result = resolver.resolve(
            pick_result=PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=0),
            mouse_screen_pos=(100, 100),
            part=None,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.SELECTION,
            project_to_screen=lambda p: (100.0, 100.0),
        )
        assert result is None

    def test_instance_mode_returns_none(self):
        cache = POIGeometryCache()
        resolver = _resolver(cache)
        part = _part_with_pois()
        inst_id = uuid4()

        result = resolver.resolve(
            pick_result=PickResult(mode=PickMode.INSTANCE, instance_id=inst_id),
            mouse_screen_pos=(100, 100),
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.SELECTION,
            project_to_screen=lambda p: (100.0, 100.0),
        )
        assert result is None

    def test_clear_lock(self):
        cache = POIGeometryCache()
        resolver = _resolver(cache)
        resolver.clear_lock()
        # No exception
        assert resolver._locked_instance_id is None


class TestSnapResolverWithCandidates:
    """SnapResolver with POI candidates."""

    def test_face_pick_within_radius_returns_snap_result(self):
        cache = POIGeometryCache()
        resolver = _resolver(cache)
        part = _part_with_pois()
        inst_id = uuid4()
        mouse = (100, 100)
        # Face centroid at (2.5, 0, 0) -> project to (100, 100) so it's within radius
        project = lambda p: (100.0, 100.0)

        result = resolver.resolve(
            pick_result=PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=0),
            mouse_screen_pos=mouse,
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.SELECTION,
            project_to_screen=project,
        )
        assert result is not None
        assert result.instance_id == inst_id
        assert result.world_position == (2.5, 0.0, 0.0)

    def test_outside_radius_returns_none(self):
        cache = POIGeometryCache()
        resolver = _resolver(cache)
        part = _part_with_pois()
        inst_id = uuid4()
        mouse = (100, 100)
        # Project POI far away
        project = lambda p: (200.0, 200.0)

        result = resolver.resolve(
            pick_result=PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=0),
            mouse_screen_pos=mouse,
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.SELECTION,
            project_to_screen=project,
        )
        assert result is None

    def test_hover_lock_retention_within_lock_radius(self):
        """In MEASUREMENT mode, lock is retained when mouse stays within LOCK_RADIUS of origin."""
        cache = POIGeometryCache()
        resolver = _resolver(cache)
        part = _part_with_pois()
        inst_id = uuid4()
        project = lambda p: (100.0, 100.0)

        r1 = resolver.resolve(
            pick_result=PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=0),
            mouse_screen_pos=(100, 100),
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.MEASUREMENT,
            project_to_screen=project,
        )
        assert r1 is not None

        # Mouse moves but stays within LOCK_RADIUS of origin (100,100)
        r2 = resolver.resolve(
            pick_result=PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=0),
            mouse_screen_pos=(100 + _LOCK - 2, 100),
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.MEASUREMENT,
            project_to_screen=project,
        )
        assert r2 is not None
        assert r2.topology_index == r1.topology_index

    def test_hover_lock_release_outside_lock_radius(self):
        """Lock is released when mouse moves outside LOCK_RADIUS of origin."""
        cache = POIGeometryCache()
        resolver = _resolver(cache)
        part = _part_with_pois()
        inst_id = uuid4()
        project = lambda p: (100.0, 100.0)

        r1 = resolver.resolve(
            pick_result=PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=0),
            mouse_screen_pos=(100, 100),
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.MEASUREMENT,
            project_to_screen=project,
        )
        assert r1 is not None

        # Mouse moves far outside LOCK_RADIUS; POI still at (100,100) so not within SNAP_RADIUS of new mouse
        project_far = lambda p: (100.0, 100.0)  # POI stays at 100,100
        r2 = resolver.resolve(
            pick_result=PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=0),
            mouse_screen_pos=(100 + _LOCK + 10, 100),
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.MEASUREMENT,
            project_to_screen=project_far,
        )
        assert r2 is None

    def test_selection_mode_no_hover_lock(self):
        """In SELECTION mode, snap works but no lock is established."""
        cache = POIGeometryCache()
        resolver = _resolver(cache)
        part = _part_with_pois()
        inst_id = uuid4()
        project = lambda p: (100.0, 100.0)

        r1 = resolver.resolve(
            pick_result=PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=0),
            mouse_screen_pos=(100, 100),
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.SELECTION,
            project_to_screen=project,
        )
        assert r1 is not None

        # Move mouse - no lock, so we need POI within SNAP_RADIUS. Project POI far away.
        r2 = resolver.resolve(
            pick_result=PickResult(mode=PickMode.FACE, instance_id=inst_id, face_index=0),
            mouse_screen_pos=(102, 102),
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.SELECTION,
            project_to_screen=lambda p: (200.0, 200.0),
        )
        assert r2 is None  # No lock, POI far away

    def test_vertex_snap(self):
        """Vertex POI snaps when picking vertex."""
        cache = POIGeometryCache()
        resolver = _resolver(cache)
        part = _part_with_pois()
        inst_id = uuid4()
        project = lambda p: (100.0, 100.0)

        r = resolver.resolve(
            pick_result=PickResult(mode=PickMode.VERTEX, instance_id=inst_id, vertex_index=0),
            mouse_screen_pos=(100, 100),
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.SELECTION,
            project_to_screen=project,
        )
        assert r is not None
        assert r.poi_type == POIType.VERTEX
        assert r.topology_type == POITopologyType.VERTEX
        assert r.world_position == (10.0, 0.0, 0.0)

    def test_priority_edge_center_over_edge_midpoint(self):
        """EDGE_CENTER has higher priority than EDGE_MIDPOINT when both within radius."""
        brep = BRepModel(
            vertices=[],
            edges=[
                Edge(
                    occ_index=0,
                    mid_point=(5.0, 0.0, 0.0),
                    circle_center=(0.0, 0.0, 0.0),
                ),
            ],
            faces=[],
        )
        part = PartDefinition(brep=brep)
        cache = POIGeometryCache()
        resolver = _resolver(cache)
        inst_id = uuid4()
        # Both midpoint (5,0,0) and center (0,0,0) project to same spot
        project = lambda p: (100.0, 100.0)

        r = resolver.resolve(
            pick_result=PickResult(mode=PickMode.EDGE, instance_id=inst_id, edge_index=0),
            mouse_screen_pos=(100, 100),
            part=part,
            instance_transform=np.eye(4),
            instance_id=inst_id,
            mode=SnapMode.SELECTION,
            project_to_screen=project,
        )
        assert r is not None
        assert r.poi_type == POIType.EDGE_CENTER
        assert r.topology_type == POITopologyType.EDGE
