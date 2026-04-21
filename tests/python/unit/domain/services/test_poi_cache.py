"""Unit tests for the POI geometry cache builder.

:func:`build_pois_for_part` walks a part's BRep and emits one or more
:class:`POIEntry` rows per topology feature — the measurement / snap
pipeline downstream relies on:

* Every vertex producing exactly one ``VERTEX`` POI at its position.
* Every edge that has a ``mid_point`` producing an ``EDGE_MIDPOINT`` POI,
  and every *circular* edge additionally producing an ``EDGE_CENTER`` POI
  at the circle centre.
* Every face with a ``centroid`` producing a ``FACE_CENTROID`` POI, and
  every face with a ``centerline`` (cylindrical) additionally producing
  a ``CYLINDER_AXIS_POINT`` POI.
* The builder being idempotent per part (second call is a no-op) and
  correctly segregating multiple parts (no cross-part key collisions).
"""

from __future__ import annotations

from robotics_olp.domain.model.brep_model import (
    BRepModel,
    Edge,
    Face,
    SurfaceType,
    Vertex,
)
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.model.poi import (
    POIGeometryCache,
    POITopologyType,
    POIType,
)
from robotics_olp.domain.services.poi_cache import (
    build_pois_for_part,
    get_or_build_pois,
)


def _vertex_only_part() -> PartDefinition:
    brep = BRepModel(
        vertices=[
            Vertex(occ_index=0, position=(0.0, 0.0, 0.0)),
            Vertex(occ_index=1, position=(10.0, 20.0, 30.0)),
        ],
    )
    return PartDefinition(brep=brep)


def _full_feature_part() -> PartDefinition:
    """Part with every POI-producing feature type."""
    brep = BRepModel(
        vertices=[Vertex(occ_index=0, position=(0.0, 0.0, 0.0))],
        edges=[
            # Straight edge — has a midpoint, no circle centre.
            Edge(
                occ_index=0,
                mid_point=(5.0, 0.0, 0.0),
                direction=(1.0, 0.0, 0.0),
            ),
            # Circular edge — has both a midpoint and a circle centre.
            Edge(
                occ_index=1,
                mid_point=(0.0, 5.0, 0.0),
                circle_center=(0.0, 0.0, 0.0),
                circle_normal=(0.0, 0.0, 1.0),
                radius=5.0,
            ),
        ],
        faces=[
            # Planar face — centroid + plane normal only.
            Face(
                occ_index=0,
                surface_type=SurfaceType.PLANE,
                centroid=(1.0, 2.0, 3.0),
                plane_normal=(0.0, 0.0, 1.0),
            ),
            # Cylindrical face — centroid *and* centerline (axis POI).
            Face(
                occ_index=1,
                surface_type=SurfaceType.CYLINDER,
                centroid=(0.0, 0.0, 5.0),
                axis=(0.0, 0.0, 1.0),
                radius=3.0,
                centerline=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ),
        ],
    )
    return PartDefinition(brep=brep)


class TestBuildPOIsForPart:
    """``build_pois_for_part`` extraction coverage."""

    def test_vertex_poi_per_vertex(self):
        part = _vertex_only_part()
        cache = POIGeometryCache()
        build_pois_for_part(cache, part)

        entries = cache.get_all_for_part(part.id)
        assert len(entries) == 2
        positions = sorted(e.position for e in entries)
        assert positions == [(0.0, 0.0, 0.0), (10.0, 20.0, 30.0)]
        assert all(e.poi_type == POIType.VERTEX for e in entries)
        assert all(e.topology_type == POITopologyType.VERTEX for e in entries)
        # topology_index matches the enumerate() order in the builder.
        by_idx = {e.topology_index: e for e in entries}
        assert by_idx[0].position == (0.0, 0.0, 0.0)
        assert by_idx[1].position == (10.0, 20.0, 30.0)

    def test_edge_midpoint_and_circle_center_pois(self):
        part = _full_feature_part()
        cache = POIGeometryCache()
        build_pois_for_part(cache, part)

        edge_entries = [
            e for e in cache.get_all_for_part(part.id)
            if e.topology_type == POITopologyType.EDGE
        ]
        # Straight edge 0 → 1 midpoint POI; circle edge 1 → midpoint + center.
        by_key = {(e.poi_type, e.topology_index): e for e in edge_entries}
        assert (POIType.EDGE_MIDPOINT, 0) in by_key
        assert (POIType.EDGE_MIDPOINT, 1) in by_key
        assert (POIType.EDGE_CENTER, 1) in by_key
        # Straight edge must NOT produce an EDGE_CENTER.
        assert (POIType.EDGE_CENTER, 0) not in by_key

        center_entry = by_key[(POIType.EDGE_CENTER, 1)]
        assert center_entry.position == (0.0, 0.0, 0.0)
        assert center_entry.radius == 5.0
        assert center_entry.normal == (0.0, 0.0, 1.0)

    def test_face_centroid_and_cylinder_axis_pois(self):
        part = _full_feature_part()
        cache = POIGeometryCache()
        build_pois_for_part(cache, part)

        face_entries = [
            e for e in cache.get_all_for_part(part.id)
            if e.topology_type == POITopologyType.FACE
        ]
        by_key = {(e.poi_type, e.topology_index): e for e in face_entries}
        # Every face yields a FACE_CENTROID…
        assert (POIType.FACE_CENTROID, 0) in by_key
        assert (POIType.FACE_CENTROID, 1) in by_key
        # …cylindrical face ALSO yields a CYLINDER_AXIS_POINT.
        assert (POIType.CYLINDER_AXIS_POINT, 1) in by_key
        # Planar face does not produce a cylinder axis POI.
        assert (POIType.CYLINDER_AXIS_POINT, 0) not in by_key

        axis_entry = by_key[(POIType.CYLINDER_AXIS_POINT, 1)]
        assert axis_entry.position == (0.0, 0.0, 0.0)
        assert axis_entry.direction == (0.0, 0.0, 1.0)
        assert axis_entry.radius == 3.0

    def test_idempotent_second_call_is_noop(self):
        part = _full_feature_part()
        cache = POIGeometryCache()
        build_pois_for_part(cache, part)
        count_after_first = len(cache)
        build_pois_for_part(cache, part)
        assert len(cache) == count_after_first
        assert cache.is_part_built(part.id) is True

    def test_edge_without_mid_point_yields_no_poi(self):
        brep = BRepModel(edges=[Edge(occ_index=0)])  # mid_point defaults to None
        part = PartDefinition(brep=brep)
        cache = POIGeometryCache()
        build_pois_for_part(cache, part)
        assert cache.get_all_for_part(part.id) == []

    def test_face_without_centroid_yields_no_poi(self):
        brep = BRepModel(faces=[Face(occ_index=0)])  # centroid defaults to None
        part = PartDefinition(brep=brep)
        cache = POIGeometryCache()
        build_pois_for_part(cache, part)
        assert cache.get_all_for_part(part.id) == []


class TestCacheMultiPart:
    """Multiple parts share one cache without clobbering each other."""

    def test_two_parts_keyed_independently(self):
        part_a = _vertex_only_part()
        part_b = _vertex_only_part()  # different UUID, same BRep
        assert part_a.id != part_b.id

        cache = POIGeometryCache()
        build_pois_for_part(cache, part_a)
        build_pois_for_part(cache, part_b)

        assert len(cache.get_all_for_part(part_a.id)) == 2
        assert len(cache.get_all_for_part(part_b.id)) == 2
        assert len(cache) == 4

    def test_cache_get_returns_specific_entry(self):
        part = _full_feature_part()
        cache = POIGeometryCache()
        build_pois_for_part(cache, part)

        entry = cache.get(part.id, POIType.EDGE_CENTER, 1)
        assert entry is not None
        assert entry.position == (0.0, 0.0, 0.0)
        assert cache.get(part.id, POIType.EDGE_CENTER, 0) is None


class TestCacheClearAndBuiltMarker:
    """``clear`` resets both the cache and the ``is_part_built`` flag."""

    def test_clear_resets_cache_and_marker(self):
        part = _full_feature_part()
        cache = POIGeometryCache()
        build_pois_for_part(cache, part)
        assert len(cache) > 0
        assert cache.is_part_built(part.id) is True

        cache.clear()
        assert len(cache) == 0
        assert cache.is_part_built(part.id) is False
        # After clear, build again works.
        build_pois_for_part(cache, part)
        assert len(cache) > 0


class TestGetOrBuildPOIs:
    """Convenience entry point: build-then-return."""

    def test_first_call_builds_and_returns(self):
        part = _full_feature_part()
        cache = POIGeometryCache()
        assert cache.is_part_built(part.id) is False
        entries = get_or_build_pois(cache, part)
        assert cache.is_part_built(part.id) is True
        assert len(entries) > 0
        assert all(
            e.topology_type in
            (POITopologyType.VERTEX, POITopologyType.EDGE, POITopologyType.FACE)
            for e in entries
        )

    def test_second_call_returns_same_entries_without_rebuild(self):
        part = _full_feature_part()
        cache = POIGeometryCache()
        first = get_or_build_pois(cache, part)
        second = get_or_build_pois(cache, part)
        assert len(first) == len(second)
        first_keys = {(e.poi_type, e.topology_index) for e in first}
        second_keys = {(e.poi_type, e.topology_index) for e in second}
        assert first_keys == second_keys
