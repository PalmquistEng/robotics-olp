"""Regression tests for memoised geometric scalars on ``MeshRepresentation``.

The property panel rebuilds on every tree click; recomputing
``bounding_box`` / ``surface_area`` / ``volume`` from scratch on a
multi-million-triangle part was the dominant cost. Caching locks in
that perf win — this test asserts the cache is actually in effect by
mutating the private numpy round-trip and checking the scalar doesn't
re-enter the hot path.
"""

from __future__ import annotations

from robotics_olp.domain.model.mesh_model import MeshRepresentation


def _tetra() -> MeshRepresentation:
    """Tiny unit tetra — numbers are stable and easy to eyeball."""
    return MeshRepresentation(
        vertices=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
        triangles=[(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)],
        normals=[(0.0, 0.0, 1.0)] * 4,
        face_triangle_ranges=[(0, 1), (1, 2), (2, 3), (3, 4)],
    )


class TestBoundingBoxCache:
    def test_first_call_populates_cache(self) -> None:
        mesh = _tetra()
        assert not mesh._bounding_box_computed
        bbox = mesh.bounding_box()
        assert mesh._bounding_box_computed
        assert mesh._bounding_box_cache == bbox

    def test_second_call_returns_cached_object(self) -> None:
        mesh = _tetra()
        first = mesh.bounding_box()
        # Scribble over the underlying vertex list — a recomputed bbox
        # would reflect the scribble; a cached one will not.
        mesh.vertices.append((99.0, 99.0, 99.0))
        assert mesh.bounding_box() == first

    def test_empty_mesh_caches_none(self) -> None:
        empty = MeshRepresentation(vertices=[], triangles=[], normals=[])
        assert empty.bounding_box() is None
        assert empty._bounding_box_computed
        assert empty.bounding_box() is None


class TestSurfaceAreaCache:
    def test_second_call_returns_cached_value(self) -> None:
        mesh = _tetra()
        first = mesh.surface_area()
        assert mesh._surface_area_cache == first
        mesh.vertices.append((99.0, 99.0, 99.0))
        assert mesh.surface_area() == first

    def test_empty_mesh_caches_zero(self) -> None:
        empty = MeshRepresentation(vertices=[], triangles=[], normals=[])
        assert empty.surface_area() == 0.0
        assert empty._surface_area_cache == 0.0


class TestVolumeCache:
    def test_second_call_returns_cached_value(self) -> None:
        mesh = _tetra()
        first = mesh.volume()
        assert mesh._volume_cache == first
        mesh.vertices.append((99.0, 99.0, 99.0))
        assert mesh.volume() == first

    def test_empty_mesh_caches_zero(self) -> None:
        empty = MeshRepresentation(vertices=[], triangles=[], normals=[])
        assert empty.volume() == 0.0
        assert empty._volume_cache == 0.0
