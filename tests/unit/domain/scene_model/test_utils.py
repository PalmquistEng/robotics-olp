"""Unit tests for domain scene_model utils (offset, merge, transform)."""

from __future__ import annotations

import numpy as np
import pytest

from robotics_olp.domain.scene_model.mesh import EdgeData, MeshData
from robotics_olp.domain.scene_model.utils import (
    build_grid_placement,
    merge_edges_list,
    merge_meshes,
    offset_edges,
    offset_mesh,
    transform_edges,
    transform_mesh,
)


def _tri(v0, v1, v2):
    return (v0, v1, v2)


class TestOffsetMesh:
    """offset_mesh translates vertices; normals and triangles unchanged."""

    def test_translate(self):
        mesh = MeshData(
            vertices=[(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)],
            normals=[(0, 0, 1), (0, 0, 1)],
            triangles=[(0, 1, 0)],
        )
        out = offset_mesh(mesh, 10.0, 20.0, 30.0)
        assert out.vertices == [(11.0, 22.0, 33.0), (14.0, 25.0, 36.0)]
        assert out.normals == mesh.normals
        assert out.triangles == mesh.triangles

    def test_zero_no_change(self):
        mesh = MeshData(vertices=[(1, 2, 3)], normals=[(0, 0, 1)], triangles=[])
        out = offset_mesh(mesh, 0, 0, 0)
        assert out.vertices == [(1, 2, 3)]


class TestOffsetEdges:
    """offset_edges translates all polyline points."""

    def test_translate(self):
        edges = EdgeData(polylines=[[(0, 0, 0), (1, 0, 0)], [(2, 2, 2)]])
        out = offset_edges(edges, 1.0, 2.0, 3.0)
        assert out.polylines == [[(1.0, 2.0, 3.0), (2.0, 2.0, 3.0)], [(3.0, 4.0, 5.0)]]


class TestMergeMeshes:
    """merge_meshes concatenates vertices/normals and reindexes triangles."""

    def test_empty_returns_empty(self):
        out = merge_meshes([])
        assert out.vertices == []
        assert out.normals == []
        assert out.triangles == []

    def test_single_unchanged(self):
        mesh = MeshData(
            vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0)],
            normals=[(0, 0, 1)] * 3,
            triangles=[(0, 1, 2)],
        )
        out = merge_meshes([mesh])
        assert len(out.vertices) == 3
        assert out.triangles == [(0, 1, 2)]

    def test_two_meshes_reindex(self):
        a = MeshData(
            vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0)],
            normals=[(0, 0, 1)] * 3,
            triangles=[(0, 1, 2)],
        )
        b = MeshData(
            vertices=[(10, 0, 0), (11, 0, 0), (10, 1, 0)],
            normals=[(0, 0, 1)] * 3,
            triangles=[(0, 1, 2)],
        )
        out = merge_meshes([a, b])
        assert len(out.vertices) == 6
        assert out.triangles == [(0, 1, 2), (3, 4, 5)]


class TestMergeEdgesList:
    """merge_edges_list concatenates polylines."""

    def test_empty_returns_empty(self):
        out = merge_edges_list([])
        assert out.polylines == []

    def test_concatenate(self):
        e1 = EdgeData(polylines=[[(0, 0, 0)]])
        e2 = EdgeData(polylines=[[(1, 1, 1)], [(2, 2, 2)]])
        out = merge_edges_list([e1, e2])
        assert len(out.polylines) == 3
        assert out.polylines[0] == [(0, 0, 0)]
        assert out.polylines[1] == [(1, 1, 1)]


class TestTransformMesh:
    """transform_mesh applies 4x4: vertices full, normals rotation-only."""

    def test_identity_no_change(self):
        mesh = MeshData(
            vertices=[(1.0, 2.0, 3.0)],
            normals=[(0.0, 0.0, 1.0)],
            triangles=[],
        )
        I = np.eye(4, dtype=np.float64)
        out = transform_mesh(mesh, I)
        assert out.vertices == [(1.0, 2.0, 3.0)]
        assert out.normals == [(0.0, 0.0, 1.0)]

    def test_translation_only(self):
        mesh = MeshData(
            vertices=[(0.0, 0.0, 0.0)],
            normals=[(0, 0, 1)],
            triangles=[],
        )
        tr = np.eye(4, dtype=np.float64)
        tr[0, 3] = 10.0
        tr[1, 3] = 20.0
        tr[2, 3] = 30.0
        out = transform_mesh(mesh, tr)
        assert out.vertices == [(10.0, 20.0, 30.0)]
        assert out.normals == [(0.0, 0.0, 1.0)]

    def test_rotation_renormalizes_normals(self):
        """Normals are transformed by 3x3 only and renormalized."""
        # 90° rotation around Z: (0,1,0) -> (-1,0,0) as normal
        mesh = MeshData(
            vertices=[(1.0, 0.0, 0.0)],
            normals=[(0.0, 1.0, 0.0)],
            triangles=[],
        )
        c, s = 0.0, 1.0  # cos(90), sin(90)
        tr = np.array(
            [
                [c, -s, 0, 0],
                [s, c, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float64,
        )
        out = transform_mesh(mesh, tr)
        # Vertex (1,0,0) -> (0,1,0)
        assert out.vertices[0][0] == pytest.approx(0.0)
        assert out.vertices[0][1] == pytest.approx(1.0)
        # Normal (0,1,0) -> (-1,0,0) normalized
        assert out.normals[0][0] == pytest.approx(-1.0)
        assert out.normals[0][1] == pytest.approx(0.0)
        assert out.normals[0][2] == pytest.approx(0.0)

    def test_zero_length_normal_fallback(self):
        """Zero-length transformed normal becomes (0, 0, 1)."""
        mesh = MeshData(
            vertices=[(0.0, 0.0, 0.0)],
            normals=[(1.0, 0.0, 0.0)],
            triangles=[],
        )
        # Scale X by 0 so normal becomes (0,0,0) -> fallback (0,0,1)
        tr = np.diag([0.0, 1.0, 1.0, 1.0]).astype(np.float64)
        out = transform_mesh(mesh, tr)
        assert out.normals[0] == (0.0, 0.0, 1.0)


class TestTransformEdges:
    """transform_edges applies 4x4 to each point."""

    def test_translation(self):
        edges = EdgeData(polylines=[[(0, 0, 0), (1, 0, 0)]])
        tr = np.eye(4, dtype=np.float64)
        tr[0, 3] = 5.0
        tr[1, 3] = 10.0
        out = transform_edges(edges, tr)
        assert out.polylines == [[(5.0, 10.0, 0.0), (6.0, 10.0, 0.0)]]


class TestBuildGridPlacement:
    """build_grid_placement places copies in a grid."""

    def test_1x1_unchanged(self):
        mesh = MeshData(vertices=[(0, 0, 0)], normals=[(0, 0, 1)], triangles=[])
        edges = EdgeData(polylines=[])
        m, e = build_grid_placement(mesh, edges, 1, 1, 100.0)
        assert len(m.vertices) == 1
        assert m.vertices[0] == (0.0, 0.0, 0.0)

    def test_2x2_four_copies(self):
        mesh = MeshData(vertices=[(0, 0, 0)], normals=[(0, 0, 1)], triangles=[])
        edges = EdgeData(polylines=[[(0, 0, 0)]])
        m, e = build_grid_placement(mesh, edges, 2, 2, 50.0)
        assert len(m.vertices) == 4
        # row 0: (0,0), (50,0); row 1: (0,50), (50,50)
        assert (0.0, 0.0, 0.0) in m.vertices
        assert (50.0, 0.0, 0.0) in m.vertices
        assert (0.0, 50.0, 0.0) in m.vertices
        assert (50.0, 50.0, 0.0) in m.vertices
        assert len(e.polylines) == 4
