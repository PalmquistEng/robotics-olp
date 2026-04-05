"""Unit tests for boundary_edges: boundary polylines and B-Rep edge mapping."""

from __future__ import annotations

import pytest

from robotics_olp.domain.model.brep_model import BRepModel, Edge, Face, SurfaceType
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.infrastructure.panda3d.boundary_edges import (
    boundary_polylines,
    build_boundary_to_brep_map,
    face_boundary_polylines,
    filter_parametric_seam_polylines,
)


def _mesh(vertices: list, triangles: list, face_ranges: list[tuple[int, int]] | None = None):
    """Minimal mesh; face_triangle_ranges default one face per triangle."""
    n = len(vertices)
    if face_ranges is None:
        face_ranges = [(i, i + 1) for i in range(len(triangles))]
    return MeshRepresentation(
        vertices=vertices,
        triangles=triangles,
        normals=[(0.0, 0.0, 1.0)] * n,
        face_triangle_ranges=face_ranges,
    )


class TestBoundaryPolylines:
    """boundary_polylines: mesh boundary edges chained and split at B-Rep vertices."""

    def test_empty_mesh(self):
        mesh = _mesh([], [])
        brep_verts = []
        assert boundary_polylines(mesh, brep_verts) == []

    def test_single_triangle_three_boundary_edges(self):
        # One triangle: all three edges are boundary (count 1)
        mesh = _mesh(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
            [(0, 1, 2)],
        )
        brep_verts = [mesh.vertices[0], mesh.vertices[1], mesh.vertices[2]]
        polys = boundary_polylines(mesh, brep_verts)
        assert len(polys) == 3
        for p in polys:
            assert len(p) == 2

    def test_two_triangles_shared_edge_four_boundary_segments(self):
        # Two triangles sharing one edge; 4 boundary segments
        mesh = _mesh(
            [
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (1.0, 1.0, 0.0),
            ],
            [(0, 1, 2), (1, 3, 2)],
            [(0, 1), (1, 2)],
        )
        brep_verts = [mesh.vertices[i] for i in range(4)]
        polys = boundary_polylines(mesh, brep_verts)
        assert len(polys) == 4
        for p in polys:
            assert len(p) >= 2

class TestFaceBoundaryPolylines:
    """face_boundary_polylines: boundary of a single face as one or more loops."""

    def test_out_of_range_returns_empty(self):
        mesh = _mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
        assert face_boundary_polylines(mesh, -1) == []
        assert face_boundary_polylines(mesh, 1) == []

    def test_single_face_one_triangle_one_loop(self):
        mesh = _mesh(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
            [(0, 1, 2)],
        )
        polys = face_boundary_polylines(mesh, 0)
        assert len(polys) == 1
        # One closed loop: triangle vertices, may close back to start (3 or 4 points)
        assert len(polys[0]) >= 3


class TestBuildBoundaryToBrepMap:
    """build_boundary_to_brep_map: polyline index → B-Rep edge index by endpoints."""

    def test_empty_polys(self):
        brep = BRepModel(vertices=[], edges=[])
        assert build_boundary_to_brep_map([], brep) == []

    def test_single_match(self):
        polys = [[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]]
        brep = BRepModel(
            vertices=[],
            edges=[Edge(occ_index=0, polyline=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])],
        )
        assert build_boundary_to_brep_map(polys, brep) == [0]

    def test_no_match_returns_none(self):
        polys = [[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]]
        brep = BRepModel(vertices=[], edges=[])
        assert build_boundary_to_brep_map(polys, brep) == [None]

    def test_short_poly_returns_none(self):
        polys = [[(0.0, 0.0, 0.0)]]
        brep = BRepModel(vertices=[], edges=[])
        assert build_boundary_to_brep_map(polys, brep) == [None]

    def test_two_edges_same_endpoints_disambiguate_by_midpoint(self):
        # Two arcs same endpoints; closer midpoint wins
        polys = [[(0.0, 0.0, 0.0), (0.5, 0.1, 0.0), (1.0, 0.0, 0.0)]]
        brep = BRepModel(
            vertices=[],
            edges=[
                Edge(occ_index=0, polyline=[(0.0, 0.0, 0.0), (0.5, 0.1, 0.0), (1.0, 0.0, 0.0)]),
                Edge(occ_index=1, polyline=[(0.0, 0.0, 0.0), (0.5, 2.0, 0.0), (1.0, 0.0, 0.0)]),
            ],
        )
        mapping = build_boundary_to_brep_map(polys, brep)
        assert mapping == [0]


class TestFilterParametricSeamPolylines:
    def test_removes_same_face_periodic_seam_and_keeps_other_edges(self):
        polys = [
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],  # mapped seam edge
            [(1.0, 0.0, 0.0), (1.0, 1.0, 0.0)],  # mapped regular edge
            [(2.0, 0.0, 0.0), (2.0, 1.0, 0.0)],  # unmapped edge
        ]
        brep_map = [0, 1, None]
        brep = BRepModel(
            faces=[
                Face(occ_index=0, surface_type=SurfaceType.CYLINDER),
                Face(occ_index=1, surface_type=SurfaceType.PLANE),
                Face(occ_index=2, surface_type=SurfaceType.PLANE),
            ],
            edges=[
                Edge(occ_index=0, polyline=polys[0], adjacent_face_indices=[0, 0]),
                Edge(occ_index=1, polyline=polys[1], adjacent_face_indices=[1, 2]),
            ],
            vertices=[],
        )
        out_polys, out_map = filter_parametric_seam_polylines(polys, brep_map, brep)
        assert out_polys == [polys[1], polys[2]]
        assert out_map == [1, None]
