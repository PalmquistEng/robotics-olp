"""
Adapter: Open CASCADE shape -> plain mesh/edge data.
This is the only module that should import OCC when converting shapes for display.
The viewer (Panda3D) consumes only these data structures and has no OCC dependency.
"""

from __future__ import annotations

import math
from typing import Any

from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCC.Core.TopoDS import topods
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.TopLoc import TopLoc_Location

from models import EdgeData, MeshData

Point3 = tuple[float, float, float]


def _compute_normals_from_triangles(
    vertices: list[Point3],
    triangles: list[tuple[int, int, int]],
) -> list[Point3]:
    """Compute smooth vertex normals by averaging adjacent face normals."""
    nx = [0.0] * len(vertices)
    ny = [0.0] * len(vertices)
    nz = [0.0] * len(vertices)

    for i0, i1, i2 in triangles:
        v0 = vertices[i0]
        v1 = vertices[i1]
        v2 = vertices[i2]
        # Two edge vectors
        e1x, e1y, e1z = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        e2x, e2y, e2z = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        # Cross product (face normal, area-weighted)
        cx = e1y * e2z - e1z * e2y
        cy = e1z * e2x - e1x * e2z
        cz = e1x * e2y - e1y * e2x
        # Accumulate for each vertex of the triangle
        for idx in (i0, i1, i2):
            nx[idx] += cx
            ny[idx] += cy
            nz[idx] += cz

    # Normalise
    normals: list[Point3] = []
    for i in range(len(vertices)):
        length = math.sqrt(nx[i] * nx[i] + ny[i] * ny[i] + nz[i] * nz[i])
        if length > 1e-12:
            normals.append((nx[i] / length, ny[i] / length, nz[i] / length))
        else:
            normals.append((0.0, 0.0, 1.0))
    return normals


def shape_to_mesh(shape: Any) -> MeshData:
    """
    Extract triangulated mesh from an OCC shape.
    Returns MeshData (vertices, normals, triangles).

    Normals are always computed from triangle geometry (cross products,
    area-weighted, per-vertex averaged).  This is more reliable than OCC's
    triangulation normals which may be missing or inconsistent for curved
    surfaces.
    """
    vertices: list[Point3] = []
    triangles: list[tuple[int, int, int]] = []

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    vert_count = 0

    while exp.More():
        face = topods.Face(exp.Current())
        loc = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation(face, loc)
        reversed = face.Orientation() == TopAbs_REVERSED
        trsf = face.Location().Transformation()

        if triangulation:
            for i in range(1, triangulation.NbNodes() + 1):
                p = triangulation.Node(i)
                q = p.Transformed(trsf)
                vertices.append((q.X(), q.Y(), q.Z()))

            for i in range(1, triangulation.NbTriangles() + 1):
                tri = triangulation.Triangle(i)
                i1, i2, i3 = tri.Get()
                if reversed:
                    triangles.append((vert_count + i1 - 1, vert_count + i3 - 1, vert_count + i2 - 1))
                else:
                    triangles.append((vert_count + i1 - 1, vert_count + i2 - 1, vert_count + i3 - 1))

            vert_count += triangulation.NbNodes()

        exp.Next()

    # Always compute normals from triangle geometry
    normals = _compute_normals_from_triangles(vertices, triangles)

    return MeshData(vertices=vertices, normals=normals, triangles=triangles)


def mesh_to_boundary_edges(mesh_data: MeshData) -> EdgeData:
    """
    Extract boundary edges from a mesh so drawn lines exactly match the
    triangulation. An edge is a boundary edge if it belongs to exactly one
    triangle. This keeps edge lines in sync with the mesh.
    """
    vertices = mesh_data.vertices
    triangles = mesh_data.triangles

    # Count how many triangles each (undirected) edge belongs to
    edge_count: dict[tuple[int, int], int] = {}
    for i0, i1, i2 in triangles:
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (min(a, b), max(a, b))
            edge_count[key] = edge_count.get(key, 0) + 1

    # Boundary edges appear in exactly one triangle
    polylines: list[list[Point3]] = []
    for (a, b), count in edge_count.items():
        if count == 1:
            polylines.append([vertices[a], vertices[b]])

    return EdgeData(polylines=polylines)


def shape_to_edges(shape: Any, samples_per_edge: int = 20) -> EdgeData:
    """
    Extract B-rep edges as polylines (list of point lists).
    """
    polylines: list[list[Point3]] = []
    exp = TopExp_Explorer(shape, TopAbs_EDGE)

    while exp.More():
        edge = topods.Edge(exp.Current())
        trsf = edge.Location().Transformation()
        adaptor = BRepAdaptor_Curve(edge)
        first = adaptor.FirstParameter()
        last = adaptor.LastParameter()

        step = (last - first) / max(1, samples_per_edge - 1)
        pts: list[Point3] = []
        for i in range(samples_per_edge):
            u = first + i * step
            p = adaptor.Value(u)
            q = p.Transformed(trsf)
            pts.append((q.X(), q.Y(), q.Z()))
        polylines.append(pts)

        exp.Next()

    return EdgeData(polylines=polylines)
