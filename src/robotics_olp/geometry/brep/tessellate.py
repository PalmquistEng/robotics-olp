"""
Tessellate OCC shape into MeshRepresentation (part-local coordinates).

Face order must match BRepModel.faces (same exploration order as extract_brep).
Instance transforms are never baked; they belong on ComponentInstance.
"""

from __future__ import annotations

import math

from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.BRep import BRep_Tool
from OCC.Core.TopLoc import TopLoc_Location

from robotics_olp.domain.model.brep_model import BRepModel
from robotics_olp.domain.model.mesh_model import MeshRepresentation

Point3 = tuple[float, float, float]


def _compute_normals_from_triangles(
    vertices: list[Point3],
    triangles: list[tuple[int, int, int]],
) -> list[Point3]:
    nx = [0.0] * len(vertices)
    ny = [0.0] * len(vertices)
    nz = [0.0] * len(vertices)
    for i0, i1, i2 in triangles:
        v0, v1, v2 = vertices[i0], vertices[i1], vertices[i2]
        e1x, e1y, e1z = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        e2x, e2y, e2z = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        cx = e1y * e2z - e1z * e2y
        cy = e1z * e2x - e1x * e2z
        cz = e1x * e2y - e1y * e2x
        for idx in (i0, i1, i2):
            nx[idx] += cx
            ny[idx] += cy
            nz[idx] += cz
    normals: list[Point3] = []
    for i in range(len(vertices)):
        L = math.sqrt(nx[i] * nx[i] + ny[i] * ny[i] + nz[i] * nz[i])
        normals.append((nx[i] / L, ny[i] / L, nz[i] / L) if L > 1e-12 else (0.0, 0.0, 1.0))
    return normals


def tessellate(shape: TopoDS_Shape, brep_model: BRepModel) -> MeshRepresentation:
    """
    Tessellate shape in part-local coordinates; face order matches brep_model.faces.

    Shape must already be meshed (e.g. after BRepMesh_IncrementalMesh). Reads existing
    triangulation per face. Never applies instance transform; mesh stays local.
    """
    vertices: list[Point3] = []
    triangles: list[tuple[int, int, int]] = []
    face_triangle_ranges: list[tuple[int, int]] = []
    vert_count = 0

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    face_index = 0
    while exp.More():
        face = topods.Face(exp.Current())
        loc = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation(face, loc)
        reversed_ = face.Orientation() == TopAbs_REVERSED
        trsf = face.Location().Transformation()

        tri_start = len(triangles)
        if triangulation:
            for i in range(1, triangulation.NbNodes() + 1):
                p = triangulation.Node(i)
                q = p.Transformed(trsf)
                vertices.append((q.X(), q.Y(), q.Z()))
            for i in range(1, triangulation.NbTriangles() + 1):
                tri = triangulation.Triangle(i)
                i1, i2, i3 = tri.Get()
                if reversed_:
                    triangles.append((vert_count + i1 - 1, vert_count + i3 - 1, vert_count + i2 - 1))
                else:
                    triangles.append((vert_count + i1 - 1, vert_count + i2 - 1, vert_count + i3 - 1))
            vert_count += triangulation.NbNodes()
        tri_end = len(triangles)
        face_triangle_ranges.append((tri_start, tri_end))
        face_index += 1
        exp.Next()

    normals = _compute_normals_from_triangles(vertices, triangles)
    return MeshRepresentation(
        vertices=vertices,
        triangles=triangles,
        normals=normals,
        face_triangle_ranges=face_triangle_ranges,
    )
