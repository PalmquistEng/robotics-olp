"""
Tessellate OCC shape into MeshRepresentation (part-local coordinates).

Face order must match BRepModel.faces (same exploration order as extract_brep).
Instance transforms are never baked; they belong on ComponentInstance.
"""

from __future__ import annotations

import numpy as np
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.BRep import BRep_Tool
from OCC.Core.TopLoc import TopLoc_Location

from robotics_olp.domain.model.brep_model import BRepModel
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.core_types import Point3


def _compute_normals_from_triangles(
    vertices: list[Point3],
    triangles: list[tuple[int, int, int]],
) -> list[Point3]:
    """Area-weighted vertex normals via vectorized numpy cross products."""
    if not triangles:
        return [(0.0, 0.0, 1.0)] * len(vertices)

    verts = np.array(vertices, dtype=np.float64)
    tris = np.array(triangles, dtype=np.intp)

    v0 = verts[tris[:, 0]]
    face_normals = np.cross(verts[tris[:, 1]] - v0, verts[tris[:, 2]] - v0)

    normals = np.zeros_like(verts)
    np.add.at(normals, tris[:, 0], face_normals)
    np.add.at(normals, tris[:, 1], face_normals)
    np.add.at(normals, tris[:, 2], face_normals)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    np.maximum(lengths, 1e-12, out=lengths)
    normals /= lengths

    return [(float(row[0]), float(row[1]), float(row[2])) for row in normals]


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
