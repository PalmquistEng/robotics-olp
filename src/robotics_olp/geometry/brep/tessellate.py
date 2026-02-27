"""
Tessellate OCC shape into MeshRepresentation (part-local coordinates).

Face order must match BRepModel.faces (same exploration order as extract_brep).
Instance transforms are never baked; they belong on ComponentInstance.
"""

from __future__ import annotations

import logging

import numpy as np
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.gp import gp_Pnt, gp_Vec

from robotics_olp.domain.model.brep_model import BRepModel
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.core_types import Point3

_log = logging.getLogger(__name__)


def _compute_normals_from_triangles(
    vertices: list[Point3],
    triangles: list[tuple[int, int, int]],
) -> list[Point3]:
    """Area-weighted vertex normals via vectorized numpy cross products (fallback)."""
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


def _surface_normals_for_face(
    face,
    triangulation,
    reversed_: bool,
    face_verts: list[Point3],
    face_tris: list[tuple[int, int, int]],
) -> list[Point3] | None:
    """Compute smooth per-vertex normals from the BRep surface via UV parameters.

    If a single vertex's D1 evaluation degenerates, the triangle-averaged normal
    is used for that vertex only -- the rest of the face keeps smooth normals.

    Returns None only if UV nodes are entirely unavailable.
    """
    if not triangulation.HasUVNodes():
        return None

    surf = BRepAdaptor_Surface(face, True)
    n_nodes = triangulation.NbNodes()
    normals: list[Point3] = []
    p = gp_Pnt()
    d1u = gp_Vec()
    d1v = gp_Vec()

    fallback: list[Point3] | None = None

    for i in range(1, n_nodes + 1):
        uv = triangulation.UVNode(i)
        ok = False
        try:
            surf.D1(uv.X(), uv.Y(), p, d1u, d1v)
            n = d1u.Crossed(d1v)
            mag = n.Magnitude()
            if mag > 1e-10:
                n.Divide(mag)
                if reversed_:
                    n.Reverse()
                normals.append((n.X(), n.Y(), n.Z()))
                ok = True
        except Exception:
            pass

        if not ok:
            if fallback is None:
                fallback = _face_triangle_normals(face_verts, face_tris)
            normals.append(fallback[i - 1])

    return normals


def _face_triangle_normals(
    face_verts: list[Point3],
    face_tris: list[tuple[int, int, int]],
) -> list[Point3]:
    """Area-weighted vertex normals for a single face's triangles (local indices)."""
    if not face_tris:
        return [(0.0, 0.0, 1.0)] * len(face_verts)

    verts = np.array(face_verts, dtype=np.float64)
    tris = np.array(face_tris, dtype=np.intp)

    v0 = verts[tris[:, 0]]
    fn = np.cross(verts[tris[:, 1]] - v0, verts[tris[:, 2]] - v0)

    norms = np.zeros_like(verts)
    np.add.at(norms, tris[:, 0], fn)
    np.add.at(norms, tris[:, 1], fn)
    np.add.at(norms, tris[:, 2], fn)

    lengths = np.linalg.norm(norms, axis=1, keepdims=True)
    np.maximum(lengths, 1e-12, out=lengths)
    norms /= lengths
    return [(float(r[0]), float(r[1]), float(r[2])) for r in norms]


def tessellate(shape: TopoDS_Shape, brep_model: BRepModel) -> MeshRepresentation:
    """
    Tessellate shape in part-local coordinates; face order matches brep_model.faces.

    Shape must already be meshed (e.g. after BRepMesh_IncrementalMesh). Reads existing
    triangulation per face. Never applies instance transform; mesh stays local.

    Normals are computed from the actual BRep surface via UV parameters, giving
    smooth shading on curved surfaces regardless of tessellation density. Falls
    back to triangle-averaged normals per-face if UV data is unavailable.
    """
    vertices: list[Point3] = []
    normals: list[Point3] = []
    triangles: list[tuple[int, int, int]] = []
    face_triangle_ranges: list[tuple[int, int]] = []
    vert_count = 0
    n_smooth = 0
    n_fallback = 0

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
            n_nodes = triangulation.NbNodes()

            face_verts: list[Point3] = []
            for i in range(1, n_nodes + 1):
                p = triangulation.Node(i)
                q = p.Transformed(trsf)
                pt: Point3 = (q.X(), q.Y(), q.Z())
                vertices.append(pt)
                face_verts.append(pt)

            face_tris: list[tuple[int, int, int]] = []
            for i in range(1, triangulation.NbTriangles() + 1):
                tri = triangulation.Triangle(i)
                i1, i2, i3 = tri.Get()
                if reversed_:
                    global_tri = (vert_count + i1 - 1, vert_count + i3 - 1, vert_count + i2 - 1)
                    face_tris.append((i1 - 1, i3 - 1, i2 - 1))
                else:
                    global_tri = (vert_count + i1 - 1, vert_count + i2 - 1, vert_count + i3 - 1)
                    face_tris.append((i1 - 1, i2 - 1, i3 - 1))
                triangles.append(global_tri)

            face_norms = _surface_normals_for_face(
                face, triangulation, reversed_, face_verts, face_tris,
            )
            if face_norms is not None:
                normals.extend(face_norms)
                n_smooth += 1
            else:
                normals.extend(_face_triangle_normals(face_verts, face_tris))
                n_fallback += 1

            vert_count += n_nodes

        tri_end = len(triangles)
        face_triangle_ranges.append((tri_start, tri_end))
        face_index += 1
        exp.Next()

    if n_fallback:
        _log.debug(
            "Tessellation normals: %d smooth, %d triangle-fallback",
            n_smooth, n_fallback,
        )

    return MeshRepresentation(
        vertices=vertices,
        triangles=triangles,
        normals=normals,
        face_triangle_ranges=face_triangle_ranges,
    )
