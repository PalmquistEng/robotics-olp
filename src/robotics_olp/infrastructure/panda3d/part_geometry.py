"""Build Panda3D mesh geometry from MeshRepresentation (vertex format, colors, face_id)."""

from __future__ import annotations

import numpy as np
from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexArrayFormat,
    GeomVertexData,
    GeomVertexFormat,
    InternalName,
    LMatrix3f,
    NodePath,
    Quat,
)

from robotics_olp.core_types import ColorRGBA
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.geometry.transform import rigid_safe_4x4


def apply_instance_transform(instance_np: NodePath, tr: np.ndarray) -> None:
    """Set instance node transform from 4x4. Uses setPos+setQuat to avoid singular invert.
    OCC rotation layout differs from Panda3D setFromMatrix: pass R.T for correct orientation."""
    tr = rigid_safe_4x4(tr)
    tx, ty, tz = float(tr[0, 3]), float(tr[1, 3]), float(tr[2, 3])
    instance_np.setPos(tx, ty, tz)
    r = tr[0:3, 0:3].T
    if np.allclose(r, np.eye(3)):
        instance_np.setQuat(Quat.identQuat())
    else:
        rot = LMatrix3f()
        for i in range(3):
            for j in range(3):
                rot.setCell(i, j, float(r[i, j]))
        quat = Quat()
        quat.setFromMatrix(rot)
        instance_np.setQuat(quat)


def _build_vertex_color_array(
    mesh: MeshRepresentation,
    face_colors: list[ColorRGBA | None],
    fallback_color: ColorRGBA,
) -> np.ndarray:
    """Build (n_verts, 4) float32 RGBA array from per-face colors using numpy fancy indexing."""
    n_verts = len(mesh.vertices)
    colors = np.empty((n_verts, 4), dtype=np.float32)
    colors[:] = fallback_color

    tris = np.array(mesh.triangles, dtype=np.intp)

    for face_idx, (tri_start, tri_end) in enumerate(mesh.face_triangle_ranges):
        fc = face_colors[face_idx] if face_idx < len(face_colors) else None
        if fc is None:
            continue
        vert_indices = tris[tri_start:tri_end].ravel()
        colors[vert_indices] = np.array(fc, dtype=np.float32)

    return colors


def has_transparency(
    face_colors: list[ColorRGBA | None] | None, default_color: ColorRGBA
) -> bool:
    """Check if any color in the part has alpha < 1."""
    if default_color[3] < 1.0:
        return True
    if face_colors is not None:
        for fc in face_colors:
            if fc is not None and fc[3] < 1.0:
                return True
    return False


_GEOM_VERTEX_FORMAT: GeomVertexFormat | None = None


def _get_vertex_format() -> GeomVertexFormat:
    """Cached interleaved vertex format: position(3f) + normal(3f) + color(4f) + face_id(1f)."""
    global _GEOM_VERTEX_FORMAT  # noqa: PLW0603
    if _GEOM_VERTEX_FORMAT is None:
        arr_fmt = GeomVertexArrayFormat()
        arr_fmt.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
        arr_fmt.addColumn(InternalName.getNormal(), 3, Geom.NTFloat32, Geom.CVector)
        arr_fmt.addColumn(InternalName.getColor(), 4, Geom.NTFloat32, Geom.CColor)
        arr_fmt.addColumn(InternalName.make("face_id"), 1, Geom.NTFloat32, Geom.COther)
        fmt = GeomVertexFormat()
        fmt.addArray(arr_fmt)
        _GEOM_VERTEX_FORMAT = GeomVertexFormat.registerFormat(fmt)
    return _GEOM_VERTEX_FORMAT


def _build_face_id_array(mesh: MeshRepresentation) -> np.ndarray:
    """Build (n_verts,) float32 array mapping each vertex to its face index.

    Uses ``face_triangle_ranges`` + triangle indices to assign face IDs.
    """
    n_verts = len(mesh.vertices)
    face_ids = np.full(n_verts, -1.0, dtype=np.float32)

    tris = np.array(mesh.triangles, dtype=np.intp)
    for face_idx, (tri_start, tri_end) in enumerate(mesh.face_triangle_ranges):
        vert_indices = tris[tri_start:tri_end].ravel()
        face_ids[vert_indices] = float(face_idx)

    return face_ids


def build_geom_node_from_mesh(
    mesh: MeshRepresentation,
    name: str = "part_geom",
    face_colors: list[ColorRGBA | None] | None = None,
    default_color: ColorRGBA = (1.0, 1.0, 1.0, 1.0),
) -> GeomNode:
    """
    Build a Panda3D GeomNode from MeshRepresentation.

    Uses numpy bulk writes to GeomVertexData for speed:
    all vertex positions, normals, colors, and face_id are packed into a
    single interleaved float32 array and written via memoryview.
    """
    vertices = mesh.vertices
    normals = mesh.normals
    triangles = mesh.triangles
    if not vertices or not triangles:
        return GeomNode(name)

    n_verts = len(vertices)

    verts_np = np.array(vertices, dtype=np.float32)

    if len(normals) == n_verts:
        norms_np = np.array(normals, dtype=np.float32)
    else:
        norms_np = np.zeros((n_verts, 3), dtype=np.float32)
        norms_np[:, 2] = 1.0
    lengths = np.linalg.norm(norms_np, axis=1, keepdims=True)
    np.maximum(lengths, 1e-9, out=lengths)
    norms_np /= lengths

    if face_colors is not None:
        colors_np = _build_vertex_color_array(mesh, face_colors, default_color)
    else:
        colors_np = np.empty((n_verts, 4), dtype=np.float32)
        colors_np[:] = default_color

    face_ids = _build_face_id_array(mesh)

    # 11 floats per vertex: pos(3) + normal(3) + color(4) + face_id(1)
    packed = np.empty((n_verts, 11), dtype=np.float32)
    packed[:, 0:3] = verts_np
    packed[:, 3:6] = norms_np
    packed[:, 6:10] = colors_np
    packed[:, 10] = face_ids

    fmt = _get_vertex_format()
    vdata = GeomVertexData("mesh", fmt, Geom.UHStatic)
    vdata.uncleanSetNumRows(n_verts)
    memoryview(vdata.modifyArray(0)).cast("B")[:] = packed.tobytes()

    prim = GeomTriangles(Geom.UHStatic)
    for a, b, c in triangles:
        prim.addVertices(a, b, c)

    geom = Geom(vdata)
    geom.addPrimitive(prim)
    node = GeomNode(name)
    node.addGeom(geom)
    return node
