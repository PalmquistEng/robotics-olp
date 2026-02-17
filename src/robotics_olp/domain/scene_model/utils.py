"""Domain utilities: offset, merge, transform, and grid placement for MeshData / EdgeData."""

from __future__ import annotations

from typing import Any

from robotics_olp.domain.scene_model.mesh import EdgeData, MeshData


def _as_4x4(tr: Any) -> list[list[float]]:
    """Normalize to 4x4 list of lists for indexing [i][j] (row i, col j)."""
    try:
        import numpy as np
        a = np.asarray(tr, dtype=float).reshape(4, 4)
        return a.tolist()
    except Exception:
        return [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]


def transform_mesh(mesh: MeshData, tr: Any) -> MeshData:
    """Apply 4x4 transform to mesh: vertices by full matrix, normals by 3x3 rotation only."""
    m = _as_4x4(tr)
    vertices = []
    for x, y, z in mesh.vertices:
        w = 1.0
        x2 = m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3] * w
        y2 = m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3] * w
        z2 = m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3] * w
        vertices.append((x2, y2, z2))
    normals = []
    for nx, ny, nz in mesh.normals:
        n2x = m[0][0] * nx + m[0][1] * ny + m[0][2] * nz
        n2y = m[1][0] * nx + m[1][1] * ny + m[1][2] * nz
        n2z = m[2][0] * nx + m[2][1] * ny + m[2][2] * nz
        length = (n2x * n2x + n2y * n2y + n2z * n2z) ** 0.5
        if length > 1e-9:
            normals.append((n2x / length, n2y / length, n2z / length))
        else:
            normals.append((0.0, 0.0, 1.0))
    return MeshData(vertices=vertices, normals=normals, triangles=mesh.triangles)


def transform_edges(edges: EdgeData, tr: Any) -> EdgeData:
    """Apply 4x4 transform to each point in edge polylines."""
    m = _as_4x4(tr)
    polylines = []
    for poly in edges.polylines:
        pts = []
        for x, y, z in poly:
            w = 1.0
            x2 = m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3] * w
            y2 = m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3] * w
            z2 = m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3] * w
            pts.append((x2, y2, z2))
        polylines.append(pts)
    return EdgeData(polylines=polylines)


def offset_mesh(mesh: MeshData, dx: float, dy: float, dz: float) -> MeshData:
    """Translate all vertices by (dx, dy, dz)."""
    return MeshData(
        vertices=[(x + dx, y + dy, z + dz) for x, y, z in mesh.vertices],
        normals=mesh.normals,
        triangles=mesh.triangles,
    )


def offset_edges(edges: EdgeData, dx: float, dy: float, dz: float) -> EdgeData:
    """Translate all edge polylines by (dx, dy, dz)."""
    return EdgeData(
        polylines=[[(x + dx, y + dy, z + dz) for x, y, z in poly] for poly in edges.polylines]
    )


def merge_meshes(mesh_list: list[MeshData]) -> MeshData:
    """Merge many MeshData in one pass."""
    if not mesh_list:
        return MeshData(vertices=[], normals=[], triangles=[])
    vertices: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    offset = 0
    for m in mesh_list:
        vertices.extend(m.vertices)
        normals.extend(m.normals)
        for i, j, k in m.triangles:
            triangles.append((i + offset, j + offset, k + offset))
        offset += len(m.vertices)
    return MeshData(vertices=vertices, normals=normals, triangles=triangles)


def merge_edges_list(edge_list: list[EdgeData]) -> EdgeData:
    """Merge many EdgeData into one."""
    polylines: list[list[tuple[float, float, float]]] = []
    for e in edge_list:
        polylines.extend(e.polylines)
    return EdgeData(polylines=polylines)


def build_grid_placement(
    mesh_data: MeshData,
    edge_data: EdgeData,
    rows: int,
    cols: int,
    spacing_mm: float,
) -> tuple[MeshData, EdgeData]:
    """Place copies in a grid; returns merged mesh and edges."""
    mesh_list: list[MeshData] = []
    edge_list: list[EdgeData] = []
    for i in range(rows):
        for j in range(cols):
            dx, dy = i * spacing_mm, j * spacing_mm
            mesh_list.append(offset_mesh(mesh_data, dx, dy, 0.0))
            edge_list.append(offset_edges(edge_data, dx, dy, 0.0))
    return merge_meshes(mesh_list), merge_edges_list(edge_list)
