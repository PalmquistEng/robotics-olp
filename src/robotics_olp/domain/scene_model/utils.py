"""Domain utilities: offset, merge, and grid placement for MeshData / EdgeData."""

from __future__ import annotations

from robotics_olp.domain.scene_model.mesh import EdgeData, MeshData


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
