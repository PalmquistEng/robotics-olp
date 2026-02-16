from __future__ import annotations

import sys

from brep_adapter import mesh_to_boundary_edges, shape_to_edges, shape_to_mesh
from cad import create_box, create_sphere, create_pyramid, load_step_file
from models import EdgeData, MeshData
from viewer import PandaViewer


def _offset_mesh(mesh: MeshData, dx: float, dy: float, dz: float) -> MeshData:
    """Translate all vertices by (dx, dy, dz)."""
    return MeshData(
        vertices=[(x + dx, y + dy, z + dz) for x, y, z in mesh.vertices],
        normals=mesh.normals,
        triangles=mesh.triangles,
    )


def _offset_edges(edges: EdgeData, dx: float, dy: float, dz: float) -> EdgeData:
    """Translate all edge polylines by (dx, dy, dz)."""
    return EdgeData(
        polylines=[
            [(x + dx, y + dy, z + dz) for x, y, z in poly]
            for poly in edges.polylines
        ]
    )


def _merge_mesh(a: MeshData, b: MeshData) -> MeshData:
    """Merge two MeshData into one (offset triangle indices)."""
    offset = len(a.vertices)
    return MeshData(
        vertices=a.vertices + b.vertices,
        normals=a.normals + b.normals,
        triangles=a.triangles + [(i + offset, j + offset, k + offset) for i, j, k in b.triangles],
    )


def _merge_edges(a: EdgeData, b: EdgeData) -> EdgeData:
    """Merge two EdgeData into one."""
    return EdgeData(polylines=a.polylines + b.polylines)


def _merge_meshes(mesh_list: list[MeshData]) -> MeshData:
    """Merge many MeshData in one pass (avoids O(n²) from repeated two-way merge)."""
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


def _merge_edges_list(edge_list: list[EdgeData]) -> EdgeData:
    """Merge many EdgeData into one."""
    polylines: list[list[tuple[float, float, float]]] = []
    for e in edge_list:
        polylines.extend(e.polylines)
    return EdgeData(polylines=polylines)


# Large-scene test: 100×100 grid of imported model, 200×200 mm spacing
GRID_ROWS = 1
GRID_COLS = 1
GRID_SPACING_MM = 200.0


def main() -> None:
    # If a path is given, load that STEP file and display as 100×100 grid (200 mm spacing)
    if len(sys.argv) >= 0:
        step_path = "/Users/fredrik/Downloads/JET ENGINE.STEP"
        shape = load_step_file(step_path)
        mesh_data = shape_to_mesh(shape)
        edge_data = mesh_to_boundary_edges(mesh_data)

        # Build 100×100 grid with 200 mm spacing for large-scene test
        mesh_list: list[MeshData] = []
        edge_list: list[EdgeData] = []
        for i in range(GRID_ROWS):
            for j in range(GRID_COLS):
                dx = i * GRID_SPACING_MM
                dy = j * GRID_SPACING_MM
                mesh_list.append(_offset_mesh(mesh_data, dx, dy, 0.0))
                edge_list.append(_offset_edges(edge_data, dx, dy, 0.0))

        merged_mesh = _merge_meshes(mesh_list)
        merged_edges = _merge_edges_list(edge_list)

        n_triangles = len(merged_mesh.triangles)
        n_edges = len(merged_edges.polylines)
        print(f"Loaded: {n_triangles:,} triangles, {n_edges:,} edges")

        app = PandaViewer(mesh_data=merged_mesh, edge_data=merged_edges)
        app.run()
        return

    # Default: create three shapes (box, sphere, pyramid)
    box_shape = create_box()
    sphere_shape = create_sphere(center=(0.0, 0.0, 0.0), radius=60.0)
    pyramid_shape = create_pyramid()

    # Convert to mesh/edge data
    box_mesh = shape_to_mesh(box_shape)
    box_edges = shape_to_edges(box_shape)

    sphere_mesh = shape_to_mesh(sphere_shape)
    sphere_edges = shape_to_edges(sphere_shape)

    pyramid_mesh = shape_to_mesh(pyramid_shape)
    pyramid_edges = shape_to_edges(pyramid_shape)

    # Position them side by side (offset along X)
    box_mesh = _offset_mesh(box_mesh, -200, 0, 0)
    box_edges = _offset_edges(box_edges, -200, 0, 0)

    # Sphere at center, lifted so it sits on the grid
    sphere_mesh = _offset_mesh(sphere_mesh, 80, 0, 60)
    sphere_edges = _offset_edges(sphere_edges, 80, 0, 60)

    pyramid_mesh = _offset_mesh(pyramid_mesh, 200, 0, 0)
    pyramid_edges = _offset_edges(pyramid_edges, 200, 0, 0)

    # Merge all into single mesh/edge data
    mesh_data = _merge_mesh(_merge_mesh(box_mesh, sphere_mesh), pyramid_mesh)
    edge_data = _merge_edges(_merge_edges(box_edges, sphere_edges), pyramid_edges)

    # Panda3D viewer (no OCC dependency)
    app = PandaViewer(mesh_data=mesh_data, edge_data=edge_data)
    app.run()


if __name__ == "__main__":
    main()
