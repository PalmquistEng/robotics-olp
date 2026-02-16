"""Application runner: STEP viewer or demo (orchestrates geometry, domain, viewer)."""

from __future__ import annotations

import sys

from robotics_olp.app.config.models import AppConfig
from robotics_olp.domain.scene_model import (
    EdgeData,
    MeshData,
    build_grid_placement,
    merge_edges_list,
    merge_meshes,
    offset_edges,
    offset_mesh,
)
from robotics_olp.geometry import (
    create_box,
    create_pyramid,
    create_sphere,
    load_step_file,
    mesh_to_boundary_edges,
    shape_to_edges,
    shape_to_mesh,
)
from robotics_olp.infrastructure.panda3d import PandaViewer, init_graphics


def run(config: AppConfig) -> None:
    """Load config, init graphics, then run STEP viewer or demo."""
    init_graphics(config.viewer)

    step_path = (sys.argv[1] if len(sys.argv) >= 2 else None) or config.step_path

    if step_path:
        shape = load_step_file(step_path, config=config.cad)
        mesh_data = shape_to_mesh(shape)
        edge_data = mesh_to_boundary_edges(mesh_data)
        if config.use_grid:
            g = config.scene_grid
            mesh_data, edge_data = build_grid_placement(
                mesh_data, edge_data, g.rows, g.cols, g.spacing_mm
            )
        print(f"Loaded: {len(mesh_data.triangles):,} triangles, {len(edge_data.polylines):,} edges")
        app = PandaViewer(mesh_data=mesh_data, edge_data=edge_data, config=config.viewer)
        app.run()
    else:
        box_shape = create_box(config=config.cad)
        sphere_shape = create_sphere(config=config.cad)
        pyramid_shape = create_pyramid(config=config.cad)
        box_mesh = shape_to_mesh(box_shape)
        box_edges = shape_to_edges(box_shape, config=config.adapter)
        sphere_mesh = shape_to_mesh(sphere_shape)
        sphere_edges = shape_to_edges(sphere_shape, config=config.adapter)
        pyramid_mesh = shape_to_mesh(pyramid_shape)
        pyramid_edges = shape_to_edges(pyramid_shape, config=config.adapter)
        box_mesh = offset_mesh(box_mesh, -200, 0, 0)
        box_edges = offset_edges(box_edges, -200, 0, 0)
        sphere_mesh = offset_mesh(sphere_mesh, 80, 0, 60)
        sphere_edges = offset_edges(sphere_edges, 80, 0, 60)
        pyramid_mesh = offset_mesh(pyramid_mesh, 200, 0, 0)
        pyramid_edges = offset_edges(pyramid_edges, 200, 0, 0)
        mesh_data = merge_meshes([box_mesh, sphere_mesh, pyramid_mesh])
        edge_data = merge_edges_list([box_edges, sphere_edges, pyramid_edges])
        app = PandaViewer(mesh_data=mesh_data, edge_data=edge_data, config=config.viewer)
        app.run()
