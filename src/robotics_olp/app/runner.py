"""Application runner: STEP viewer or demo (orchestrates geometry, domain, viewer)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from robotics_olp.app.config.models import AppConfig
from robotics_olp.app.services.model_loader import load_model
from robotics_olp.domain.model.assembly import Assembly
from robotics_olp.domain.scene_model import (
    merge_edges_list,
    merge_meshes,
    offset_edges,
    offset_mesh,
)
from robotics_olp.geometry import (
    create_box,
    create_pyramid,
    create_sphere,
    shape_to_edges,
    shape_to_mesh,
)
from robotics_olp.infrastructure.panda3d import PandaViewer, init_graphics


def _write_assembly_json_catalog(assembly: Assembly, out_dir: Path) -> Path:
    """Write assembly as JSON to a tmp catalog directory; returns path to written file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "assembly.json"
    json_str = assembly.model_dump_json(indent=2)
    out_file.write_text(json_str, encoding="utf-8")
    return out_file


def run(config: AppConfig) -> None:
    """Load config, init graphics, then run STEP viewer or demo."""
    init_graphics(config.viewer)

    step_path = (sys.argv[1] if len(sys.argv) >= 2 else "") or config.step_path

    if step_path:
        assembly = load_model(step_path, config=config.cad)
        tmp_catalog = Path(tempfile.gettempdir()) / "robotics-olp"
        out_path = _write_assembly_json_catalog(assembly, tmp_catalog)
        print(f"Assembly JSON catalog: {out_path}")
        print("Loaded: STEP as assembly (true instancing: one geometry per part, one node per instance).")
        app = PandaViewer(assembly=assembly, config=config.viewer)
        app.run()
    else:
        box_shape = create_box(config=config.cad)
        sphere_shape = create_sphere(config=config.cad)
        pyramid_shape = create_pyramid(config=config.cad)
        box_mesh = shape_to_mesh(box_shape)
        box_edges = shape_to_edges(box_shape, samples_per_edge=config.adapter.samples_per_edge)
        sphere_mesh = shape_to_mesh(sphere_shape)
        sphere_edges = shape_to_edges(sphere_shape, samples_per_edge=config.adapter.samples_per_edge)
        pyramid_mesh = shape_to_mesh(pyramid_shape)
        pyramid_edges = shape_to_edges(pyramid_shape, samples_per_edge=config.adapter.samples_per_edge)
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
