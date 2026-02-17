"""
Model loading: STEP file -> Assembly or merged mesh/edges.

Uses assembly-aware loading: shared PartDefinitions, instance transforms from OCC Location.
"""

from __future__ import annotations

from pathlib import Path

from robotics_olp.app.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.scene_model import (
    EdgeData,
    MeshData,
    merge_edges_list,
    merge_meshes,
    transform_edges,
    transform_mesh,
)
from robotics_olp.geometry import mesh_to_boundary_edges
from robotics_olp.geometry.step import load_step_as_assembly


def load_model(
    file_path: str | Path,
    config: CadConfig | None = None,
) -> Assembly:
    """
    Load a STEP file and return an Assembly (single part or compound with instances).

    One PartDefinition per unique shape; ComponentInstance per occurrence with OCC Location
    as transform. Meshes stay part-local.
    """
    return load_step_as_assembly(file_path, config=config)


def _collect_instances(assembly: Assembly) -> list[ComponentInstance]:
    """Recursively collect all ComponentInstance from the assembly tree (depth-first)."""
    out: list[ComponentInstance] = []
    for child in assembly.nodes:
        if isinstance(child, ComponentInstance):
            out.append(child)
        else:
            out.extend(_collect_instances(child))
    return out


def assembly_to_merged_mesh(assembly: Assembly) -> tuple[MeshData, EdgeData]:
    """
    Flatten assembly into a single MeshData and EdgeData by transforming each instance's
    mesh and edges into world space and merging.
    """
    instances = _collect_instances(assembly)
    mesh_list: list[MeshData] = []
    edge_list: list[EdgeData] = []
    for inst in instances:
        part = inst.part
        part_mesh = MeshData(
            vertices=list(part.mesh.vertices),
            normals=list(part.mesh.normals),
            triangles=list(part.mesh.triangles),
        )
        part_edges = mesh_to_boundary_edges(part_mesh)
        mesh_list.append(transform_mesh(part_mesh, inst.transform))
        edge_list.append(transform_edges(part_edges, inst.transform))
    return merge_meshes(mesh_list), merge_edges_list(edge_list)
