"""Compute model summary statistics from an Assembly tree."""

from __future__ import annotations

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.file_metadata import ModelSummary


def compute_model_summary(assembly: Assembly) -> ModelSummary:
    """Walk the assembly tree and compute aggregate counts."""
    assemblies = 0
    part_ids: set = set()
    instances = 0
    faces = 0
    edges = 0
    vertices = 0

    def _walk(node: Assembly | ComponentInstance) -> None:
        nonlocal assemblies, instances, faces, edges, vertices
        if isinstance(node, Assembly):
            assemblies += 1
            for child in node.nodes:
                _walk(child)
        else:
            instances += 1
            part_ids.add(node.part.id)
            brep = node.part.brep
            faces += len(brep.faces)
            edges += len(brep.edges)
            vertices += len(brep.vertices)

    _walk(assembly)

    return ModelSummary(
        assemblies=assemblies,
        parts=len(part_ids),
        instances=instances,
        faces=faces,
        edges=edges,
        vertices=vertices,
    )
