"""Unit tests for model summary computation (assembly tree counts)."""

from __future__ import annotations

from uuid import uuid4

import pytest

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.brep_model import BRepModel, Edge, Face, Vertex
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.services.model_summary import compute_model_summary


def _brep(n_faces: int = 0, n_edges: int = 0, n_vertices: int = 0) -> BRepModel:
    return BRepModel(
        faces=[Face(occ_index=i) for i in range(n_faces)],
        edges=[Edge(occ_index=i) for i in range(n_edges)],
        vertices=[Vertex(occ_index=i, position=(0.0, 0.0, 0.0)) for i in range(n_vertices)],
    )


def _part(n_faces: int = 0, n_edges: int = 0, n_vertices: int = 0) -> PartDefinition:
    return PartDefinition(brep=_brep(n_faces, n_edges, n_vertices))


class TestComputeModelSummary:
    """compute_model_summary walks the tree and aggregates counts."""

    def test_empty_assembly(self):
        asm = Assembly(nodes=[])
        s = compute_model_summary(asm)
        assert s.assemblies == 1
        assert s.parts == 0
        assert s.instances == 0
        assert s.faces == 0
        assert s.edges == 0
        assert s.vertices == 0

    def test_single_instance(self):
        part = _part(n_faces=2, n_edges=3, n_vertices=4)
        inst = ComponentInstance(part=part)
        asm = Assembly(nodes=[inst])
        s = compute_model_summary(asm)
        assert s.assemblies == 1
        assert s.parts == 1
        assert s.instances == 1
        assert s.faces == 2
        assert s.edges == 3
        assert s.vertices == 4

    def test_nested_assemblies(self):
        part = _part(n_faces=1, n_edges=1, n_vertices=1)
        inner = Assembly(nodes=[ComponentInstance(part=part)])
        root = Assembly(nodes=[inner])
        s = compute_model_summary(root)
        assert s.assemblies == 2
        assert s.parts == 1
        assert s.instances == 1
        assert s.faces == 1
        assert s.edges == 1
        assert s.vertices == 1

    def test_shared_part_counts_once(self):
        """Two instances of the same part → parts == 1."""
        part = _part(n_faces=1)
        inst1 = ComponentInstance(id=uuid4(), part=part)
        inst2 = ComponentInstance(id=uuid4(), part=part)
        asm = Assembly(nodes=[inst1, inst2])
        s = compute_model_summary(asm)
        assert s.assemblies == 1
        assert s.parts == 1
        assert s.instances == 2
        assert s.faces == 2
        assert s.edges == 0
        assert s.vertices == 0

    def test_mixed_tree(self):
        part_a = _part(n_faces=2, n_edges=2, n_vertices=2)
        part_b = _part(n_faces=3, n_edges=3, n_vertices=3)
        sub = Assembly(nodes=[ComponentInstance(part=part_b)])
        root = Assembly(nodes=[ComponentInstance(part=part_a), sub])
        s = compute_model_summary(root)
        assert s.assemblies == 2
        assert s.parts == 2
        assert s.instances == 2
        assert s.faces == 2 + 3
        assert s.edges == 2 + 3
        assert s.vertices == 2 + 3
