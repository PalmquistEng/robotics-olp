"""Integration tests: load IGES files from test resources -> Assembly."""

from __future__ import annotations

import pytest

from robotics_olp.app.services.model_loader import load_model
from robotics_olp.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.geometry.iges import load_iges_healed_bodies


class TestLoadIgesFromResources:
    """Load IGES files in tests/resources/iges_files/ and assert structure and metadata."""

    def test_load_xcelite_pliers_iges_via_load_model(self, test_resources_dir):
        path = test_resources_dir / "iges_files" / "Xcelite L4G Pliers.iges"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        assembly = load_model(path, config=CadConfig())
        assert isinstance(assembly, Assembly)
        assert assembly.file_metadata is not None
        assert assembly.file_metadata.file_name == path.name
        assert assembly.model_summary is not None
        assert assembly.model_summary.assemblies >= 1
        assert assembly.model_summary.instances >= 1
        assert assembly.model_summary.parts >= 1

    def test_load_iges_healed_bodies_returns_bodies_and_stats(self, test_resources_dir):
        path = test_resources_dir / "iges_files" / "Xcelite L4G Pliers.iges"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        bodies, body_face_colors, body_topologies, stats = load_iges_healed_bodies(path)
        assert len(bodies) >= 1
        assert len(body_face_colors) == len(bodies)
        assert len(body_topologies) == len(bodies)
        assert stats is not None
        assert hasattr(stats, "n_solids")
        assert hasattr(stats, "is_watertight")
        assert hasattr(stats, "topology_label")

    def test_assembly_instances_have_parts_with_brep(self, test_resources_dir):
        path = test_resources_dir / "iges_files" / "Xcelite L4G Pliers.iges"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        assembly = load_model(path, config=CadConfig())
        for node in assembly.nodes:
            assert isinstance(node, ComponentInstance)
            assert node.part is not None
            assert node.part.brep is not None
            assert node.part.mesh is not None
