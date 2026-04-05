"""Integration tests: load STEP files from test resources → Assembly."""

from __future__ import annotations

import pytest

from robotics_olp.app.services.model_loader import load_model
from robotics_olp.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.geometry.step import load_step_as_assembly
from robotics_olp.geometry.step_header import parse_step_header


class TestLoadStepFromResources:
    """Load STEP files in tests/resources/step_files/ and assert structure and metadata."""

    def test_load_xcelite_pliers_step_via_load_model(self, test_resources_dir):
        path = test_resources_dir / "step_files" / "Xcelite L4G Pliers.step"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        assembly = load_model(path, config=CadConfig())
        assert isinstance(assembly, Assembly)
        assert assembly.name is not None or len(assembly.nodes) >= 0
        assert assembly.file_metadata is not None
        assert assembly.file_metadata.file_name == path.name
        assert assembly.model_summary is not None
        assert assembly.model_summary.assemblies >= 1
        assert assembly.model_summary.instances >= 0
        assert assembly.model_summary.parts >= 0

    def test_load_xcelite_pliers_step_via_loader_direct(self, test_resources_dir):
        path = test_resources_dir / "step_files" / "Xcelite L4G Pliers.step"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        assembly = load_step_as_assembly(path)
        assert isinstance(assembly, Assembly)
        assert len(assembly.nodes) >= 0

    def test_step_header_parse_on_resource_file(self, test_resources_dir):
        path = test_resources_dir / "step_files" / "Xcelite L4G Pliers.step"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        header = parse_step_header(path)
        assert header is not None
        assert header.file_name or path.name

    def test_load_netzsch_stp_via_load_model(self, test_resources_dir):
        path = test_resources_dir / "step_files" / "Netzsch NM053BY 230,400V_ 1,25Kw.stp"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        assembly = load_model(path, config=CadConfig())
        assert isinstance(assembly, Assembly)
        assert assembly.file_metadata is not None
        assert assembly.file_metadata.file_name == path.name
        assert assembly.model_summary is not None

    def test_assembly_has_valid_part_definitions(self, test_resources_dir):
        path = test_resources_dir / "step_files" / "Xcelite L4G Pliers.step"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        assembly = load_model(path, config=CadConfig())

        def check_node(node):
            if isinstance(node, ComponentInstance):
                assert node.part is not None
                assert node.part.brep is not None
            elif isinstance(node, Assembly):
                for child in node.nodes:
                    check_node(child)

        for node in assembly.nodes:
            check_node(node)
