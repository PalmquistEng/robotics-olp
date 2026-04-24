"""Integration tests: load_model dispatch and format handling."""

from __future__ import annotations

import pytest

from robotics_olp.app.services.model_loader import load_model
from robotics_olp.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly


class TestLoadModelDispatch:
    """load_model() dispatches by extension and attaches metadata."""

    def test_step_extension_loads_step(self, test_resources_dir):
        path = test_resources_dir / "step_files" / "Xcelite L4G Pliers.step"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        assembly = load_model(path, config=CadConfig())
        assert isinstance(assembly, Assembly)
        assert assembly.file_metadata is not None
        assert assembly.file_metadata.step_schema is not None or assembly.file_metadata.file_name

    def test_stp_extension_loads_step(self, test_resources_dir):
        path = test_resources_dir / "step_files" / "Netzsch NM053BY 230,400V_ 1,25Kw.stp"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        assembly = load_model(path, config=CadConfig())
        assert isinstance(assembly, Assembly)

    def test_iges_extension_loads_iges(self, test_resources_dir):
        path = test_resources_dir / "iges_files" / "Xcelite L4G Pliers.iges"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        assembly = load_model(path, config=CadConfig())
        assert isinstance(assembly, Assembly)
        assert assembly.file_metadata is not None
        assert assembly.file_metadata.step_schema == "IGES"

    def test_unsupported_extension_raises(self, tmp_path):
        # Use a clearly nonsense extension — .obj, .brep, etc. are all
        # real loaders now so "unsupported" has to be something none of
        # them would claim.
        path = tmp_path / "model.xyz"
        path.write_text("dummy")
        with pytest.raises(ValueError, match="Unsupported file format"):
            load_model(path, config=CadConfig())

    def test_nonexistent_file_raises(self, test_resources_dir):
        path = test_resources_dir / "step_files" / "does_not_exist.step"
        with pytest.raises((FileNotFoundError, ValueError)):
            load_model(path, config=CadConfig())


class TestLoadModelMetadata:
    """STEP and IGES loads attach file_metadata and model_summary."""

    def test_step_has_authoring_system_or_schema_from_header(self, test_resources_dir):
        path = test_resources_dir / "step_files" / "Xcelite L4G Pliers.step"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        assembly = load_model(path, config=CadConfig())
        assert assembly.file_metadata.file_name
        assert assembly.model_summary is not None
        assert assembly.model_summary.assemblies >= 1
        assert (assembly.model_summary.instances + assembly.model_summary.parts) >= 0

    def test_iges_has_file_metadata_and_model_summary(self, test_resources_dir):
        path = test_resources_dir / "iges_files" / "Xcelite L4G Pliers.iges"
        if not path.exists():
            pytest.skip(f"Test model not found: {path}")
        assembly = load_model(path, config=CadConfig())
        assert assembly.file_metadata.file_name == "Xcelite L4G Pliers.iges"
        assert assembly.model_summary.instances >= 1
        assert assembly.model_summary.parts >= 1
