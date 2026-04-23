"""Integration tests: STL loading via the geometry loader and model dispatcher."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from robotics_olp.app.services.model_loader import load_model
from robotics_olp.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.geometry.stl import load_stl_as_assembly


_ASCII_STL_QUAD = """solid square
facet normal 0 0 1
  outer loop
    vertex 0 0 0
    vertex 1 0 0
    vertex 0 1 0
  endloop
endfacet
facet normal 0 0 1
  outer loop
    vertex 1 0 0
    vertex 1 1 0
    vertex 0 1 0
  endloop
endfacet
endsolid square
"""


def _write_ascii_stl(path: Path, text: str = _ASCII_STL_QUAD) -> None:
    path.write_text(text)


def _write_binary_stl(path: Path, triangles: list[tuple]) -> None:
    """Minimal binary-STL writer for tests (header + uint32 count + tris)."""
    with path.open("wb") as f:
        f.write(b" " * 80)  # 80-byte header
        f.write(struct.pack("<I", len(triangles)))
        for normal, v1, v2, v3 in triangles:
            f.write(struct.pack("<3f", *normal))
            f.write(struct.pack("<3f", *v1))
            f.write(struct.pack("<3f", *v2))
            f.write(struct.pack("<3f", *v3))
            f.write(struct.pack("<H", 0))


class TestLoadStlAscii:
    """ASCII STL produces a single mesh-only Part wrapped in an Assembly."""

    def test_load_ascii_stl_direct(self, tmp_path):
        path = tmp_path / "quad.stl"
        _write_ascii_stl(path)
        asm = load_stl_as_assembly(path)
        assert isinstance(asm, Assembly)
        assert asm.name == "quad"
        assert len(asm.nodes) == 1
        node = asm.nodes[0]
        assert isinstance(node, ComponentInstance)
        assert node.name == "quad"

    def test_ascii_stl_mesh_has_expected_triangle_count(self, tmp_path):
        path = tmp_path / "quad.stl"
        _write_ascii_stl(path)
        asm = load_stl_as_assembly(path)
        part = asm.nodes[0].part
        assert part.mesh is not None
        assert len(part.mesh.triangles) == 2

    def test_ascii_stl_has_no_brep_topology(self, tmp_path):
        """STL has no parametric surfaces / edges → one mesh-only face, no edges."""
        path = tmp_path / "quad.stl"
        _write_ascii_stl(path)
        asm = load_stl_as_assembly(path)
        part = asm.nodes[0].part
        assert len(part.brep.faces) == 1
        assert len(part.brep.edges) == 0
        assert len(part.brep.vertices) == 0


class TestLoadStlBinary:
    """Binary STL auto-detected by the reader."""

    def test_load_binary_stl_direct(self, tmp_path):
        path = tmp_path / "quad_binary.stl"
        tris = [
            ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
        ]
        _write_binary_stl(path, tris)
        asm = load_stl_as_assembly(path)
        assert len(asm.nodes) == 1
        assert len(asm.nodes[0].part.mesh.triangles) == 2


class TestLoadModelStlDispatch:
    """``load_model`` routes ``.stl`` files to the STL loader + attaches metadata."""

    def test_dispatch_via_load_model(self, tmp_path):
        path = tmp_path / "quad.stl"
        _write_ascii_stl(path)
        asm = load_model(path, config=CadConfig())
        assert asm.file_metadata is not None
        assert asm.file_metadata.file_name == "quad.stl"
        assert asm.file_metadata.step_schema == "STL"
        assert asm.model_summary is not None

    def test_progress_callbacks_emitted(self, tmp_path):
        path = tmp_path / "quad.stl"
        _write_ascii_stl(path)
        messages: list[str] = []
        load_model(path, config=CadConfig(), progress=messages.append)
        assert any("STL" in m for m in messages)
        assert any("Finalizing" in m for m in messages)


class TestLoadStlErrors:
    """Empty files and bad paths surface actionable errors."""

    def test_missing_file_raises_filenotfound(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_stl_as_assembly(tmp_path / "does_not_exist.stl")

    def test_empty_stl_raises_valueerror(self, tmp_path):
        path = tmp_path / "empty.stl"
        path.write_text("solid empty\nendsolid empty\n")
        with pytest.raises(ValueError):
            load_stl_as_assembly(path)
