"""Integration tests: OBJ and BREP loading via OCC readers + the dispatcher."""

from __future__ import annotations

from pathlib import Path

import pytest

from robotics_olp.app.services.model_loader import load_model
from robotics_olp.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.geometry.native_brep import load_brep_as_assembly
from robotics_olp.geometry.obj import load_obj_as_assembly


# ---------------------------------------------------------------------------
# Minimal file generators — kept inline so the tests stay hermetic.
# ---------------------------------------------------------------------------


_OBJ_PYRAMID = """# Minimal OBJ: a tetrahedron with per-face grouping
v 0 0 0
v 1 0 0
v 0 1 0
v 0 0 1
g bottom
f 1 3 2
g side_a
f 1 2 4
g side_b
f 2 3 4
g side_c
f 3 1 4
"""


def _write_obj(path: Path, text: str = _OBJ_PYRAMID) -> None:
    path.write_text(text)


def _write_brep_box(path: Path) -> None:
    """Write a simple 10×20×5 box to a .brep file using OCC's native writer."""
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.BRepTools import breptools

    box = BRepPrimAPI_MakeBox(10.0, 20.0, 5.0).Shape()
    breptools.Write(box, str(path))


# ---------------------------------------------------------------------------
# OBJ
# ---------------------------------------------------------------------------


class TestLoadObj:
    """Wavefront OBJ → mesh-only Assembly via OCC's XCAF reader."""

    def test_load_obj_direct(self, tmp_path):
        path = tmp_path / "pyramid.obj"
        _write_obj(path)
        asm = load_obj_as_assembly(path)
        assert isinstance(asm, Assembly)
        leaves = list(_iter_parts(asm))
        assert leaves, "pyramid.obj should produce at least one part"
        # 4 triangles total across all groups (1 per face)
        total_tris = sum(len(p.mesh.triangles) for p in leaves if p.mesh is not None)
        assert total_tris == 4

    def test_obj_mesh_has_smoothed_normals(self, tmp_path):
        path = tmp_path / "pyramid.obj"
        _write_obj(path)
        asm = load_obj_as_assembly(path)
        for part in _iter_parts(asm):
            mesh = part.mesh
            assert mesh.normals is not None
            assert len(mesh.normals) == len(mesh.vertices)
            for nx, ny, nz in mesh.normals:
                assert abs(nx * nx + ny * ny + nz * nz - 1.0) < 1e-4


class TestLoadObjDispatch:
    def test_dispatch_via_load_model(self, tmp_path):
        path = tmp_path / "pyramid.obj"
        _write_obj(path)
        asm = load_model(path, config=CadConfig())
        assert asm.file_metadata is not None
        assert asm.file_metadata.step_schema == "OBJ"
        assert asm.model_summary is not None

    def test_progress_callbacks_emitted(self, tmp_path):
        path = tmp_path / "pyramid.obj"
        _write_obj(path)
        messages: list[str] = []
        load_model(path, config=CadConfig(), progress=messages.append)
        assert any("OBJ" in m for m in messages)
        assert any("Finalizing" in m for m in messages)


class TestLoadObjErrors:
    def test_missing_file_raises_filenotfound(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_obj_as_assembly(tmp_path / "missing.obj")


# ---------------------------------------------------------------------------
# BREP
# ---------------------------------------------------------------------------


class TestLoadBrep:
    """Native OCC .brep round-trips through our loader into a single-part Assembly."""

    def test_load_brep_box_direct(self, tmp_path):
        path = tmp_path / "box.brep"
        _write_brep_box(path)
        asm = load_brep_as_assembly(path)
        assert isinstance(asm, Assembly)
        assert asm.name == "box"
        assert len(asm.nodes) == 1
        node = asm.nodes[0]
        assert isinstance(node, ComponentInstance)
        # A box has 6 B-rep faces (full topology preserved, unlike STL).
        assert len(node.part.brep.faces) == 6
        # A box has 12 edges.
        assert len(node.part.brep.edges) == 12

    def test_brep_preserves_surface_geometry(self, tmp_path):
        """Unlike STL, a .brep file carries the underlying parametric
        surfaces for each face — that's the whole point of the format.

        The loader also runs ``mesh_shape`` because ``BRepTools.Write``
        does not persist triangulation, so without it the viewer would
        get an empty mesh. We check here that (a) all 6 B-rep faces
        survive and (b) the loader actually tessellated them — a 6-face
        box should produce at least two triangles per face once meshed.
        """
        path = tmp_path / "box.brep"
        _write_brep_box(path)
        asm = load_brep_as_assembly(path)
        part = asm.nodes[0].part
        assert len(part.brep.faces) == 6
        assert len(part.mesh.face_triangle_ranges) == 6
        # Each planar face is at least 2 triangles after meshing;
        # checking strict positivity keeps the assertion robust against
        # future tessellation-quality tweaks.
        assert len(part.mesh.triangles) >= 12
        assert len(part.mesh.vertices) >= 8


class TestLoadBrepDispatch:
    def test_dispatch_via_load_model(self, tmp_path):
        path = tmp_path / "box.brep"
        _write_brep_box(path)
        asm = load_model(path, config=CadConfig())
        assert asm.file_metadata is not None
        assert asm.file_metadata.step_schema == "BREP"
        assert asm.file_metadata.file_name == "box.brep"
        assert asm.model_summary is not None

    def test_dispatch_brp_extension_also_works(self, tmp_path):
        """Accept both .brep and the shorter .brp variant some tools emit."""
        path = tmp_path / "box.brp"
        _write_brep_box(path)
        asm = load_model(path, config=CadConfig())
        assert asm.file_metadata.step_schema == "BREP"

    def test_progress_callbacks_emitted(self, tmp_path):
        path = tmp_path / "box.brep"
        _write_brep_box(path)
        messages: list[str] = []
        load_model(path, config=CadConfig(), progress=messages.append)
        assert any("BREP" in m for m in messages)
        assert any("Finalizing" in m for m in messages)


class TestLoadBrepErrors:
    def test_missing_file_raises_filenotfound(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_brep_as_assembly(tmp_path / "missing.brep")

    def test_garbage_file_raises_valueerror(self, tmp_path):
        path = tmp_path / "garbage.brep"
        path.write_text("this is definitely not a brep file\n")
        with pytest.raises(ValueError):
            load_brep_as_assembly(path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _iter_parts(node):
    """Yield every PartDefinition inside an Assembly / ComponentInstance tree."""
    if isinstance(node, ComponentInstance):
        if node.part is not None:
            yield node.part
        return
    for child in getattr(node, "nodes", ()):
        yield from _iter_parts(child)
