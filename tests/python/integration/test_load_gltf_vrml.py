"""Integration tests: glTF / GLB / VRML loading via OCC's XCAF mesh readers."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from robotics_olp.app.services.model_loader import load_model
from robotics_olp.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.geometry.gltf import load_gltf_as_assembly
from robotics_olp.geometry.vrml import load_vrml_as_assembly


# ---------------------------------------------------------------------------
# Minimal file generators: keep tests hermetic, no external fixtures needed.
# ---------------------------------------------------------------------------


def _pad4(data: bytes) -> bytes:
    """Pad *data* with zeros to the next 4-byte boundary (GLB requirement)."""
    return data + b"\x00" * ((4 - len(data) % 4) % 4)


def _write_glb_triangle(path: Path, *, node_name: str = "Tri") -> None:
    """Author a minimal valid GLB 2.0 with one unit-sized triangle."""
    positions = b"".join(
        struct.pack("<3f", *v) for v in [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    )
    indices = struct.pack("<3H", 0, 1, 2) + b"\x00\x00"  # pad to 4 bytes
    bin_chunk = indices + positions

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": node_name}],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 1},
                "indices": 0,
                "mode": 4,
            }]
        }],
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0,
             "byteLength": len(indices), "target": 34963},
            {"buffer": 0, "byteOffset": len(indices),
             "byteLength": len(positions), "target": 34962},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5123,
             "count": 3, "type": "SCALAR"},
            {"bufferView": 1, "componentType": 5126,
             "count": 3, "type": "VEC3",
             "max": [1.0, 1.0, 0.0], "min": [0.0, 0.0, 0.0]},
        ],
    }

    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"))
    bin_bytes = _pad4(bin_chunk)
    header = struct.pack(
        "<III",
        0x46546C67,                                       # magic "glTF"
        2,                                                # version
        12 + 8 + len(json_bytes) + 8 + len(bin_bytes),    # total length
    )
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk2 = struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes
    path.write_bytes(header + json_chunk + bin_chunk2)


_VRML_CUBE = """#VRML V2.0 utf8
Shape {
  appearance Appearance {
    material Material { diffuseColor 0.8 0.2 0.2 }
  }
  geometry IndexedFaceSet {
    coord Coordinate { point [
      0 0 0, 10 0 0, 10 10 0, 0 10 0,
      0 0 10, 10 0 10, 10 10 10, 0 10 10 ] }
    coordIndex [
      0 3 2 1 -1,  4 5 6 7 -1,
      0 1 5 4 -1,  1 2 6 5 -1,
      2 3 7 6 -1,  3 0 4 7 -1 ]
    solid TRUE
  }
}
"""


def _write_vrml_cube(path: Path) -> None:
    path.write_text(_VRML_CUBE)


# ---------------------------------------------------------------------------
# glTF
# ---------------------------------------------------------------------------


class TestLoadGltfBinary:
    """GLB files produce Assemblies with the node hierarchy preserved."""

    def test_load_glb_direct(self, tmp_path):
        path = tmp_path / "tri.glb"
        _write_glb_triangle(path, node_name="HelloTriangle")
        asm = load_gltf_as_assembly(path)
        assert isinstance(asm, Assembly)
        # Single free shape → it becomes the top-level Assembly itself
        assert asm.name == "HelloTriangle"
        assert len(asm.nodes) == 1
        leaf = asm.nodes[0]
        assert isinstance(leaf, ComponentInstance)
        assert leaf.part.mesh is not None
        assert len(leaf.part.mesh.triangles) == 1

    def test_glb_triangulation_has_smoothed_normals(self, tmp_path):
        """Smoothing runs → per-vertex normals present on every vertex."""
        path = tmp_path / "tri.glb"
        _write_glb_triangle(path)
        asm = load_gltf_as_assembly(path)
        mesh = asm.nodes[0].part.mesh
        assert mesh.normals is not None
        assert len(mesh.normals) == len(mesh.vertices)
        # Each normal should be unit-length (allowing for float32 noise)
        for nx, ny, nz in mesh.normals:
            assert abs(nx * nx + ny * ny + nz * nz - 1.0) < 1e-4

    def test_glb_axis_swap_to_zup(self, tmp_path):
        """Triangle authored in glTF's XY-plane must lie in our XZ-plane
        after the Y-up → Z-up conversion the reader performs."""
        path = tmp_path / "tri.glb"
        _write_glb_triangle(path)
        asm = load_gltf_as_assembly(path)
        verts = asm.nodes[0].part.mesh.vertices
        # Vertex (0, 1, 0) in the file should land at (0, 0, 1) in Z-up world.
        ys = {round(v[1], 3) for v in verts}
        zs = {round(v[2], 3) for v in verts}
        assert zs == {0.0, 1.0}
        assert ys == {0.0}


# ---------------------------------------------------------------------------
# VRML
# ---------------------------------------------------------------------------


class TestLoadVrml:
    """VRML97 files flow through XCAF with material colors preserved."""

    def test_load_vrml_direct(self, tmp_path):
        path = tmp_path / "cube.wrl"
        _write_vrml_cube(path)
        asm = load_vrml_as_assembly(path)
        assert isinstance(asm, Assembly)
        # Flatten: find the single leaf part
        leaves = list(_iter_parts(asm))
        assert len(leaves) == 1
        part = leaves[0]
        assert len(part.mesh.triangles) == 12

    def test_vrml_cube_has_crease_split_normals(self, tmp_path):
        """A welded cube must shade crisply — every triangle-corner's
        normal points along the face's own cardinal axis rather than the
        averaged-across-faces rounded-cube soap bar we'd see without
        crease splitting. The total node count is an implementation
        detail (the new vectorised smoother emits one split-node per
        crease corner rather than one per face-cluster, so a cube lands
        somewhere between 24 and 36 nodes); what matters for shading
        quality is that the *normals* are pure ±X/±Y/±Z.
        """
        path = tmp_path / "cube.wrl"
        _write_vrml_cube(path)
        asm = load_vrml_as_assembly(path)
        part = next(_iter_parts(asm))
        mesh = part.mesh
        # Every cube corner splits → strictly more nodes than the 8 welded
        # vertices; rounded-cube smoothing would leave exactly 8.
        assert len(mesh.vertices) >= 24
        unique_dirs = {
            tuple(round(c, 2) for c in n) for n in mesh.normals
        }
        # ±X / ±Y / ±Z — six distinct axis-aligned directions
        assert unique_dirs == {
            (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
        }

    def test_vrml_material_color_preserved(self, tmp_path):
        path = tmp_path / "cube.wrl"
        _write_vrml_cube(path)
        asm = load_vrml_as_assembly(path)
        part = next(_iter_parts(asm))
        color = part.visual.color
        # diffuseColor 0.8 0.2 0.2 in the file → expect reddish RGBA
        assert color is not None
        r, g, b, _a = color
        assert r > 0.7 and g < 0.3 and b < 0.3


# ---------------------------------------------------------------------------
# Dispatcher + error paths
# ---------------------------------------------------------------------------


class TestLoadModelMeshDispatch:
    """``load_model`` routes the new extensions to the right loader and tags
    the metadata schema so downstream code knows it's mesh-only."""

    def test_dispatch_glb(self, tmp_path):
        path = tmp_path / "tri.glb"
        _write_glb_triangle(path)
        asm = load_model(path, config=CadConfig())
        assert asm.file_metadata is not None
        assert asm.file_metadata.step_schema == "glTF"
        assert asm.model_summary is not None

    def test_dispatch_vrml(self, tmp_path):
        path = tmp_path / "cube.wrl"
        _write_vrml_cube(path)
        asm = load_model(path, config=CadConfig())
        assert asm.file_metadata is not None
        assert asm.file_metadata.step_schema == "VRML"
        assert asm.model_summary is not None

    def test_progress_messages_emitted_for_glb(self, tmp_path):
        path = tmp_path / "tri.glb"
        _write_glb_triangle(path)
        messages: list[str] = []
        load_model(path, config=CadConfig(), progress=messages.append)
        assert any("glTF" in m for m in messages)
        assert any("Finalizing" in m for m in messages)


class TestLoadMeshErrors:
    """Bad paths and truncated files surface actionable errors."""

    def test_missing_gltf_raises_filenotfound(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_gltf_as_assembly(tmp_path / "missing.glb")

    def test_missing_vrml_raises_filenotfound(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_vrml_as_assembly(tmp_path / "missing.wrl")

    def test_broken_gltf_raises_valueerror(self, tmp_path):
        path = tmp_path / "bad.glb"
        path.write_bytes(b"not a glb at all")
        with pytest.raises(ValueError):
            load_gltf_as_assembly(path)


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
