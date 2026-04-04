"""Binary export format for Unity CAD viewer.

Format: .cadmesh v1
  - Part definitions (geometry shared across instances)
  - Instance list (transform + overrides per occurrence)

All multi-byte values are little-endian.  Floats are IEEE 754 float32.
Matrices are row-major 4x4 (matching numpy layout).
"""

from __future__ import annotations

import struct
from pathlib import Path
from uuid import UUID

import numpy as np

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.infrastructure.panda3d.boundary_edges import (
    boundary_polylines,
    build_boundary_to_brep_map,
    filter_parametric_seam_polylines,
)

MAGIC = b"CADM"
VERSION = 1
VERSION_2 = 2


class _Writer:
    """Low-level binary writer with convenience helpers."""

    def __init__(self) -> None:
        self._chunks: list[bytes] = []

    def u32(self, val: int) -> None:
        self._chunks.append(struct.pack("<I", val))

    def f32(self, val: float) -> None:
        self._chunks.append(struct.pack("<f", val))

    def f32_array(self, arr: np.ndarray) -> None:
        self._chunks.append(arr.astype(np.float32).tobytes())

    def u32_array(self, arr: np.ndarray) -> None:
        self._chunks.append(arr.astype(np.uint32).tobytes())

    def string(self, s: str) -> None:
        encoded = s.encode("utf-8")
        self.u32(len(encoded))
        self._chunks.append(encoded)

    def raw(self, data: bytes) -> None:
        self._chunks.append(data)

    def to_bytes(self) -> bytes:
        return b"".join(self._chunks)


def _collect_parts_and_instances(
    assembly: Assembly,
) -> tuple[list[PartDefinition], list[tuple[int, ComponentInstance]]]:
    """Walk the assembly tree, deduplicate parts, collect instances with part index."""
    part_index: dict[UUID, int] = {}
    parts: list[PartDefinition] = []
    instances: list[tuple[int, ComponentInstance]] = []

    def _walk(node: Assembly | ComponentInstance) -> None:
        if isinstance(node, ComponentInstance):
            pid = node.part.id
            if pid not in part_index:
                part_index[pid] = len(parts)
                parts.append(node.part)
            instances.append((part_index[pid], node))
        elif isinstance(node, Assembly):
            for child in node.nodes:
                _walk(child)

    _walk(assembly)
    return parts, instances


def _write_part(w: _Writer, part: PartDefinition, polylines: list[list]) -> None:
    """Write a single part definition to the binary stream."""
    mesh = part.mesh
    w.string(str(part.id))

    color = part.visual.color
    for c in color:
        w.f32(c)

    mat = part.material
    w.f32(float(mat.metallic) if mat else 0.0)
    w.f32(float(mat.roughness) if mat else 0.5)

    verts = np.array(mesh.vertices, dtype=np.float32)
    norms = np.array(mesh.normals, dtype=np.float32) if mesh.normals else np.zeros_like(verts)
    tris = np.array(mesh.triangles, dtype=np.uint32)

    w.u32(len(verts))
    w.f32_array(verts.ravel())
    w.f32_array(norms.ravel())

    w.u32(len(tris))
    w.u32_array(tris.ravel())

    ranges = mesh.face_triangle_ranges
    w.u32(len(ranges))
    for start, end in ranges:
        w.u32(start)
        w.u32(end)

    fc = part.face_colors
    if fc is not None:
        w.u32(len(fc))
        for c in fc:
            if c is not None:
                for v in c:
                    w.f32(v)
            else:
                w.f32(-1.0)
                w.f32(-1.0)
                w.f32(-1.0)
                w.f32(-1.0)
    else:
        w.u32(0)

    w.u32(len(polylines))
    for poly in polylines:
        w.u32(len(poly))
        for pt in poly:
            w.f32(pt[0])
            w.f32(pt[1])
            w.f32(pt[2])


def _write_assembly_tree(w: _Writer, assembly: Assembly, part_index: dict[UUID, int]) -> None:
    """Write assembly hierarchy section for tree reconstruction in Unity."""
    nodes: list[tuple[str, int, list[int]]] = []  # (name, type, child_indices)
    flat_instance_ids: list[str] = []

    def _flatten(node: Assembly | ComponentInstance) -> int:
        idx = len(nodes)
        if isinstance(node, Assembly):
            nodes.append((node.name or "", 0, []))
            child_indices = []
            for child in node.nodes:
                child_indices.append(_flatten(child))
            nodes[idx] = (nodes[idx][0], 0, child_indices)
        else:
            inst_flat_idx = len(flat_instance_ids)
            flat_instance_ids.append(str(node.id))
            nodes.append((node.name or "", 1, [inst_flat_idx]))
        return idx

    _flatten(assembly)

    w.u32(len(nodes))
    for name, ntype, children in nodes:
        w.string(name)
        w.u32(ntype)  # 0 = assembly, 1 = instance
        w.u32(len(children))
        for ci in children:
            w.u32(ci)

    w.u32(len(flat_instance_ids))
    for uid in flat_instance_ids:
        w.string(uid)


def _write_brep_summary(w: _Writer, part: PartDefinition) -> None:
    """Write BRep metadata summary for the property panel."""
    brep = part.brep
    w.u32(len(brep.faces))
    w.u32(len(brep.edges))
    w.u32(len(brep.vertices))


def export_assembly_bytes(assembly: Assembly) -> bytes:
    """Export an assembly to .cadmesh v2 binary bytes for Unity."""
    parts, instances = _collect_parts_and_instances(assembly)

    part_index: dict[UUID, int] = {p.id: i for i, p in enumerate(parts)}

    part_polylines: dict[UUID, list[list]] = {}
    for part in parts:
        brep_verts = [v.position for v in part.brep.vertices]
        all_polys = boundary_polylines(part.mesh, brep_verts)
        all_brep_map = build_boundary_to_brep_map(all_polys, part.brep)
        polys, _ = filter_parametric_seam_polylines(all_polys, all_brep_map, part.brep)
        part_polylines[part.id] = polys

    w = _Writer()
    w.raw(MAGIC)
    w.u32(VERSION_2)

    w.u32(len(parts))
    for part in parts:
        _write_part(w, part, part_polylines[part.id])
        _write_brep_summary(w, part)

    w.u32(len(instances))
    for part_idx, inst in instances:
        w.u32(part_idx)
        tr = np.asarray(inst.transform, dtype=np.float32).reshape(16)
        w.f32_array(tr)
        w.string(inst.name or "")
        w.string(str(inst.id))
        if inst.color_override is not None:
            w.u32(1)
            for c in inst.color_override:
                w.f32(c)
        else:
            w.u32(0)

    _write_assembly_tree(w, assembly, part_index)

    # File metadata
    meta = assembly.file_metadata
    w.string(meta.file_name if meta and meta.file_name else "")
    w.string(meta.file_path or "" if meta else "")
    w.string(meta.step_schema or "" if meta else "")
    w.string(meta.authoring_system or "" if meta else "")
    w.string(meta.units or "mm" if meta else "mm")

    return w.to_bytes()


def export_assembly(assembly: Assembly, output_path: str | Path) -> Path:
    """Export an assembly to .cadmesh binary format for Unity. Returns the path written to."""
    output_path = Path(output_path)
    output_path.write_bytes(export_assembly_bytes(assembly))
    return output_path
