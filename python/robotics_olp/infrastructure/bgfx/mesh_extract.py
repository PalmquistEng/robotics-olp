"""Extract per-instance mesh data from an Assembly for bgfx upload.

Key design: identical PartDefinitions share one GPU mesh (register once,
instance many).  The caller should use ``extract_scene`` and upload via
the instanced C++ API (register_mesh / add_instance).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

import numpy as np

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance


@dataclass
class ExtractedMesh:
    """Unique mesh geometry, registered once on the GPU."""
    mesh_id: int
    vertices: list[float]
    normals: list[float]
    indices: list[int]
    edge_vertices: list[float] = field(default_factory=list)


@dataclass
class ExtractedInstance:
    """One placed instance referencing a shared mesh."""
    instance_id: int          # picking ID (1-based, 0 = background)
    mesh_id: int              # references ExtractedMesh.mesh_id
    component_id: UUID
    component_name: str | None
    transform: list[float]    # 16 floats, bgfx row-vector convention


@dataclass
class ExtractedScene:
    """Complete scene ready for upload: shared meshes + instances."""
    meshes: list[ExtractedMesh] = field(default_factory=list)
    instances: list[ExtractedInstance] = field(default_factory=list)


def extract_scene(assembly: Assembly) -> ExtractedScene:
    """Walk the assembly tree, deduplicate parts, and return a scene.

    Meshes are in part-local space; transforms are transposed from numpy
    (column-vector M*v) to bgfx (row-vector v*M) convention.
    """
    scene = ExtractedScene()
    part_to_mesh_id: dict[int, int] = {}   # id(PartDefinition) → mesh_id
    mesh_counter = [1]
    instance_counter = [1]

    def _walk(node: Assembly | ComponentInstance, parent_xform: np.ndarray) -> None:
        if isinstance(node, ComponentInstance):
            world = parent_xform @ node.transform
            mesh = node.part.mesh
            if not mesh or not mesh.vertices or not mesh.triangles:
                return

            part_key = id(node.part)
            if part_key not in part_to_mesh_id:
                mid = mesh_counter[0]
                mesh_counter[0] += 1
                part_to_mesh_id[part_key] = mid

                verts = np.array(mesh.vertices, dtype=np.float32).flatten().tolist()
                norms = np.array(mesh.normals, dtype=np.float32).flatten().tolist()
                indices = np.array(mesh.triangles, dtype=np.uint32).flatten().tolist()

                edge_verts: list[float] = []
                if node.part.brep and node.part.brep.edges:
                    for edge in node.part.brep.edges:
                        poly = edge.polyline
                        for i in range(len(poly) - 1):
                            edge_verts.extend(poly[i])
                            edge_verts.extend(poly[i + 1])

                scene.meshes.append(ExtractedMesh(mid, verts, norms, indices, edge_verts))

            bgfx_xform = world.astype(np.float32).T.flatten().tolist()
            iid = instance_counter[0]
            instance_counter[0] += 1
            scene.instances.append(ExtractedInstance(
                instance_id=iid,
                mesh_id=part_to_mesh_id[part_key],
                component_id=node.id,
                component_name=node.name,
                transform=bgfx_xform,
            ))

        elif isinstance(node, Assembly):
            for child in node.nodes:
                _walk(child, parent_xform)

    _walk(assembly, np.eye(4, dtype=np.float64))
    return scene


# ── Legacy APIs (kept for backwards compatibility) ───────────────────


@dataclass
class SceneObject:
    """One renderable object: mesh in part-local space + world transform."""
    render_id: int
    instance_id: UUID
    instance_name: str | None
    vertices: list[float]
    normals: list[float]
    indices: list[int]
    transform: list[float]


def extract_assembly_objects(assembly: Assembly) -> list[SceneObject]:
    """Walk the assembly tree and return one SceneObject per ComponentInstance."""
    scene = extract_scene(assembly)
    mesh_map = {m.mesh_id: m for m in scene.meshes}
    result: list[SceneObject] = []
    for inst in scene.instances:
        em = mesh_map[inst.mesh_id]
        result.append(SceneObject(
            render_id=inst.instance_id,
            instance_id=inst.component_id,
            instance_name=inst.component_name,
            vertices=em.vertices,
            normals=em.normals,
            indices=em.indices,
            transform=inst.transform,
        ))
    return result


def extract_assembly_mesh(
    assembly: Assembly,
) -> tuple[list[float], list[float], list[int]]:
    """Legacy: flatten entire assembly into one mesh (transforms baked in)."""
    all_verts: list[np.ndarray] = []
    all_norms: list[np.ndarray] = []
    all_indices: list[np.ndarray] = []
    offset = 0

    def _walk(node: Assembly | ComponentInstance, parent_xform: np.ndarray) -> None:
        nonlocal offset

        if isinstance(node, ComponentInstance):
            world = parent_xform @ node.transform
            mesh = node.part.mesh
            if not mesh or not mesh.vertices or not mesh.triangles:
                return

            verts = np.array(mesh.vertices, dtype=np.float64)
            norms = np.array(mesh.normals, dtype=np.float64)
            tris = np.array(mesh.triangles, dtype=np.uint32)

            rot = world[:3, :3]
            trans = world[:3, 3]
            verts_w = (rot @ verts.T).T + trans

            norm_rot = np.linalg.inv(rot).T
            norms_w = (norm_rot @ norms.T).T
            row_norms = np.linalg.norm(norms_w, axis=1, keepdims=True)
            row_norms[row_norms < 1e-12] = 1.0
            norms_w /= row_norms

            all_verts.append(verts_w.astype(np.float32))
            all_norms.append(norms_w.astype(np.float32))
            all_indices.append(tris + offset)
            offset += len(verts)

        elif isinstance(node, Assembly):
            for child in node.nodes:
                _walk(child, parent_xform)

    _walk(assembly, np.eye(4, dtype=np.float64))

    if not all_verts:
        return [], [], []

    flat_v = np.concatenate(all_verts).flatten().tolist()
    flat_n = np.concatenate(all_norms).flatten().tolist()
    flat_i = np.concatenate(all_indices).flatten().tolist()
    return flat_v, flat_n, flat_i
