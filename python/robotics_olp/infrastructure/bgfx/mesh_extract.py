"""Extract a flat vertex/normal/index mesh from an Assembly for bgfx upload."""

from __future__ import annotations

import numpy as np

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance


def extract_assembly_mesh(
    assembly: Assembly,
) -> tuple[list[float], list[float], list[int]]:
    """Walk the assembly tree and return (vertices, normals, indices) as flat lists.

    Transforms are baked into positions; normals are rotated by the 3x3
    upper-left of each instance transform.
    """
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
