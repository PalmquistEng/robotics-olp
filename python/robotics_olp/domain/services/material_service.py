"""
Material resolution, mass computation, and assembly geometry — pure domain logic.

Resolution hierarchy (highest priority first):
  1. ComponentInstance.material_override
  2. Nearest parent Assembly.material_override (walking up)
  3. PartDefinition.material
  4. None

Units:
  - Volume: m³ (SI). OCC/B-Rep uses mm, mesh uses mm; conversions applied.
  - Density: kg/m³ (SI, per Material model).
  - Mass: kg (SI). mass = volume_m3 * density_kg_per_m3.
"""

from __future__ import annotations

import numpy as np

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.material import Material

# 1 mm³ = 1e-9 m³ (OCC and mesh use mm as length unit)
_MM3_TO_M3 = 1e-9


def resolve_material(
    instance: ComponentInstance,
    parent_chain: list[Assembly] | None = None,
) -> Material | None:
    """Resolve effective material for an instance using the override hierarchy."""
    if instance.material_override is not None:
        return instance.material_override

    if parent_chain:
        for assembly in reversed(parent_chain):
            if assembly.material_override is not None:
                return assembly.material_override

    return instance.part.material


def compute_instance_mass(
    instance: ComponentInstance,
    parent_chain: list[Assembly] | None = None,
) -> float | None:
    """Compute mass (kg) for a single instance, or None if material/volume unavailable.

    Uses volume in m³ and density in kg/m³: mass_kg = volume_m3 * density_kg_per_m3.
    """
    mat = resolve_material(instance, parent_chain)
    if mat is None:
        return None
    vol_m3 = compute_instance_volume(instance)
    if vol_m3 is None or vol_m3 <= 0:
        return None
    return vol_m3 * mat.density


def compute_assembly_mass(
    node: Assembly | ComponentInstance,
    parent_chain: list[Assembly] | None = None,
) -> float | None:
    """Recursively compute total mass (kg) for an assembly subtree.

    Returns None only when *no* descendant has a resolvable material.
    """
    chain = parent_chain or []

    if isinstance(node, ComponentInstance):
        return compute_instance_mass(node, chain)

    total = 0.0
    any_resolved = False
    new_chain = [*chain, node]
    for child in node.nodes:
        child_mass = compute_assembly_mass(child, new_chain)
        if child_mass is not None:
            total += child_mass
            any_resolved = True

    return total if any_resolved else None


def compute_instance_volume(instance: ComponentInstance) -> float | None:
    """Volume (m³) for a single instance. Uses volume_m3 if available, else mesh volume.

    - volume_m3: from OCC B-Rep (already in m³)
    - mesh.volume(): returns mm³; convert to m³ via _MM3_TO_M3
    """
    if instance.part.volume_m3 is not None and instance.part.volume_m3 > 0:
        return instance.part.volume_m3
    vol_mm3 = instance.part.mesh.volume()
    return vol_mm3 * _MM3_TO_M3 if vol_mm3 else None


def compute_assembly_volume(
    node: Assembly | ComponentInstance,
) -> float | None:
    """Recursively compute total volume (m³) for an assembly subtree.

    Returns None only when *no* descendant has geometry.
    """
    if isinstance(node, ComponentInstance):
        return compute_instance_volume(node)

    total = 0.0
    any_volume = False
    for child in node.nodes:
        child_vol = compute_assembly_volume(child)
        if child_vol is not None:
            total += child_vol
            any_volume = True

    return total if any_volume else None


def _transform_point(tr: np.ndarray, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Transform point by row-major 4x4 matrix."""
    w = 1.0
    x2 = tr[0, 0] * x + tr[0, 1] * y + tr[0, 2] * z + tr[0, 3] * w
    y2 = tr[1, 0] * x + tr[1, 1] * y + tr[1, 2] * z + tr[1, 3] * w
    z2 = tr[2, 0] * x + tr[2, 1] * y + tr[2, 2] * z + tr[2, 3] * w
    return (float(x2), float(y2), float(z2))


def compute_assembly_bbox(
    node: Assembly | ComponentInstance,
    parent_chain: list[Assembly] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Recursively compute axis-aligned bounding box for an assembly subtree in mm.

    Returns (min_corner, max_corner) or None if subtree has no geometry.
    """
    chain = parent_chain or []

    if isinstance(node, ComponentInstance):
        bbox = node.part.mesh.bounding_box()
        if bbox is None:
            return None
        lo, hi = bbox
        tr = np.asarray(node.transform, dtype=np.float64).reshape(4, 4)
        corners = [
            (lo[0], lo[1], lo[2]),
            (hi[0], lo[1], lo[2]),
            (hi[0], hi[1], lo[2]),
            (lo[0], hi[1], lo[2]),
            (lo[0], lo[1], hi[2]),
            (hi[0], lo[1], hi[2]),
            (hi[0], hi[1], hi[2]),
            (lo[0], hi[1], hi[2]),
        ]
        transformed = [_transform_point(tr, x, y, z) for x, y, z in corners]
        xs = [p[0] for p in transformed]
        ys = [p[1] for p in transformed]
        zs = [p[2] for p in transformed]
        return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))

    all_lo: list[float] = []
    all_hi: list[float] = []
    new_chain = [*chain, node]
    for child in node.nodes:
        child_bbox = compute_assembly_bbox(child, new_chain)
        if child_bbox is not None:
            all_lo.extend(child_bbox[0])
            all_hi.extend(child_bbox[1])
    if not all_lo:
        return None
    return (
        (min(all_lo[0::3]), min(all_lo[1::3]), min(all_lo[2::3])),
        (max(all_hi[0::3]), max(all_hi[1::3]), max(all_hi[2::3])),
    )


def build_parent_chain(
    assembly: Assembly,
    target_instance_id: object,
) -> list[Assembly] | None:
    """Walk the assembly tree and return the chain of parent Assemblies for a given instance ID.

    The root assembly is excluded from the returned list (root-level instance yields []).
    """

    def _walk(
        node: Assembly | ComponentInstance,
        chain: list[Assembly],
    ) -> list[Assembly] | None:
        if isinstance(node, ComponentInstance):
            return list(chain) if node.id == target_instance_id else None
        new_chain = [*chain, node]
        for child in node.nodes:
            result = _walk(child, new_chain)
            if result is not None:
                return result
        return None

    result = _walk(assembly, [])
    if result is None:
        return None
    # Exclude the root assembly so root-level instance yields [] and depth matches expectation
    return result[1:]
