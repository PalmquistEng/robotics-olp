"""
Material resolution and mass computation — pure domain logic.

Resolution hierarchy (highest priority first):
  1. ComponentInstance.material_override
  2. Nearest parent Assembly.material_override (walking up)
  3. PartDefinition.material
  4. None
"""

from __future__ import annotations

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.material import Material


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
    """Compute mass (kg) for a single instance, or None if material/volume unavailable."""
    mat = resolve_material(instance, parent_chain)
    if mat is None:
        return None
    vol = instance.part.volume_m3
    if vol is None:
        return None
    return vol * mat.density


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
