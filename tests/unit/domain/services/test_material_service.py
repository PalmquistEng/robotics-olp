"""Unit tests for material resolution and mass computation."""

from __future__ import annotations

from uuid import uuid4

import pytest

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.material import Material
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.services.material_service import (
    build_parent_chain,
    compute_assembly_mass,
    compute_instance_mass,
    resolve_material,
)


def _part(volume_m3: float | None = 1.0, material: Material | None = None) -> PartDefinition:
    return PartDefinition(volume_m3=volume_m3, material=material)


def _instance(part: PartDefinition | None = None, material_override: Material | None = None) -> ComponentInstance:
    p = part or _part()
    return ComponentInstance(part=p, material_override=material_override)


class TestResolveMaterial:
    """Resolution order: instance override → parent assembly → part → None."""

    def test_instance_override_wins(self):
        mat_inst = Material(name="Instance", density=1000.0)
        mat_part = Material(name="Part", density=2000.0)
        inst = _instance(part=_part(material=mat_part), material_override=mat_inst)
        assert resolve_material(inst) is mat_inst

    def test_parent_override_when_no_instance_override(self):
        mat_asm = Material(name="Assembly", density=1500.0)
        asm = Assembly(material_override=mat_asm)
        inst = _instance(part=_part(material=None))
        assert resolve_material(inst, parent_chain=[asm]) is mat_asm

    def test_part_material_when_no_overrides(self):
        mat_part = Material(name="Part", density=800.0)
        inst = _instance(part=_part(material=mat_part))
        assert resolve_material(inst) is mat_part

    def test_none_when_no_material_anywhere(self):
        inst = _instance(part=_part(material=None))
        assert resolve_material(inst) is None

    def test_nearest_parent_override_wins(self):
        mat_root = Material(name="Root", density=1000.0)
        mat_sub = Material(name="Sub", density=2000.0)
        root = Assembly(material_override=mat_root)
        sub = Assembly(material_override=mat_sub)
        inst = _instance(part=_part(material=None))
        # Parent chain from root to immediate parent: [root, sub]
        assert resolve_material(inst, parent_chain=[root, sub]) is mat_sub


class TestComputeInstanceMass:
    """Mass = volume * density from resolved material."""

    def test_returns_volume_times_density(self):
        mat = Material(name="Steel", density=7850.0)
        inst = _instance(part=_part(volume_m3=0.001, material=mat))
        assert compute_instance_mass(inst) == pytest.approx(7.85)

    def test_none_when_no_material(self):
        inst = _instance(part=_part(material=None))
        assert compute_instance_mass(inst) is None

    def test_none_when_no_volume(self):
        mat = Material(name="Steel", density=7850.0)
        inst = _instance(part=_part(volume_m3=None, material=mat))
        assert compute_instance_mass(inst) is None


class TestComputeAssemblyMass:
    """Recursive sum of instance masses; None when no resolvable material."""

    def test_single_instance(self):
        mat = Material(name="M", density=1000.0)
        inst = _instance(part=_part(volume_m3=0.002, material=mat))
        asm = Assembly(nodes=[inst])
        assert compute_assembly_mass(asm) == pytest.approx(2.0)

    def test_sum_children(self):
        mat = Material(name="M", density=1000.0)
        a = _instance(part=_part(volume_m3=0.001, material=mat))
        b = _instance(part=_part(volume_m3=0.002, material=mat))
        asm = Assembly(nodes=[a, b])
        assert compute_assembly_mass(asm) == pytest.approx(3.0)

    def test_none_when_no_material_in_subtree(self):
        asm = Assembly(nodes=[_instance(part=_part(material=None))])
        assert compute_assembly_mass(asm) is None

    def test_nested_assembly_mass(self):
        mat = Material(name="M", density=1000.0)
        inner = Assembly(nodes=[_instance(part=_part(volume_m3=0.001, material=mat))])
        root = Assembly(nodes=[inner, _instance(part=_part(volume_m3=0.002, material=mat))])
        assert compute_assembly_mass(root) == pytest.approx(3.0)


class TestBuildParentChain:
    """Find instance by id and return list of parent assemblies from root to parent."""

    def test_find_instance_at_root_level(self, root_assembly_id, instance_id):
        inst = _instance()
        inst = inst.model_copy(update={"id": instance_id})
        asm = Assembly(id=root_assembly_id, nodes=[inst])
        chain = build_parent_chain(asm, instance_id)
        assert chain is not None
        assert len(chain) == 0

    def test_find_instance_one_level_deep(self, root_assembly_id, instance_id):
        inst = _instance()
        inst = inst.model_copy(update={"id": instance_id})
        sub_id = uuid4()
        sub = Assembly(id=sub_id, nodes=[inst])
        root = Assembly(id=root_assembly_id, nodes=[sub])
        chain = build_parent_chain(root, instance_id)
        assert chain is not None
        assert len(chain) == 1
        assert chain[0].id == sub_id

    def test_find_instance_two_levels_deep(self, root_assembly_id, instance_id):
        inst = _instance()
        inst = inst.model_copy(update={"id": instance_id})
        sub_id = uuid4()
        middle_id = uuid4()
        sub = Assembly(id=sub_id, nodes=[inst])
        middle = Assembly(id=middle_id, nodes=[sub])
        root = Assembly(id=root_assembly_id, nodes=[middle])
        chain = build_parent_chain(root, instance_id)
        assert chain is not None
        assert len(chain) == 2
        assert chain[0].id == middle_id
        assert chain[1].id == sub_id

    def test_returns_none_when_instance_not_found(self, root_assembly_id):
        asm = Assembly(id=root_assembly_id, nodes=[])
        chain = build_parent_chain(asm, uuid4())
        assert chain is None
