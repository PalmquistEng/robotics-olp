"""
Build PartDefinition from an OCC shape (geometry only; no assembly).

Pipeline: extract_brep -> tessellate -> PartDefinition.
Shape must already be meshed (e.g. after load_step_file).
"""

from __future__ import annotations

from OCC.Core.TopoDS import TopoDS_Shape

from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.geometry.brep.extract import extract_brep
from robotics_olp.geometry.brep.tessellate import tessellate


def build_part_from_occ_shape(shape: TopoDS_Shape) -> PartDefinition:
    """
    Build PartDefinition from a single OCC shape (single part, part-local mesh).

    No assembly logic. Mesh is in part-local coordinates; instance transforms
    belong on ComponentInstance in the app layer.
    """
    brep = extract_brep(shape)
    mesh = tessellate(shape, brep)
    return PartDefinition(brep=brep, mesh=mesh)
