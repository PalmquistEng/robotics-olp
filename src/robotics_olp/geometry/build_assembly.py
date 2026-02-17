"""
Build Assembly from OCC shape (compound tree with instance transforms).

One PartDefinition per unique TShape; ComponentInstance per occurrence with transform.
Meshes stay part-local; never bake OCC Location into geometry.
"""

from __future__ import annotations

import numpy as np
from OCC.Core.TopAbs import TopAbs_COMPOUND
from OCC.Core.TopoDS import TopoDS_Iterator, TopoDS_Shape
from OCC.Core.TopLoc import TopLoc_Location

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.geometry.build_part import build_part_from_occ_shape


def _rigid_safe_4x4(tr: np.ndarray) -> np.ndarray:
    """Return tr if it is a valid rigid transform (|det| ~ 1), else identity."""
    if tr.size != 16:
        return np.eye(4, dtype=np.float64)
    tr = np.asarray(tr, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(tr)):
        return np.eye(4, dtype=np.float64)
    try:
        det = np.linalg.det(tr)
        if not np.isfinite(det) or abs(det) < 0.5 or abs(det) > 1.5:
            return np.eye(4, dtype=np.float64)
    except Exception:
        return np.eye(4, dtype=np.float64)
    return tr


def occ_location_to_4x4(location: TopLoc_Location) -> np.ndarray:
    """Convert OCC TopLoc_Location to 4x4 row-major float64 matrix (rigid only; identity if singular)."""
    trsf = location.Transformation()
    # VectorialPart: 3x3 (1-based), TranslationPart: gp_XYZ
    mat = trsf.VectorialPart()
    tx = trsf.TranslationPart().X()
    ty = trsf.TranslationPart().Y()
    tz = trsf.TranslationPart().Z()
    out = np.eye(4, dtype=np.float64)
    for i in range(3):
        for j in range(3):
            out[i, j] = mat.Value(i + 1, j + 1)
    out[0, 3] = tx
    out[1, 3] = ty
    out[2, 3] = tz
    return _rigid_safe_4x4(out)


def build_assembly_from_occ_shape(shape: TopoDS_Shape) -> Assembly:
    """
    Recursively traverse OCC shape tree and build Assembly with shared PartDefinitions.

    Uses TShape() as key so identical geometry is not duplicated. Instance transform
    comes from OCC Location; mesh is always part-local.
    """
    definition_cache: dict[int, PartDefinition] = {}
    root_result = _build_node(shape, definition_cache)
    if isinstance(root_result, ComponentInstance):
        return Assembly(nodes=[root_result])
    return root_result


def _build_node(shape: TopoDS_Shape, definition_cache: dict[int, PartDefinition]) -> Assembly | ComponentInstance:
    # pythonocc TopoDS_Iterator(shape) uses default cumLoc=True, so child.Location() is world transform
    if shape.ShapeType() == TopAbs_COMPOUND:
        children: list[ComponentInstance | Assembly] = []
        it = TopoDS_Iterator(shape)
        while it.More():
            child = it.Value()
            children.append(_build_node(child, definition_cache))
            it.Next()
        return Assembly(nodes=children)

    # Leaf: solid or other non-compound shape
    tshape_id = id(shape.TShape())
    if tshape_id not in definition_cache:
        shape_local = shape.Located(TopLoc_Location())
        definition_cache[tshape_id] = build_part_from_occ_shape(shape_local)
    part = definition_cache[tshape_id]
    transform = occ_location_to_4x4(shape.Location())
    return ComponentInstance(part=part, transform=transform)
