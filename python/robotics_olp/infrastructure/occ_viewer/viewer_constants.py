"""Shared OCC viewer constants: colors, AIS selection modes, topology pick keys."""

from __future__ import annotations

from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_sRGB
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX

from robotics_olp.domain.model.selection import PickMode, PickResult

BLACK = Quantity_Color(0.0, 0.0, 0.0, Quantity_TOC_sRGB)
SELECT_GREEN = Quantity_Color(0.0, 0.85, 0.3, Quantity_TOC_sRGB)

AIS_SEL_SHAPE = 0
AIS_SEL_VERTEX = 1
AIS_SEL_EDGE = 2
AIS_SEL_FACE = 4

TOPABS_TO_PICK_MODE = {
    TopAbs_FACE: PickMode.FACE,
    TopAbs_EDGE: PickMode.EDGE,
    TopAbs_VERTEX: PickMode.VERTEX,
}


def topology_pick_key(result: PickResult) -> tuple[object, ...]:
    """Key for comparing topology picks (aligned with SelectionMixin._pick_key)."""
    return (result.mode, result.instance_id, result.face_index, result.edge_index, result.vertex_index)
