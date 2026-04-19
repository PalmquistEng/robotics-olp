"""Shared OCC viewer constants: colors, AIS selection modes, topology pick keys."""

from __future__ import annotations

from enum import IntEnum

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


class TopologyResolutionRank(IntEnum):
    """Finer sub-shape geometry has a higher rank (vertex finest, instance coarsest)."""

    INSTANCE = 1
    FACE = 2
    EDGE = 3
    VERTEX = 4


_PICK_MODE_TO_RESOLUTION_RANK: dict[PickMode, TopologyResolutionRank] = {
    PickMode.INSTANCE: TopologyResolutionRank.INSTANCE,
    PickMode.FACE: TopologyResolutionRank.FACE,
    PickMode.EDGE: TopologyResolutionRank.EDGE,
    PickMode.VERTEX: TopologyResolutionRank.VERTEX,
    PickMode.POI: TopologyResolutionRank.VERTEX,
}


def topology_resolution_rank(mode: PickMode) -> TopologyResolutionRank:
    """Rank used when resolving competing viewport picks (hover / click)."""
    return _PICK_MODE_TO_RESOLUTION_RANK[mode]


# When the first AIS hit is a face, later hits are scanned in list order within each tier;
# tiers follow vertex → edge → fall back to the face (see ``OccViewerPickingMixin._choose_pick_from_ordered_hits``).
TOPOLOGY_FACE_ADJACENT_PREFERENCE: tuple[PickMode, PickMode] = (
    PickMode.VERTEX,
    PickMode.EDGE,
)


def topology_pick_key(result: PickResult) -> tuple[object, ...]:
    """Key for comparing topology picks (aligned with SelectionMixin._pick_key)."""
    return (
        result.mode,
        result.instance_id,
        result.face_index,
        result.edge_index,
        result.vertex_index,
        result.poi_kind,
        result.source_edge_index,
        getattr(result, "source_face_index", None),
        getattr(result, "measurement_face_boundary_only", False),
    )
