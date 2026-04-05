"""Build POI geometry cache from parts (lazy, per-part)."""

from __future__ import annotations

from robotics_olp.domain.model.brep_model import Edge, Face, Vertex
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.model.poi import (
    POIGeometryCache,
    POIEntry,
    POITopologyType,
    POIType,
)


def build_pois_for_part(cache: POIGeometryCache, part: PartDefinition) -> None:
    """
    Build and cache POI entries for one part.

    Extracts from part's BRep, stores keyed by (part_id, poi_type, topology_index).
    Idempotent: skips if part already built.
    """
    part_id = part.id
    if cache.is_part_built(part_id):
        return

    brep = part.brep

    for idx, v in enumerate(brep.vertices):
        cache.set(part_id, POIEntry(
            poi_type=POIType.VERTEX,
            position=v.position,
            topology_type=POITopologyType.VERTEX,
            topology_index=idx,
        ))

    for idx, e in enumerate(brep.edges):
        if e.mid_point is not None:
            cache.set(part_id, POIEntry(
                poi_type=POIType.EDGE_MIDPOINT,
                position=e.mid_point,
                topology_type=POITopologyType.EDGE,
                topology_index=idx,
                direction=e.direction,
                radius=e.radius,
                normal=e.circle_normal,
            ))
        if e.circle_center is not None:
            cache.set(part_id, POIEntry(
                poi_type=POIType.EDGE_CENTER,
                position=e.circle_center,
                topology_type=POITopologyType.EDGE,
                topology_index=idx,
                radius=e.radius,
                normal=e.circle_normal,
            ))

    for idx, f in enumerate(brep.faces):
        if f.centroid is not None:
            cache.set(part_id, POIEntry(
                poi_type=POIType.FACE_CENTROID,
                position=f.centroid,
                topology_type=POITopologyType.FACE,
                topology_index=idx,
                direction=f.axis,
                radius=f.radius,
                normal=f.plane_normal,
            ))
        if f.centerline is not None:
            axis_point, axis_dir = f.centerline
            cache.set(part_id, POIEntry(
                poi_type=POIType.CYLINDER_AXIS_POINT,
                position=axis_point,
                topology_type=POITopologyType.FACE,
                topology_index=idx,
                direction=axis_dir,
                radius=f.radius,
            ))

    cache.mark_part_built(part_id)


def get_or_build_pois(cache: POIGeometryCache, part: PartDefinition) -> list[POIEntry]:
    """
    Get POI entries for a part, building on demand if not yet cached.

    Returns all POI entries for the part in part-local space.
    """
    build_pois_for_part(cache, part)
    return cache.get_all_for_part(part.id)
