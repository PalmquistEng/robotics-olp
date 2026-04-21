"""
Point of Interest (POI) geometry cache.

Caches model-space geometry per part (not per instance).
POIs are stored in part-local space; transform via instance matrix at render time.

Lazy generation: POIs are built per part on demand, not at assembly load.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

import numpy as np
from pydantic import Field, PrivateAttr

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.domain.model.brep_model import SurfaceType


class POITopologyType(str, Enum):
    """Topology entity type for cache key (vertex, edge, face)."""

    VERTEX = "vertex"
    EDGE = "edge"
    FACE = "face"


class POIType(str, Enum):
    """
    Interaction-oriented POI type.

    Used for measurement logic, UI snapping priority, and visual markers.
    """

    VERTEX = "vertex"
    EDGE_MIDPOINT = "edge_midpoint"
    EDGE_CENTER = "edge_center"
    FACE_CENTROID = "face_centroid"
    CYLINDER_AXIS_POINT = "cylinder_axis_point"


def _transform_point(tr: np.ndarray, x: float, y: float, z: float) -> Point3:
    """Transform point by row-major 4x4 matrix."""
    w = 1.0
    x2 = tr[0, 0] * x + tr[0, 1] * y + tr[0, 2] * z + tr[0, 3] * w
    y2 = tr[1, 0] * x + tr[1, 1] * y + tr[1, 2] * z + tr[1, 3] * w
    z2 = tr[2, 0] * x + tr[2, 1] * y + tr[2, 2] * z + tr[2, 3] * w
    return (float(x2), float(y2), float(z2))


class POIEntry(StrictBaseModel):
    """
    Single POI with explicit type and local position.

    Interaction-oriented: each entry has one POIType for snapping/measurement/display.
    """

    poi_type: POIType = Field(..., description="Interaction type for snapping, measurement, display")
    position: Point3 = Field(..., description="3D position in part-local space")
    topology_type: POITopologyType = Field(..., description="Vertex, edge, or face")
    topology_index: int = Field(..., description="Index into BRep vertices/edges/faces")
    direction: Point3 | None = Field(default=None, description="Direction vector; for edges, cylinder axis")
    radius: float | None = Field(default=None, description="Radius; for circular edges, cylindrical faces")
    normal: Point3 | None = Field(default=None, description="Plane normal; for circular edges, planar faces")

    def to_world(self, instance_transform: np.ndarray) -> Point3:
        """Compute world-space position: instance_transform * local position."""
        tr = np.asarray(instance_transform, dtype=np.float64).reshape(4, 4)
        return _transform_point(tr, *self.position)


# Legacy geometry-oriented types (kept for BRep extraction; not used in cache)
class VertexPOIData(StrictBaseModel):
    """Cached POI data for a vertex."""

    position: Point3 = Field(..., description="3D position in part-local space")


class EdgePOIData(StrictBaseModel):
    """Cached POI data for an edge."""

    midpoint: Point3 = Field(..., description="Parametric midpoint in part-local space")
    center: Point3 | None = Field(default=None, description="Circle/ellipse center; only for circular edges")
    radius: float | None = Field(default=None, description="Radius; only for circular/elliptical edges")
    normal: Point3 | None = Field(default=None, description="Plane normal; only for circular edges")
    direction: Point3 | None = Field(default=None, description="Direction vector; only for linear edges")


class FacePOIData(StrictBaseModel):
    """Cached POI data for a face."""

    centroid: Point3 = Field(
        ...,
        description=(
            "Face POI anchor in part-local space: UV-midpoint (surface centre) "
            "for planar faces, surface centre of mass for curved faces."
        ),
    )
    surface_type: SurfaceType = Field(default=SurfaceType.OTHER, description="Plane, Cylinder, Sphere, …")
    plane_normal: Point3 | None = Field(default=None, description="Normal; only for planar faces")
    axis: Point3 | None = Field(default=None, description="Axis direction; only for cylindrical faces")
    radius: float | None = Field(default=None, description="Radius; only for cylindrical faces")
    centerline: tuple[Point3, Point3] | None = Field(
        default=None,
        description="(point, direction) centerline; only for cylindrical faces",
    )


POIGeometryData = VertexPOIData | EdgePOIData | FacePOIData


class POIGeometry(StrictBaseModel):
    """POI for display: world-space position with topology reference."""

    world_position: Point3 = Field(..., description="Position in world space (after instance transform)")
    poi_type: POIType = Field(..., description="Interaction type for snapping, measurement, display")
    topology_ref: tuple[Any, POITopologyType, int] = Field(
        ...,
        description="(instance_id, topology_type, topology_index)",
    )


POICacheKey = tuple[Any, POIType, int]


class POIGeometryCache(StrictBaseModel):
    """
    Lazy cache of model-space POI geometry, keyed by part (not instance).

    Key: (part_id, poi_type, topology_index)
    Value: POIEntry

    Reduces memory: same part instanced 100× → 1 cache entry, not 100.
    At runtime: world_position = instance_transform * local_poi.position

    Lazy: POIs are built per part on demand via get_or_build(part_id).
    """

    model_config = {"frozen": False}

    _cache: dict[POICacheKey, POIEntry] = PrivateAttr(default_factory=dict)
    _parts_built: set[Any] = PrivateAttr(default_factory=set)

    def get(
        self,
        part_id: Any,
        poi_type: POIType,
        topology_index: int,
    ) -> POIEntry | None:
        """Look up cached POI entry."""
        key = (part_id, poi_type, topology_index)
        return self._cache.get(key)

    def get_all_for_part(self, part_id: Any) -> list[POIEntry]:
        """Return all cached POI entries for a part."""
        return [v for k, v in self._cache.items() if k[0] == part_id]

    def set(self, part_id: Any, entry: POIEntry) -> None:
        """Store POI entry."""
        key = (part_id, entry.poi_type, entry.topology_index)
        self._cache[key] = entry

    def is_part_built(self, part_id: Any) -> bool:
        """True if POIs for this part have been built."""
        return part_id in self._parts_built

    def mark_part_built(self, part_id: Any) -> None:
        """Mark part as built (used by get_or_build)."""
        self._parts_built.add(part_id)

    def clear(self) -> None:
        """Clear all cached POIs."""
        self._cache.clear()
        self._parts_built.clear()

    def __len__(self) -> int:
        return len(self._cache)
