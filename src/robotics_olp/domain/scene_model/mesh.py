"""Triangulated mesh and B-rep edge data (pure domain models)."""

from __future__ import annotations

from pydantic import ConfigDict, Field

from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.core_types import Point3

Point3D = Point3
"""Backward-compatible alias."""

Triangle = tuple[int, int, int]
Polyline = list[Point3]


class MeshData(StrictBaseModel):
    """Triangulated mesh: vertices, normals, triangle indices."""

    model_config = ConfigDict(frozen=False)

    vertices: list[Point3D] = Field(default_factory=list, description="Vertex positions (x, y, z)")
    normals: list[Point3D] = Field(default_factory=list, description="Vertex normals (x, y, z)")
    triangles: list[Triangle] = Field(default_factory=list, description="Triangle indices (i, j, k)")

    def to_dict(self) -> dict[str, list[Point3D] | list[Triangle]]:
        return {"vertices": self.vertices, "normals": self.normals, "triangles": self.triangles}


class EdgeData(StrictBaseModel):
    """B-rep edges as list of polylines (each polyline = list of 3D points)."""

    model_config = ConfigDict(frozen=False)

    polylines: list[Polyline] = Field(default_factory=list, description="One polyline per edge")

    def to_list(self) -> list[Polyline]:
        return self.polylines
