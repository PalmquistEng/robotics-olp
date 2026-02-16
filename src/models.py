"""
Pydantic 2 models and type aliases for OLP mesh and edge data.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# --- Type aliases (for clarity and reuse) ---
Point3D = tuple[float, float, float]
Triangle = tuple[int, int, int]
Polyline = list[Point3D]


class MeshData(BaseModel):
    """Triangulated mesh: vertices, normals, and triangle indices."""

    vertices: list[Point3D] = Field(default_factory=list, description="Vertex positions (x, y, z)")
    normals: list[Point3D] = Field(default_factory=list, description="Vertex normals (x, y, z)")
    triangles: list[Triangle] = Field(default_factory=list, description="Triangle indices (i, j, k)")

    model_config = {"frozen": False}

    def to_dict(self) -> dict[str, Any]:
        """For viewer compatibility: expose as dict with keys vertices, normals, triangles."""
        return {
            "vertices": self.vertices,
            "normals": self.normals,
            "triangles": self.triangles,
        }


class EdgeData(BaseModel):
    """B-rep edges as a list of polylines (each polyline is a list of 3D points)."""

    polylines: list[Polyline] = Field(default_factory=list, description="One polyline per edge")

    model_config = {"frozen": False}

    def to_list(self) -> list[Polyline]:
        """For viewer compatibility: expose as list of polylines."""
        return self.polylines
