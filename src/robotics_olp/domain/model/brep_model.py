"""
B-Rep shape model (domain abstraction over OCC).

No OCC types in domain. Entity IDs are int, matching OCC exploration order
(face index, edge index, vertex index) so triangle_to_face and lookups align.
"""

from __future__ import annotations

from pydantic import Field

from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.core_types import Point3


class Vertex(StrictBaseModel):
    occ_index: int = Field(..., description="OCC exploration index")
    position: Point3 = Field(..., description="3D coordinates of the B-Rep vertex")


class Edge(StrictBaseModel):
    occ_index: int = Field(..., description="OCC exploration index")
    polyline: list[Point3] = Field(
        default_factory=list,
        description="Discretized edge curve as ordered 3D points",
    )
    curve_type: str = Field(default="Unknown", description="Curve type: Line, Circle, Ellipse, BSpline, …")
    length: float | None = Field(default=None, description="Arc length in model units (mm)")
    radius: float | None = Field(default=None, description="Radius for circular/elliptical edges")


class Face(StrictBaseModel):
    occ_index: int = Field(..., description="OCC exploration index for extraction alignment")
    surface_type: str = Field(default="Unknown", description="Surface type: Plane, Cylinder, Sphere, Cone, …")
    area: float | None = Field(default=None, description="Surface area in model units² (mm²)")
    radius: float | None = Field(default=None, description="Radius for cylindrical/spherical/conical faces")


class BRepModel(StrictBaseModel):
    """B-Rep topology: faces, edges, vertices.."""

    faces: list[Face] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    vertices: list[Vertex] = Field(default_factory=list)
