"""
B-Rep shape model (domain abstraction over OCC).

No OCC types in domain. Entity IDs are int, matching OCC exploration order
(face index, edge index, vertex index) so triangle_to_face and lookups align.
"""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.base import StrictBaseModel


class CurveType(str, Enum):
    """Curve type for B-Rep edges."""

    LINE = "Line"
    CIRCLE = "Circle"
    ELLIPSE = "Ellipse"
    HYPERBOLA = "Hyperbola"
    PARABOLA = "Parabola"
    BEZIER = "Bezier"
    BSPLINE = "BSpline"
    OFFSET = "Offset"
    UNKNOWN = "Unknown"


class BodyTopology(str, Enum):
    """Body-level topology: solid, open shell, or loose faces."""

    SOLID = "solid"
    OPEN_SHELL = "open shell"
    FACE = "face"
    UNKNOWN = "unknown"


class BodyType(str, Enum):
    """OCC shape type for part metadata (Solid, Shell, Face, …)."""

    SOLID = "Solid"
    SHELL = "Shell"
    FACE = "Face"
    WIRE = "Wire"
    COMPOUND = "Compound"
    UNKNOWN = "Unknown"


class WatertightStatus(str, Enum):
    """Whether a part is watertight (closed solid)."""

    YES = "Yes"
    NO = "No"


class SurfaceType(str, Enum):
    """Surface type for B-Rep faces."""

    PLANE = "Plane"
    CYLINDER = "Cylinder"
    CONE = "Cone"
    SPHERE = "Sphere"
    TORUS = "Torus"
    BEZIER = "Bezier"
    BSPLINE = "BSpline"
    REVOLUTION = "Revolution"
    EXTRUSION = "Extrusion"
    OFFSET = "Offset"
    OTHER = "Other"


class FaceExtractResult(StrictBaseModel):
    """Typed result of face property extraction from OCC."""

    surface_type: SurfaceType = Field(default=SurfaceType.OTHER)
    area: float | None = Field(default=None)
    radius: float | None = Field(default=None)
    centroid: Point3 | None = Field(default=None)
    plane_normal: Point3 | None = Field(default=None)
    axis: Point3 | None = Field(default=None)
    centerline: tuple[Point3, Point3] | None = Field(default=None)
    cone_half_angle_rad: float | None = Field(default=None)
    minor_radius: float | None = Field(default=None)


class EdgeExtractResult(StrictBaseModel):
    """Typed result of edge property extraction from OCC."""

    curve_type: CurveType = Field(default=CurveType.UNKNOWN)
    length: float | None = Field(default=None)
    radius: float | None = Field(default=None)
    mid_point: Point3 | None = Field(default=None)
    circle_center: Point3 | None = Field(default=None)
    circle_normal: Point3 | None = Field(default=None)
    direction: Point3 | None = Field(default=None)


class Vertex(StrictBaseModel):
    occ_index: int = Field(..., description="OCC exploration index")
    position: Point3 = Field(..., description="3D coordinates of the B-Rep vertex")


class Edge(StrictBaseModel):
    occ_index: int = Field(..., description="OCC exploration index")
    polyline: list[Point3] = Field(
        default_factory=list,
        description="Discretized edge curve as ordered 3D points",
    )
    curve_type: CurveType = Field(default=CurveType.UNKNOWN, description="Curve type")
    length: float | None = Field(default=None, description="Arc length in model units (mm)")

    # analytic data
    radius: float | None = Field(default=None, description="Radius for circular/elliptical edges")
    mid_point: Point3 | None = Field(default=None, description="Parametric midpoint in part-local space")
    circle_center: Point3 | None = Field(default=None, description="Center of circle/ellipse; only for circular edges")
    circle_normal: Point3 | None = Field(default=None, description="Plane normal; only for circular edges")
    direction: Point3 | None = Field(default=None, description="Direction vector; only for linear edges")
    adjacent_face_indices: list[int] = Field(
        default_factory=list,
        description=(
            "Indices of incident faces in BRepModel.faces (can include duplicates; "
            "duplicate same-face entries indicate periodic seam usage in kernels)."
        ),
    )


class Face(StrictBaseModel):
    occ_index: int = Field(..., description="OCC exploration index for extraction alignment")
    surface_type: SurfaceType = Field(default=SurfaceType.OTHER, description="Surface type")
    area: float | None = Field(default=None, description="Surface area in model units² (mm²)")

    # analytic data
    radius: float | None = Field(default=None, description="Radius for cylindrical/spherical/conical faces")
    centroid: Point3 | None = Field(
        default=None,
        description=(
            "Face POI anchor in part-local space: UV-midpoint (surface centre) "
            "for planar faces, surface centre of mass for curved faces."
        ),
    )
    plane_normal: Point3 | None = Field(default=None, description="Normal; only for planar faces")
    axis: Point3 | None = Field(
        default=None,
        description="Axis direction; populated for cylindrical and conical faces",
    )
    centerline: tuple[Point3, Point3] | None = Field(
        default=None,
        description="(point, direction) centerline; populated for cylindrical and conical faces",
    )
    cone_half_angle_rad: float | None = Field(
        default=None,
        description="Semi-angle in radians; only for conical faces",
    )
    minor_radius: float | None = Field(
        default=None,
        description=(
            "Minor (tube) radius in mm; only for toroidal faces. "
            "``radius`` holds the major radius in that case."
        ),
    )


class BRepModel(StrictBaseModel):
    """B-Rep topology: faces, edges, vertices.."""

    faces: list[Face] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    vertices: list[Vertex] = Field(default_factory=list)
