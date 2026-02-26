"""
CAD-style layered domain model.

Layers (do not merge):
  - Product structure: Assembly, ComponentInstance, PartDefinition
  - Shape: BRepModel (Face, Edge, Vertex with stable IDs)
  - Visual: MeshRepresentation (tessellation + face_triangle_ranges mapping)
  - Material: Material (density, color, future mechanical properties)
"""

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.file_metadata import FileMetadata, ModelSummary
from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.domain.model.brep_model import BRepModel, BodyTopology, CurveType, Edge, Face, SurfaceType, Vertex
from robotics_olp.domain.model.material import Material
from robotics_olp.domain.model.mesh_model import FaceTriangleRange, MeshRepresentation
from robotics_olp.domain.model.part import PartDefinition, PartMetadata
from robotics_olp.domain.model.poi import (
    EdgePOIData,
    FacePOIData,
    POIGeometryCache,
    POIGeometryData,
    POIEntry,
    POITopologyType,
    POIType,
    VertexPOIData,
)
from robotics_olp.domain.model.selection import PickMode, PickResult, SelectionScope
from robotics_olp.domain.model.visual import VisualOverride, VisualProperties

__all__ = [
    "Assembly",
    "ComponentInstance",
    "EdgePOIData",
    "FacePOIData",
    "FileMetadata",
    "ModelSummary",
    "PartDefinition",
    "PartMetadata",
    "Material",
    "PickMode",
    "PickResult",
    "POIGeometryCache",
    "POIGeometryData",
    "POIEntry",
    "POITopologyType",
    "POIType",
    "SelectionScope",
    "BodyTopology",
    "BRepModel",
    "CurveType",
    "Edge",
    "Face",
    "SurfaceType",
    "Vertex",
    "MeshRepresentation",
    "FaceTriangleRange",
    "VertexPOIData",
    "VisualOverride",
    "VisualProperties",
    "StrictBaseModel",
]
