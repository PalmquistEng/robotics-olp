"""
CAD-style layered domain model.

Layers (do not merge):
  - Product structure: Assembly, ComponentInstance, PartDefinition
  - Shape: BRepModel (Face, Edge, Vertex with stable IDs)
  - Visual: MeshRepresentation (tessellation + face_triangle_ranges mapping)
"""

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.domain.model.brep_model import BRepModel, Edge, Face, Vertex
from robotics_olp.domain.model.mesh_model import FaceTriangleRange, MeshRepresentation
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.model.visual import Color, VisualProperties

__all__ = [
    "Assembly",
    "ComponentInstance",
    "PartDefinition",
    "BRepModel",
    "Face",
    "Edge",
    "Vertex",
    "MeshRepresentation",
    "FaceTriangleRange",
    "VisualProperties",
    "Color",
    "StrictBaseModel",
]
