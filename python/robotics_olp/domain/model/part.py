"""
Part definition: B-Rep + mesh representation + default visual.

One definition, many instances (ComponentInstance). Transforms live on instances.
"""

from __future__ import annotations

from uuid import uuid4

from pydantic import Field, UUID4

from robotics_olp.core_types import ColorRGBA
from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.domain.model.brep_model import BRepModel, BodyTopology, BodyType, WatertightStatus
from robotics_olp.domain.model.material import Material
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.domain.model.visual import VisualProperties


class PartMetadata(StrictBaseModel):
    """Typed metadata for a part (body type, watertight, name, topology)."""

    body_type: BodyType | None = Field(default=None, description="Solid, Shell, Face, …")
    watertight: WatertightStatus | None = Field(default=None, description="Yes or No")
    name: str | None = Field(default=None, description="Part name")
    topology: BodyTopology | None = Field(default=None, description="solid, open shell, face")


class PartDefinition(StrictBaseModel):
    """
    Unique part: shape (B-Rep) + tessellation (mesh) + default visual + optional per-face colors.

    Multiple ComponentInstances can reference the same PartDefinition.
    face_colors[i] corresponds to BRepModel.faces[i]:
      - None list  → no per-face colors exist for this part
      - None entry → fallback to visual.color for that face
    """

    id: UUID4 = Field(default_factory=uuid4, description="App-level identity")
    brep: BRepModel = Field(default_factory=BRepModel, description="B-Rep topology (stable face/edge/vertex IDs)")
    mesh: MeshRepresentation = Field(
        default_factory=MeshRepresentation,
        description="Tessellation with face_triangle_ranges mapping",
    )
    visual: VisualProperties = Field(
        default_factory=VisualProperties,
        description="Default color, transparency, visibility",
    )
    face_colors: list[ColorRGBA | None] | None = Field(
        default=None,
        description="Per-face RGBA colors aligned with BRepModel.faces; None = no per-face data",
    )
    material: Material | None = Field(
        default=None,
        description="Default material for this part (overridable at instance/assembly level)",
    )
    volume_m3: float | None = Field(
        default=None,
        description="Part volume in m³, computed once from OCC at build time",
    )
    metadata: PartMetadata = Field(default_factory=PartMetadata, description="Body type, watertight, name, topology")
