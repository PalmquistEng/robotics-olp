"""
Product structure: assembly tree with instances and transforms.

Assemblies contain instances; instances reference PartDefinition; transform lives on instance.
"""

from __future__ import annotations

from collections.abc import Sequence
from uuid import uuid4

import numpy as np
from pydantic import Field, field_serializer, field_validator, UUID4

from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.domain.model.file_metadata import FileMetadata, ModelSummary
from robotics_olp.domain.model.material import Material
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.core_types import ColorRGBA
from robotics_olp.domain.model.visual import VisualOverride, VisualProperties

# Row-major 4x4 transform matrix (identity = no transform)
Transform4x4 = np.ndarray  # shape (4, 4), dtype float64


def identity_4x4() -> np.ndarray:
    """Identity 4x4 matrix."""
    return np.eye(4, dtype=np.float64)


class ComponentInstance(StrictBaseModel):
    """
    Instance of a part in an assembly: reference to definition + transform + overrides.

    Transform is applied by the rendering engine; never baked into definition geometry.
    """

    id: UUID4 = Field(default_factory=uuid4, description="App-level identity")
    name: str | None = Field(default=None, description="Instance name from STEP occurrence label")
    part: PartDefinition = Field(description="Reference to part definition (shared across instances)")
    transform: np.ndarray = Field(
        default_factory=identity_4x4,
        description="4x4 world/local transform (row-major); applied at render time",
    )
    color_override: ColorRGBA | None = Field(
        default=None,
        description="Override part default color; None = use part.visual.color",
    )
    material_override: Material | None = Field(
        default=None,
        description="Override material at instance level; None = inherit from parent assembly or part",
    )
    visual_override: VisualOverride | None = Field(
        default=None,
        description="Optional transparency override (e.g. Make Transparent); edges stay opaque.",
    )
    visible: bool = Field(default=True)

    @field_validator("transform", mode="before")
    @classmethod
    def _coerce_transform(cls, v: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        if isinstance(v, np.ndarray):
            return v if v.shape == (4, 4) else np.array(v, dtype=np.float64).reshape(4, 4)
        return np.array(v, dtype=np.float64).reshape(4, 4)

    @field_serializer("transform")
    def _serialize_transform(self, v: np.ndarray) -> list[list[float]]:
        return v.tolist()

    def effective_visual(self) -> VisualProperties:
        """Instance overrides definition. Color override takes precedence."""
        base = self.part.visual
        if self.color_override is not None:
            return VisualProperties(
                color=self.color_override,
                transparency=base.transparency,
            )
        return base


class Assembly(StrictBaseModel):
    """
    Hierarchical assembly: tree of ComponentInstances and nested Assemblies.
    """

    id: UUID4 = Field(default_factory=uuid4, description="App-level identity")
    name: str | None = Field(default=None, description="Assembly name from STEP product definition label")
    nodes: list[ComponentInstance | Assembly] = Field(
        default_factory=list,
        description="Instances and sub-assemblies",
    )
    material_override: Material | None = Field(
        default=None,
        description="Override material for all children; None = no override at this level",
    )
    file_metadata: FileMetadata | None = Field(
        default=None,
        description="File header metadata (STEP only); set on root assembly",
    )
    model_summary: ModelSummary | None = Field(
        default=None,
        description="Aggregate counts (assemblies, parts, instances, faces, edges, vertices)",
    )
    visual_override: VisualOverride | None = Field(
        default=None,
        description="Optional transparency override applied to all instances in this assembly.",
    )
