"""
Material definition: physical properties for mass, rendering, and BOM.

Material is domain data — not tied to rendering.  It drives:
  - Mass computation (density * volume)
  - Optional color override (material.color takes precedence over STEP color)
  - Future: mechanical properties, cost, thermal data
"""

from __future__ import annotations

from typing import Annotated
from uuid import uuid4

from pydantic import BeforeValidator, Field, UUID4

from robotics_olp.core_types import ColorRGBA
from robotics_olp.domain.model.base import StrictBaseModel


def _coerce_color(v: ColorRGBA | list[float] | None) -> ColorRGBA | None:
    """Convert JSON list to tuple for ColorRGBA; Pydantic strict mode does not coerce list→tuple."""
    if v is None:
        return None
    if isinstance(v, list):
        return tuple(v)  # type: ignore[return-value]
    return v


class MaterialJsonEntry(StrictBaseModel):
    """Typed structure for material JSON entries."""

    category: str = Field(default="Uncategorized")
    density: float = Field(..., gt=0)
    color: Annotated[ColorRGBA | None, BeforeValidator(_coerce_color)] = Field(default=None)
    metallic: float = Field(default=0.0, ge=0.0, le=1.0)
    roughness: float = Field(default=0.5, ge=0.0, le=1.0)


class Material(StrictBaseModel):
    """A physical material with density, PBR properties, and optional visual color.

    ``density`` is in kg/m³ (SI).  ``color`` is an optional RGBA override;
    when set it takes precedence over STEP face colors in the renderer.
    ``metallic`` and ``roughness`` drive the PBR shader.
    """

    id: UUID4 = Field(default_factory=uuid4)
    name: str = Field(..., description="Human-readable name, e.g. 'Stainless Steel 304'")
    category: str = Field(default="Uncategorized", description="Material category, e.g. 'Metals', 'Plastics'")
    density: float = Field(..., gt=0, description="Mass density in kg/m³")
    color: ColorRGBA | None = Field(
        default=None,
        description="Optional RGBA visual override; None = keep STEP colors",
    )
    metallic: float = Field(default=0.0, ge=0.0, le=1.0, description="0 = dielectric, 1 = metal")
    roughness: float = Field(default=0.5, ge=0.0, le=1.0, description="0 = mirror, 1 = fully rough")
