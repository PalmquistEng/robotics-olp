"""Visual properties: color, transparency, visibility. Attach at PartDefinition and ComponentInstance (instance overrides)."""

from __future__ import annotations

from pydantic import Field

from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.core_types import ColorRGBA

Color = ColorRGBA
"""Backward-compatible alias."""


class VisualProperties(StrictBaseModel):
    """Default or override visual properties."""

    color: ColorRGBA = Field(default=(0.35, 0.55, 0.88, 1.0), description="RGBA 0–1")
    transparency: float = Field(default=0.0, ge=0.0, le=1.0)
    visible: bool = Field(default=True)
