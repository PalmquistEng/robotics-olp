"""Visual properties: color and transparency for surface rendering."""

from __future__ import annotations

from pydantic import Field

from robotics_olp.core_types import ColorRGBA
from robotics_olp.domain.model.base import StrictBaseModel


class VisualProperties(StrictBaseModel):
    """Default or override visual properties for a part surface."""

    color: ColorRGBA = Field(default=(0.35, 0.55, 0.88, 1.0), description="RGBA 0–1")
    transparency: float = Field(default=0.0, ge=0.0, le=1.0)
