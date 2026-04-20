"""Viewport-neutral drawing recipe for a completed :class:`~robotics_olp.domain.model.measurement.Measurement`.

Built from resolved world geometry (not stored on ``Measurement`` itself). The OCC viewer
(or another renderer) maps these primitives to AIS / GPU.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union
from uuid import UUID

from pydantic import ConfigDict, Field

from robotics_olp.core_types import Point3, Vector3
from robotics_olp.domain.model.base import StrictBaseModel


class DimWorldLine(StrictBaseModel):
    """Finite segment in world space (millimetres)."""

    model_config = ConfigDict(frozen=True)

    start: Point3
    end: Point3


class DimWorldArc(StrictBaseModel):
    """Circular arc in the plane defined by *center*, unit *normal*, and radius.

    *start_angle* / *end_angle* are radians in the plane’s polar parameterization
    (implementation-defined but consistent within the app).
    """

    model_config = ConfigDict(frozen=True)

    center: Point3
    normal: Vector3
    radius: float
    start_angle: float
    end_angle: float


class DimWorldText(StrictBaseModel):
    """Label drawn near *anchor* (screen offset is viewer-specific)."""

    model_config = ConfigDict(frozen=True)

    anchor: Point3
    text: str


class DistanceMeasurementDisplay(StrictBaseModel):
    """Dimension line between two points and label (e.g. label at segment midpoint)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["distance"] = "distance"
    connector: DimWorldLine
    label: DimWorldText


class DiameterMeasurementDisplay(StrictBaseModel):
    """Chord through center (or silhouette); same structure as distance, distinct *kind*."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["diameter"] = "diameter"
    connector: DimWorldLine
    label: DimWorldText


class LengthMeasurementDisplay(StrictBaseModel):
    """Extent along a path (e.g. sampled edge in world space)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["length"] = "length"
    polyline: tuple[Point3, ...] = Field(min_length=2)
    label: DimWorldText


class AngleMeasurementDisplay(StrictBaseModel):
    """Two rays from the vertex, arc between them, and label (e.g. at arc midpoint)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["angle"] = "angle"
    ray1: DimWorldLine
    ray2: DimWorldLine
    arc: DimWorldArc
    label: DimWorldText


class RadiusMeasurementDisplay(StrictBaseModel):
    """Center (for a screen-plane cross or dot), radial segment to the rim, and label."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["radius"] = "radius"
    center: Point3
    radial: DimWorldLine
    label: DimWorldText
    draw_center_cross: bool = True


MeasurementDisplayGeometry = Annotated[
    Union[
        DistanceMeasurementDisplay,
        DiameterMeasurementDisplay,
        LengthMeasurementDisplay,
        AngleMeasurementDisplay,
        RadiusMeasurementDisplay,
    ],
    Field(discriminator="kind"),
]
"""Tagged union: use ``kind`` to branch when building AIS."""


class MeasurementViewportSpec(StrictBaseModel):
    """Pairs a measurement id with geometry for caching or persistence of draw data."""

    model_config = ConfigDict(frozen=True)

    measurement_id: UUID
    display: MeasurementDisplayGeometry
