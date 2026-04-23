"""Completed geometric measurements: viewport anchors and computed value."""

from __future__ import annotations

from enum import Enum
from uuid import UUID, uuid4

from pydantic import ConfigDict, Field

from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.domain.model.selection import PickResult


class MeasurementType(str, Enum):
    """Measurement discriminator (extend as features are added)."""

    DISTANCE = "distance"  # separation between two points / features
    RADIUS = "radius"
    DIAMETER = "diameter"
    ANGLE = "angle"
    LENGTH = "length"  # extent along one object (e.g. edge length)


class MeasurementMethod(str, Enum):
    FREE = "free"                # direct 3D distance between the two anchors (p1 -> p2)
    MIN = "min"                  # closest distance
    MAX = "max"                  # farthest distance
    CENTER_TO_CENTER = "c2c"
    PROJECTED_X = "projected_x"
    PROJECTED_Y = "projected_y"
    PROJECTED_Z = "projected_z"
    ALONG_VECTOR = "along_vector"


class MeasurementCoordinateSystem(str, Enum):
    """Display coordinate system for a measurement's readouts / annotation.

    Measurement geometry is always stored and computed in world
    coordinates; this enum is a pure *display* choice that determines
    which frame the panel, tree, and annotation text present:

    * ``WORLD`` (default) — anchor coordinates, projected distances
      (X/Y/Z) and axis labels are expressed in the assembly/world frame.
    * ``LOCAL`` — the same values are transformed / projected using the
      local frame of the first anchor's ``ComponentInstance`` (its
      world placement). World anchors are never mutated; only the
      *presented* numbers and the 3D dimension-line direction change.
    """

    WORLD = "world"
    LOCAL = "local"


class MeasurementUnit(str, Enum):
    """Unit for ``Measurement.value`` (linear or angular, depending on ``type``)."""

    MM = "mm"
    UM = "um"
    M = "m"
    CM = "cm"
    IN = "in"
    DEG = "deg"
    RAD = "rad"


class MeasurementValue(StrictBaseModel):
    type: MeasurementType
    value: float
    unit: MeasurementUnit
    method: MeasurementMethod | None = None


class Measurement(StrictBaseModel):
    """A stored measurement from one to three ``PickResult`` anchors.

    Cached dimension lines, label layout, or native graphics belong outside this model
    (e.g. viewer state or a service keyed by ``id``) so the domain stays serializable and UI-agnostic.
    """

    model_config = ConfigDict(frozen=True)
    id: UUID = Field(default_factory=uuid4)
    ref1: PickResult
    ref2: PickResult | None = Field(
        default=None,
        description="Second anchor when needed; ``None`` for single-reference measurements.",
    )
    ref3: PickResult | None = Field(
        default=None,
        description="Third anchor when needed (e.g. angle vertex); otherwise ``None``.",
    )
    values: tuple[MeasurementValue, ...] = ()
