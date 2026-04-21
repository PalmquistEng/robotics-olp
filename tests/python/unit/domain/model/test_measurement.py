"""Unit tests for the ``Measurement`` / ``MeasurementValue`` domain models.

Exercise the invariants the rest of the system relies on:

* Building a 2-anchor DISTANCE measurement leaves ``ref3`` at ``None``.
* Building a 3-anchor ANGLE measurement carries ``ref1`` / ``ref2`` /
  ``ref3`` side by side and a tuple of values.
* The model is frozen (instances are immutable) and every instance has
  a unique ``id`` defaulted from :func:`uuid4`.
* A measurement can carry multiple values (min/max, center-to-center…)
  via the ``values`` tuple.
"""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from robotics_olp.domain.model.measurement import (
    Measurement,
    MeasurementMethod,
    MeasurementType,
    MeasurementUnit,
    MeasurementValue,
)
from robotics_olp.domain.model.selection import PickMode, PickResult


def _vertex_pick(instance_id: UUID, vertex_index: int) -> PickResult:
    return PickResult(
        mode=PickMode.VERTEX,
        instance_id=instance_id,
        vertex_index=vertex_index,
    )


class TestMeasurementValue:
    """``MeasurementValue`` is a tagged (type, value, unit, method) record."""

    def test_build_distance_value(self):
        v = MeasurementValue(
            type=MeasurementType.DISTANCE,
            value=12.5,
            unit=MeasurementUnit.MM,
            method=MeasurementMethod.FREE,
        )
        assert v.type is MeasurementType.DISTANCE
        assert v.value == 12.5
        assert v.unit is MeasurementUnit.MM
        assert v.method is MeasurementMethod.FREE

    def test_method_is_optional(self):
        v = MeasurementValue(
            type=MeasurementType.LENGTH,
            value=1.0,
            unit=MeasurementUnit.MM,
        )
        assert v.method is None

    def test_missing_required_field_rejected(self):
        with pytest.raises(ValidationError):
            MeasurementValue(  # type: ignore[call-arg]
                value=1.0, unit=MeasurementUnit.MM,
            )

    def test_wrong_type_for_field_rejected(self):
        # Strict mode rejects implicit coercion (e.g. passing a string
        # where ``float`` is expected).
        with pytest.raises(ValidationError):
            MeasurementValue(
                type=MeasurementType.DISTANCE,
                value="nope",  # type: ignore[arg-type]
                unit=MeasurementUnit.MM,
            )


class TestMeasurementDistance:
    """Two-anchor DISTANCE measurements."""

    def test_build_distance_with_two_refs(self):
        inst = uuid4()
        m = Measurement(
            ref1=_vertex_pick(inst, 0),
            ref2=_vertex_pick(inst, 1),
            values=(
                MeasurementValue(
                    type=MeasurementType.DISTANCE,
                    value=5.0,
                    unit=MeasurementUnit.MM,
                    method=MeasurementMethod.FREE,
                ),
            ),
        )
        assert m.ref1.vertex_index == 0
        assert m.ref2 is not None
        assert m.ref2.vertex_index == 1
        assert m.ref3 is None
        assert len(m.values) == 1
        assert m.values[0].value == 5.0

    def test_default_id_is_unique_uuid(self):
        inst = uuid4()
        m1 = Measurement(ref1=_vertex_pick(inst, 0))
        m2 = Measurement(ref1=_vertex_pick(inst, 0))
        assert isinstance(m1.id, UUID)
        assert isinstance(m2.id, UUID)
        assert m1.id != m2.id


class TestMeasurementAngle:
    """Three-anchor ANGLE measurements."""

    def test_build_angle_with_three_refs(self):
        inst = uuid4()
        m = Measurement(
            ref1=_vertex_pick(inst, 0),
            ref2=_vertex_pick(inst, 1),   # apex
            ref3=_vertex_pick(inst, 2),
            values=(
                MeasurementValue(
                    type=MeasurementType.ANGLE,
                    value=1.5708,
                    unit=MeasurementUnit.RAD,
                    method=MeasurementMethod.MIN,
                ),
                MeasurementValue(
                    type=MeasurementType.ANGLE,
                    value=4.7124,
                    unit=MeasurementUnit.RAD,
                    method=MeasurementMethod.MAX,
                ),
            ),
        )
        assert m.ref3 is not None
        assert m.ref3.vertex_index == 2
        methods = {v.method for v in m.values}
        assert methods == {MeasurementMethod.MIN, MeasurementMethod.MAX}

    def test_values_are_tuple_not_list(self):
        # ``values`` is declared as ``tuple[MeasurementValue, ...]`` so
        # downstream consumers can rely on immutability and hashability.
        m = Measurement(
            ref1=_vertex_pick(uuid4(), 0),
            values=(
                MeasurementValue(
                    type=MeasurementType.LENGTH,
                    value=2.0,
                    unit=MeasurementUnit.MM,
                ),
            ),
        )
        assert isinstance(m.values, tuple)


class TestMeasurementImmutability:
    """``Measurement`` is frozen — reassigning fields must raise."""

    def test_assignment_rejected(self):
        m = Measurement(ref1=_vertex_pick(uuid4(), 0))
        with pytest.raises(ValidationError):
            m.values = (  # type: ignore[misc]
                MeasurementValue(
                    type=MeasurementType.LENGTH,
                    value=1.0,
                    unit=MeasurementUnit.MM,
                ),
            )

    def test_id_cannot_be_reassigned(self):
        m = Measurement(ref1=_vertex_pick(uuid4(), 0))
        with pytest.raises(ValidationError):
            m.id = uuid4()  # type: ignore[misc]


class TestMeasurementRequiredFields:
    """``ref1`` is required; the rest default sensibly."""

    def test_missing_ref1_rejected(self):
        with pytest.raises(ValidationError):
            Measurement()  # type: ignore[call-arg]

    def test_default_values_empty_tuple(self):
        m = Measurement(ref1=_vertex_pick(uuid4(), 0))
        assert m.values == ()
        assert m.ref2 is None
        assert m.ref3 is None
