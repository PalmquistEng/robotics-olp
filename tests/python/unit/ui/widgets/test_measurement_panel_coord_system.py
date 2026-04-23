"""Regression tests for the Measurement panel's Coordinate System dropdown.

PySide6 round-trips ``str``-based enums through ``QVariant`` as plain
strings, which previously caused the panel's ``coord_system_changed``
signal to emit a raw ``str`` instead of a
:class:`MeasurementCoordinateSystem` member. Downstream ``isinstance``
checks then rejected the signal, leaving the per-measurement CS stamp
untouched — so switching to "Local" produced no recalculation and
subsequent projection changes "reverted" to World.

The tests guard both ends of that round-trip:

* the signal carries a real enum member (not a bare string);
* programmatically pushing a ``MeasurementCoordinateSystem`` value
  via ``set_state`` syncs the dropdown without re-emitting.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from robotics_olp.domain.model.measurement import (  # noqa: E402
    MeasurementCoordinateSystem,
)
from robotics_olp.ui.widgets.measurement_panel import MeasurementPanel  # noqa: E402
from robotics_olp.ui.widgets.measurement_panel_state import (  # noqa: E402
    MeasurementPanelState,
)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    return app


def test_dropdown_emits_enum_member_not_plain_str(qapp: QApplication) -> None:
    """User-driven dropdown change must emit ``MeasurementCoordinateSystem``.

    Without the enum coercion in ``_on_coord_system_changed``, Qt would
    unwrap the ``str``-based enum stored as item data and emit the raw
    string ``'local'``. The controller's ``isinstance`` guard would
    then drop the signal silently.
    """
    panel = MeasurementPanel()
    received: list[object] = []
    panel.coord_system_changed.connect(received.append)

    idx = panel._coord_system_combo.findData(MeasurementCoordinateSystem.LOCAL)
    assert idx >= 0, "Local option must be present in the dropdown"
    panel._coord_system_combo.setCurrentIndex(idx)

    assert len(received) == 1, "dropdown change emits exactly one signal"
    cs = received[0]
    assert isinstance(cs, MeasurementCoordinateSystem)
    assert cs is MeasurementCoordinateSystem.LOCAL


def test_set_state_syncs_dropdown_without_reemitting(qapp: QApplication) -> None:
    """``set_state(coord_system=LOCAL)`` syncs the dropdown silently."""
    panel = MeasurementPanel()
    received: list[object] = []
    panel.coord_system_changed.connect(received.append)

    panel.set_state(
        MeasurementPanelState(
            coord_system=MeasurementCoordinateSystem.LOCAL,
        ),
    )

    assert received == [], "programmatic set_state must not re-emit"
    idx = panel._coord_system_combo.currentIndex()
    assert panel._coord_system_combo.itemData(idx) == (
        MeasurementCoordinateSystem.LOCAL
    )


def test_dropdown_default_is_world(qapp: QApplication) -> None:
    """A freshly-built panel starts on the World entry."""
    panel = MeasurementPanel()
    idx = panel._coord_system_combo.currentIndex()
    assert panel._coord_system_combo.itemData(idx) == (
        MeasurementCoordinateSystem.WORLD
    )
