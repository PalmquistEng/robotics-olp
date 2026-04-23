"""Unit tests for :func:`axes_are_coaxial`.

Covers the coaxial guard that sits between the type-based
:func:`measurement_compat.classify_pair` and the axis-to-axis commit
path. The three axes of interest:

* **Coaxial** — parallel directions, axes coincident. Rejected.
* **Parallel offset** — parallel directions, finite perpendicular gap.
  Committable (real distance).
* **Intersecting** — non-parallel directions that meet at a point.
  Committable as ``0 mm`` so users can document cross-drilled bores.

Kept as pure :class:`FaceSurfaceInfo` fixtures so the guard can be
exercised without a live viewer / controller.
"""

from __future__ import annotations

from robotics_olp.domain.model.brep_model import SurfaceType
from robotics_olp.ui.controllers.measurement_face_anchors import (
    axes_are_coaxial,
)
from robotics_olp.ui.widgets.measurement_panel_state import FaceSurfaceInfo


def _cyl(
    point: tuple[float, float, float],
    direction: tuple[float, float, float],
    *,
    radius_mm: float = 5.0,
) -> FaceSurfaceInfo:
    """Minimal cylindrical ``FaceSurfaceInfo`` for the guard under test."""
    return FaceSurfaceInfo(
        surface_type=SurfaceType.CYLINDER,
        radius_mm=radius_mm,
        axis_point=point,
        axis_dir=direction,
    )


class TestAxesAreCoaxial:
    """Cases where the guard should / shouldn't reject."""

    def test_same_axis_rejected(self) -> None:
        # Two cylinders sharing the Z axis through the origin.
        f1 = _cyl((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        f2 = _cyl((0.0, 0.0, 50.0), (0.0, 0.0, 1.0))
        assert axes_are_coaxial(f1, f2)

    def test_same_axis_antiparallel_rejected(self) -> None:
        # Flipped direction still lies on the same infinite line.
        f1 = _cyl((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        f2 = _cyl((0.0, 0.0, 50.0), (0.0, 0.0, -1.0))
        assert axes_are_coaxial(f1, f2)

    def test_parallel_but_offset_allowed(self) -> None:
        # Two parallel Z-axes separated by 10 mm along X — a real gap.
        f1 = _cyl((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        f2 = _cyl((10.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        assert not axes_are_coaxial(f1, f2)

    def test_intersecting_axes_allowed(self) -> None:
        # Perpendicular axes crossing at the origin — shortest
        # distance is 0 but they are *not* parallel.
        f1 = _cyl((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        f2 = _cyl((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        assert not axes_are_coaxial(f1, f2)

    def test_sub_tolerance_offset_rejected(self) -> None:
        # Offset well below the 1e-6 mm gap tolerance → still coaxial.
        f1 = _cyl((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        f2 = _cyl((1e-9, 0.0, 0.0), (0.0, 0.0, 1.0))
        assert axes_are_coaxial(f1, f2)

    def test_above_tolerance_offset_allowed(self) -> None:
        # 1 micron offset is clearly above the 1e-6 mm gap tolerance.
        f1 = _cyl((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        f2 = _cyl((1e-3, 0.0, 0.0), (0.0, 0.0, 1.0))
        assert not axes_are_coaxial(f1, f2)

    def test_non_axis_face_returns_false(self) -> None:
        # Planar faces don't expose an axis; caller filters to
        # AXIS_AXIS combos first, but the guard stays robust.
        planar = FaceSurfaceInfo(
            surface_type=SurfaceType.PLANE,
            plane_normal=(0.0, 0.0, 1.0),
        )
        cyl = _cyl((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        assert not axes_are_coaxial(planar, cyl)
        assert not axes_are_coaxial(cyl, planar)

    def test_none_inputs_return_false(self) -> None:
        cyl = _cyl((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        assert not axes_are_coaxial(None, cyl)
        assert not axes_are_coaxial(cyl, None)
        assert not axes_are_coaxial(None, None)
