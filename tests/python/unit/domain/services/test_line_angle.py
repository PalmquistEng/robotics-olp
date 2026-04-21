"""Unit tests for the line / 3-point angle domain service.

Covers both entry points of :mod:`robotics_olp.domain.services.line_angle`:

* ``line_angle_info`` — angle between two straight edges (intersecting and
  skew), pick orientation, and the parallel-lines rejection path.
* ``three_point_angle_info`` — angle at an apex defined by two rays to the
  outer picks, including the collinear / coincident rejection paths.

All tests run without OCC: edges are synthetic ``Edge`` pydantic models
with a LINE ``curve_type`` and a 2-point polyline (which matches how the
real UI tessellates straight edges end-to-end).
"""

from __future__ import annotations

import math

import numpy as np

from robotics_olp.domain.model.brep_model import CurveType, Edge
from robotics_olp.domain.services.line_angle import (
    LineAngleInfo,
    line_angle_info,
    three_point_angle_info,
)

_EPS = 1e-9


def _line_edge(p0: tuple[float, float, float],
               p1: tuple[float, float, float]) -> Edge:
    """Synthetic LINE edge whose polyline is exactly ``[p0, p1]``."""
    return Edge(
        occ_index=0,
        polyline=[p0, p1],
        curve_type=CurveType.LINE,
    )


def _approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def _vec_approx(v: tuple[float, float, float],
                w: tuple[float, float, float],
                tol: float = 1e-9) -> bool:
    return all(_approx(float(v[i]), float(w[i]), tol) for i in range(3))


class TestLineAngleInfoIntersecting:
    """Two straight lines meeting at a point (apex resolves exactly)."""

    def test_perpendicular_lines_at_origin(self):
        e1 = _line_edge((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        e2 = _line_edge((0.0, -1.0, 0.0), (0.0, 1.0, 0.0))
        info = line_angle_info(
            e1, None, (1.0, 0.0, 0.0),
            e2, None, (0.0, 1.0, 0.0),
        )
        assert info is not None
        assert isinstance(info, LineAngleInfo)
        assert _vec_approx(info.apex, (0.0, 0.0, 0.0))
        # foot1 / foot2 coincide with apex for intersecting lines
        assert _vec_approx(info.foot1, (0.0, 0.0, 0.0))
        assert _vec_approx(info.foot2, (0.0, 0.0, 0.0))
        # dir1, dir2 oriented toward the respective picks
        assert _vec_approx(info.dir1, (1.0, 0.0, 0.0))
        assert _vec_approx(info.dir2, (0.0, 1.0, 0.0))
        assert _approx(info.angle_min_rad, math.pi / 2.0)
        assert _approx(info.angle_max_rad, 3.0 * math.pi / 2.0)

    def test_min_plus_max_equals_full_turn(self):
        e1 = _line_edge((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        # 60° above X in XY-plane
        e2 = _line_edge(
            (0.0, 0.0, 0.0), (math.cos(math.radians(60.0)),
                              math.sin(math.radians(60.0)), 0.0),
        )
        info = line_angle_info(
            e1, None, (1.0, 0.0, 0.0),
            e2, None, (math.cos(math.radians(60.0)),
                       math.sin(math.radians(60.0)), 0.0),
        )
        assert info is not None
        assert _approx(
            info.angle_min_rad + info.angle_max_rad, 2.0 * math.pi, tol=1e-9,
        )
        assert _approx(info.angle_min_rad, math.radians(60.0))
        assert _approx(info.angle_max_rad, 2.0 * math.pi - math.radians(60.0))

    def test_pick_hint_flips_direction_orientation(self):
        # Line 1 goes +X; the "correct" dir1 when picking at -X should be -X
        # (pointing FROM apex TOWARD the pick).
        e1 = _line_edge((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        e2 = _line_edge((0.0, -1.0, 0.0), (0.0, 1.0, 0.0))
        info = line_angle_info(
            e1, None, (-1.0, 0.0, 0.0),      # pick on −X side
            e2, None, (0.0, -1.0, 0.0),      # pick on −Y side
        )
        assert info is not None
        assert _vec_approx(info.apex, (0.0, 0.0, 0.0))
        assert _vec_approx(info.dir1, (-1.0, 0.0, 0.0))
        assert _vec_approx(info.dir2, (0.0, -1.0, 0.0))
        # Min angle is still the 90° short-way between the picks.
        assert _approx(info.angle_min_rad, math.pi / 2.0)

    def test_apex_at_non_origin(self):
        # X-axis shifted up to y=2 crosses Y-axis shifted right to x=3
        # at (3, 2, 0).
        e1 = _line_edge((0.0, 2.0, 0.0), (6.0, 2.0, 0.0))
        e2 = _line_edge((3.0, -1.0, 0.0), (3.0, 5.0, 0.0))
        info = line_angle_info(
            e1, None, (6.0, 2.0, 0.0),
            e2, None, (3.0, 5.0, 0.0),
        )
        assert info is not None
        assert _vec_approx(info.apex, (3.0, 2.0, 0.0), tol=1e-9)


class TestLineAngleInfoSkew:
    """Skew lines: apex is the midpoint of the common perpendicular."""

    def test_perpendicular_skew_lines_z_offset(self):
        # X-axis at z=0 and Y-axis at z=1 are perpendicular and skew.
        e1 = _line_edge((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        e2 = _line_edge((0.0, -1.0, 1.0), (0.0, 1.0, 1.0))
        info = line_angle_info(
            e1, None, (1.0, 0.0, 0.0),
            e2, None, (0.0, 1.0, 1.0),
        )
        assert info is not None
        # Common perpendicular between the two lines runs along Z from (0,0,0)
        # on e1 to (0,0,1) on e2; midpoint is (0, 0, 0.5).
        assert _vec_approx(info.foot1, (0.0, 0.0, 0.0), tol=1e-9)
        assert _vec_approx(info.foot2, (0.0, 0.0, 1.0), tol=1e-9)
        assert _vec_approx(info.apex, (0.0, 0.0, 0.5), tol=1e-9)
        # The 3D angle between two perpendicular directions is still 90°.
        assert _approx(info.angle_min_rad, math.pi / 2.0, tol=1e-9)
        assert _approx(info.angle_max_rad, 3.0 * math.pi / 2.0, tol=1e-9)


class TestLineAngleInfoRejection:
    """Cases where ``line_angle_info`` correctly returns ``None``."""

    def test_parallel_lines_return_none(self):
        e1 = _line_edge((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        e2 = _line_edge((0.0, 1.0, 0.0), (1.0, 1.0, 0.0))
        info = line_angle_info(
            e1, None, (1.0, 0.0, 0.0),
            e2, None, (1.0, 1.0, 0.0),
        )
        assert info is None

    def test_antiparallel_lines_return_none(self):
        e1 = _line_edge((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        e2 = _line_edge((1.0, 1.0, 0.0), (0.0, 1.0, 0.0))
        info = line_angle_info(
            e1, None, (1.0, 0.0, 0.0),
            e2, None, (0.0, 1.0, 0.0),
        )
        # d1 · d2 = -1; abs(dot) ≈ 1 → treated as parallel.
        assert info is None

    def test_non_line_curve_type_returns_none(self):
        e1 = _line_edge((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        # An arc: ``_line_world_ray`` rejects anything that isn't LINE.
        e2 = Edge(
            occ_index=1,
            polyline=[(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (1.0, 0.0, 0.0)],
            curve_type=CurveType.CIRCLE,
        )
        assert line_angle_info(
            e1, None, (1.0, 0.0, 0.0), e2, None, (1.0, 0.0, 0.0),
        ) is None

    def test_degenerate_polyline_returns_none(self):
        e1 = _line_edge((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        e2 = _line_edge((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        assert line_angle_info(
            e1, None, (1.0, 0.0, 0.0), e2, None, (0.0, 0.0, 0.0),
        ) is None


class TestLineAngleInfoTransforms:
    """Instance world matrices are applied before the angle is computed."""

    def test_translation_preserves_angle_shifts_apex(self):
        e1 = _line_edge((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        e2 = _line_edge((0.0, -1.0, 0.0), (0.0, 1.0, 0.0))
        t = np.eye(4)
        t[0, 3] = 10.0
        t[1, 3] = 20.0
        t[2, 3] = 30.0

        info = line_angle_info(
            e1, t, (11.0, 20.0, 30.0),
            e2, t, (10.0, 21.0, 30.0),
        )
        assert info is not None
        assert _vec_approx(info.apex, (10.0, 20.0, 30.0), tol=1e-9)
        assert _approx(info.angle_min_rad, math.pi / 2.0, tol=1e-9)


class TestThreePointAngleInfo:
    """Apex-at-B for A-B-C three-point angle."""

    def test_right_angle_in_xy_plane(self):
        info = three_point_angle_info(
            world1=(1.0, 0.0, 0.0),
            apex_world=(0.0, 0.0, 0.0),
            world3=(0.0, 1.0, 0.0),
        )
        assert info is not None
        assert _vec_approx(info.apex, (0.0, 0.0, 0.0))
        assert _vec_approx(info.foot1, (0.0, 0.0, 0.0))
        assert _vec_approx(info.foot2, (0.0, 0.0, 0.0))
        # Rays point FROM apex toward the outer picks.
        assert _vec_approx(info.dir1, (1.0, 0.0, 0.0))
        assert _vec_approx(info.dir2, (0.0, 1.0, 0.0))
        assert _approx(info.angle_min_rad, math.pi / 2.0)
        assert _approx(info.angle_max_rad, 3.0 * math.pi / 2.0)
        # Normal is ±Z (unit).
        assert _approx(abs(info.normal[2]), 1.0)
        assert _approx(info.normal[0], 0.0, tol=1e-9)
        assert _approx(info.normal[1], 0.0, tol=1e-9)

    def test_60_degree_angle(self):
        # Apex at origin; rays to (cos 0°, sin 0°, 0) and (cos 60°, sin 60°, 0).
        info = three_point_angle_info(
            world1=(1.0, 0.0, 0.0),
            apex_world=(0.0, 0.0, 0.0),
            world3=(math.cos(math.radians(60.0)),
                    math.sin(math.radians(60.0)), 0.0),
        )
        assert info is not None
        assert _approx(info.angle_min_rad, math.radians(60.0), tol=1e-9)
        assert _approx(info.angle_max_rad,
                       2.0 * math.pi - math.radians(60.0), tol=1e-9)
        assert _approx(info.angle_min_rad + info.angle_max_rad,
                       2.0 * math.pi, tol=1e-9)

    def test_angle_independent_of_leg_lengths(self):
        # Long/short legs on a 90° apex — angle must not depend on scale.
        info = three_point_angle_info(
            world1=(100.0, 0.0, 0.0),
            apex_world=(0.0, 0.0, 0.0),
            world3=(0.0, 0.001, 0.0),
        )
        assert info is not None
        assert _approx(info.angle_min_rad, math.pi / 2.0, tol=1e-9)

    def test_apex_at_non_origin(self):
        info = three_point_angle_info(
            world1=(5.0, 2.0, 1.0),
            apex_world=(4.0, 2.0, 1.0),
            world3=(4.0, 3.0, 1.0),
        )
        assert info is not None
        assert _vec_approx(info.apex, (4.0, 2.0, 1.0))
        assert _approx(info.angle_min_rad, math.pi / 2.0, tol=1e-9)

    def test_collinear_points_return_none(self):
        # A -- B -- C along +X (B is apex).
        assert three_point_angle_info(
            world1=(-1.0, 0.0, 0.0),
            apex_world=(0.0, 0.0, 0.0),
            world3=(1.0, 0.0, 0.0),
        ) is None

    def test_same_ray_direction_returns_none(self):
        # Both outer picks on the same side of apex (zero angle).
        assert three_point_angle_info(
            world1=(1.0, 0.0, 0.0),
            apex_world=(0.0, 0.0, 0.0),
            world3=(2.0, 0.0, 0.0),
        ) is None

    def test_coincident_apex_and_outer_returns_none(self):
        assert three_point_angle_info(
            world1=(0.0, 0.0, 0.0),
            apex_world=(0.0, 0.0, 0.0),
            world3=(0.0, 1.0, 0.0),
        ) is None

    def test_non_planar_3d_angle(self):
        # Apex at origin; rays along +X and +Z — plane is XZ, normal ±Y.
        info = three_point_angle_info(
            world1=(1.0, 0.0, 0.0),
            apex_world=(0.0, 0.0, 0.0),
            world3=(0.0, 0.0, 1.0),
        )
        assert info is not None
        assert _approx(info.angle_min_rad, math.pi / 2.0, tol=1e-9)
        assert _approx(abs(info.normal[1]), 1.0, tol=1e-9)

    def test_custom_collinear_tolerance_accepts_near_collinear(self):
        # 0.2° separation — inside the default 0.5° tol → None.
        world1 = (1.0, 0.0, 0.0)
        small = math.radians(0.2)
        world3 = (math.cos(small), math.sin(small), 0.0)
        assert three_point_angle_info(
            world1=world1,
            apex_world=(0.0, 0.0, 0.0),
            world3=world3,
        ) is None
        # With a much tighter tol the same picks now produce an angle.
        info = three_point_angle_info(
            world1=world1,
            apex_world=(0.0, 0.0, 0.0),
            world3=world3,
            collinear_tol_rad=math.radians(0.01),
        )
        assert info is not None
        assert _approx(info.angle_min_rad, small, tol=1e-6)
