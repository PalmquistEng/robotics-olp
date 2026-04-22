"""Unit tests for :mod:`robotics_olp.domain.services.face_measurement`.

Covers the three pure-geometry helpers that back the new face-centric
measurement paths:

* ``point_to_plane_foot`` — foot of the perpendicular from a world point
  onto a plane (with unit and non-unit normals, and a degenerate normal).
* ``closest_points_between_lines`` — closest pair for skew, intersecting,
  and parallel infinite lines.
* ``plane_angle_info`` — angle between two planes via face normals,
  including the parallel-plane rejection path.

All tests are pure Python (no OCC) and mirror the structure of
``test_line_angle.py``.
"""

from __future__ import annotations

import math

import numpy as np

from robotics_olp.domain.services.face_measurement import (
    closest_points_between_lines,
    plane_angle_info,
    point_to_plane_foot,
)

_EPS = 1e-9


def _approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def _vec_approx(
    v: tuple[float, float, float],
    w: tuple[float, float, float],
    tol: float = 1e-9,
) -> bool:
    return all(_approx(float(v[i]), float(w[i]), tol) for i in range(3))


# --------------------------------------------------------------------------
# point_to_plane_foot
# --------------------------------------------------------------------------

def test_point_to_plane_foot_drops_along_normal() -> None:
    foot = point_to_plane_foot((3.0, 4.0, 7.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert _vec_approx(foot, (3.0, 4.0, 0.0))


def test_point_to_plane_foot_already_on_plane_is_identity() -> None:
    foot = point_to_plane_foot((1.5, -2.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert _vec_approx(foot, (1.5, -2.0, 0.0))


def test_point_to_plane_foot_renormalises_non_unit_normal() -> None:
    # Normal given as (0, 0, 5); result must be identical to (0, 0, 1).
    foot = point_to_plane_foot((2.0, -1.0, 9.0), (0.0, 0.0, 4.0), (0.0, 0.0, 5.0))
    assert _vec_approx(foot, (2.0, -1.0, 4.0))


def test_point_to_plane_foot_tilted_plane() -> None:
    # Plane with normal (1, 1, 0)/√2 passing through origin → foot of
    # (2, 0, 5) is (1, -1, 5); perpendicular distance is √2.
    foot = point_to_plane_foot((2.0, 0.0, 5.0), (0.0, 0.0, 0.0), (1.0, 1.0, 0.0))
    assert _vec_approx(foot, (1.0, -1.0, 5.0))
    dx = 2.0 - foot[0]
    dy = 0.0 - foot[1]
    dz = 5.0 - foot[2]
    assert _approx((dx * dx + dy * dy + dz * dz) ** 0.5, math.sqrt(2.0))


def test_point_to_plane_foot_zero_normal_returns_input() -> None:
    foot = point_to_plane_foot((1.0, 2.0, 3.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert _vec_approx(foot, (1.0, 2.0, 3.0))


# --------------------------------------------------------------------------
# closest_points_between_lines
# --------------------------------------------------------------------------

def test_closest_points_between_lines_intersecting_lines() -> None:
    # Two lines through origin: X-axis and Y-axis intersect at (0, 0, 0).
    pair = closest_points_between_lines(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0), (0.0, 1.0, 0.0),
    )
    assert pair is not None
    f1, f2 = pair
    assert _vec_approx(f1, (0.0, 0.0, 0.0))
    assert _vec_approx(f2, (0.0, 0.0, 0.0))


def test_closest_points_between_lines_skew_lines() -> None:
    # Line 1: X-axis through origin. Line 2: Y-axis-direction line offset
    # to (0, 0, 5). Closest pair is the origin on line 1 and (0, 0, 5)
    # on line 2; perpendicular distance is 5.
    pair = closest_points_between_lines(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        (0.0, 0.0, 5.0), (0.0, 1.0, 0.0),
    )
    assert pair is not None
    f1, f2 = pair
    assert _vec_approx(f1, (0.0, 0.0, 0.0), tol=1e-9)
    assert _vec_approx(f2, (0.0, 0.0, 5.0), tol=1e-9)
    d = np.linalg.norm(np.asarray(f2) - np.asarray(f1))
    assert _approx(float(d), 5.0)


def test_closest_points_between_lines_parallel_lines() -> None:
    # Two X-axis-direction lines separated by (0, 3, 0). denom = 0, the
    # parallel branch pins foot2 at p2 and projects it onto line 1.
    pair = closest_points_between_lines(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        (7.0, 3.0, 0.0), (2.0, 0.0, 0.0),
    )
    assert pair is not None
    f1, f2 = pair
    # foot2 stays at p2; foot1 is on line 1 at x = 7 (perpendicular drop).
    assert _vec_approx(f2, (7.0, 3.0, 0.0))
    assert _approx(f1[0], 7.0)
    assert _approx(f1[1], 0.0)
    assert _approx(f1[2], 0.0)
    d = np.linalg.norm(np.asarray(f2) - np.asarray(f1))
    assert _approx(float(d), 3.0)


def test_closest_points_between_lines_non_unit_directions() -> None:
    # Direction vectors need not be unit length; helper renormalises.
    pair = closest_points_between_lines(
        (1.0, 2.0, 0.0), (10.0, 0.0, 0.0),
        (1.0, 2.0, 4.0), (0.0, 7.0, 0.0),
    )
    assert pair is not None
    f1, f2 = pair
    assert _vec_approx(f1, (1.0, 2.0, 0.0))
    assert _vec_approx(f2, (1.0, 2.0, 4.0))


def test_closest_points_between_lines_zero_direction_returns_none() -> None:
    assert closest_points_between_lines(
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
    ) is None


# --------------------------------------------------------------------------
# plane_angle_info
# --------------------------------------------------------------------------

def test_plane_angle_info_perpendicular_planes_is_90_deg() -> None:
    info = plane_angle_info(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),   # XZ-plane, normal +X
        (0.0, 0.0, 0.0), (0.0, 1.0, 0.0),   # XZ-plane rotated, normal +Y
    )
    assert info is not None
    assert _approx(math.degrees(info.angle_min_rad), 90.0, tol=1e-6)
    assert _approx(math.degrees(info.angle_max_rad), 270.0, tol=1e-6)


def test_plane_angle_info_sixty_degrees_between_normals() -> None:
    # Two planes whose outward normals are 60° apart.
    n2 = (math.cos(math.radians(60.0)), math.sin(math.radians(60.0)), 0.0)
    info = plane_angle_info(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0), n2,
    )
    assert info is not None
    assert _approx(math.degrees(info.angle_min_rad), 60.0, tol=1e-6)


def test_plane_angle_info_parallel_planes_returns_none() -> None:
    # Identical normals — filtered as parallel.
    info = plane_angle_info(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
        (0.0, 0.0, 10.0), (0.0, 0.0, 1.0),
    )
    assert info is None


def test_plane_angle_info_antiparallel_planes_returns_none() -> None:
    # Opposite normals also classify as parallel (same tol_rad check).
    info = plane_angle_info(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
        (0.0, 0.0, 10.0), (0.0, 0.0, -1.0),
    )
    assert info is None


def test_plane_angle_info_non_unit_normals_renormalised() -> None:
    # Same pair as the 90° test but with large-magnitude normals — the
    # helper must renormalise before running the parallel-rejection
    # dot-product check.
    info = plane_angle_info(
        (0.0, 0.0, 0.0), (5.0, 0.0, 0.0),
        (0.0, 0.0, 0.0), (0.0, 9.0, 0.0),
    )
    assert info is not None
    assert _approx(math.degrees(info.angle_min_rad), 90.0, tol=1e-6)


def test_plane_angle_info_apex_on_intersection_line() -> None:
    # Two planes whose normals define an XY common-perpendicular geometry;
    # the arc apex resolves on their common perpendicular (= intersection
    # line direction, since the rays both pass through the origin).
    info = plane_angle_info(
        (1.0, 0.0, 0.0), (1.0, 0.0, 0.0),   # YZ-plane-ish ray through (1,0,0)
        (0.0, 1.0, 0.0), (0.0, 1.0, 0.0),   # XZ-plane-ish ray through (0,1,0)
    )
    assert info is not None
    # The two pick points + normals form perpendicular rays whose common
    # perpendicular midpoint is the origin.
    assert _vec_approx(info.apex, (0.0, 0.0, 0.0), tol=1e-6)
    # Angle between the two normals is 90°.
    assert _approx(math.degrees(info.angle_min_rad), 90.0, tol=1e-6)
    # Plane normal of the arc (cross of oriented dirs) is ±Z.
    assert abs(info.normal[2]) > 1.0 - _EPS
