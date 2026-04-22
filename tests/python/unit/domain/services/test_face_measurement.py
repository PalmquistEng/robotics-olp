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
    # Plane 1: x = 1 (normal +X, point (1,0,0)).
    # Plane 2: y = 1 (normal +Y, point (0,1,0)).
    # Intersection line: {(1, 1, t)} — direction +Z.
    # The new in-plane-ray semantics put the arc apex ON this intersection
    # line (at the specific point both perpendicular rays meet), not at
    # the origin where the normal-rays used to meet.
    info = plane_angle_info(
        (1.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, 1.0, 0.0),
    )
    assert info is not None
    assert _vec_approx(info.apex, (1.0, 1.0, 0.0), tol=1e-6)
    # Perpendicular planes → 90°, regardless of which in-plane ray
    # orientation wins (MIN is still the short sector between the
    # oriented rays, which are each perpendicular to the dihedral
    # edge and in their respective faces).
    assert _approx(math.degrees(info.angle_min_rad), 90.0, tol=1e-6)
    # The arc plane is perpendicular to the dihedral edge (= ±Z).
    assert abs(info.normal[2]) > 1.0 - _EPS


def test_plane_angle_info_extension_dirs_lie_in_each_face() -> None:
    # Angle between face 1 (x=1, normal +X) and face 2 (y=1, normal +Y).
    # The LineAngleInfo dirs drive the extension-line rendering — each
    # must lie *in* its face's plane (dot with that face's normal ≈ 0)
    # so the drawn extensions run along the surface rather than standing
    # off it along the normal.
    info = plane_angle_info(
        (1.0, 2.0, 0.0), (1.0, 0.0, 0.0),   # pick1 on face 1
        (3.0, 1.0, 0.0), (0.0, 1.0, 0.0),   # pick2 on face 2
    )
    assert info is not None
    # dir1 ⟂ n1 (lies in face 1 which has normal +X).
    dot1 = info.dir1[0] * 1.0 + info.dir1[1] * 0.0 + info.dir1[2] * 0.0
    assert abs(dot1) < 1e-9
    # dir2 ⟂ n2 (lies in face 2 which has normal +Y).
    dot2 = info.dir2[0] * 0.0 + info.dir2[1] * 1.0 + info.dir2[2] * 0.0
    assert abs(dot2) < 1e-9


def test_plane_angle_info_apex_sits_on_dihedral_edge_when_picks_offset() -> None:
    # Picks offset along the dihedral edge (+Z) — with the old normal-ray
    # semantics the apex would have drifted along the normals and landed
    # anywhere; with in-plane rays the apex must still sit on the
    # x=1, y=1 intersection line (foot1 and foot2 both on it, apex at
    # their midpoint).
    info = plane_angle_info(
        (1.0, 0.0, 5.0), (1.0, 0.0, 0.0),
        (0.0, 1.0, -3.0), (0.0, 1.0, 0.0),
    )
    assert info is not None
    assert _approx(info.apex[0], 1.0, tol=1e-6)
    assert _approx(info.apex[1], 1.0, tol=1e-6)
    # Apex Z = midpoint of the two pick Z coords (both foots slid along
    # the dihedral edge from their respective picks).
    assert _approx(info.apex[2], 1.0, tol=1e-6)
    assert _vec_approx(info.foot1, (1.0, 1.0, 5.0), tol=1e-6)
    assert _vec_approx(info.foot2, (1.0, 1.0, -3.0), tol=1e-6)
