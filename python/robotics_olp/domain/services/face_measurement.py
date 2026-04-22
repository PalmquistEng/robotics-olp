"""Face-based measurement geometry.

Pure math helpers for the three face-centric measurement types:

* **Face-to-face angle** — angle between two planes, derived from their
  outward normals (reuses :mod:`line_angle`'s arc plumbing via
  :func:`~robotics_olp.domain.services.line_angle.line_angle_info_from_rays`).
* **Point-to-plane perpendicular distance** — foot of the perpendicular
  from a world point onto a plane defined by (point, normal).
* **Axis-to-axis distance** — closest pair of points between two
  (generally skew) axes, used for "bore-to-bore" spacing between two
  cylindrical / conical faces.

The controller layer is responsible for BRep lookups and local→world
transforms; everything here takes world-space tuples and returns
world-space tuples (plus :class:`LineAngleInfo` for the angle path).
"""

from __future__ import annotations

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.services.line_angle import (
    LineAngleInfo,
    line_angle_info_from_rays,
)

# Same tolerance the line-angle helper uses — plane normals within half a
# degree are treated as parallel and the caller falls back to a
# perpendicular-distance reading instead of emitting a near-zero angle.
_PARALLEL_TOL_RAD = 0.5 * np.pi / 180.0


def point_to_plane_foot(
    point: Point3, plane_point: Point3, plane_normal: Point3,
) -> Point3:
    """Perpendicular foot of *point* onto the plane (*plane_point*, *plane_normal*).

    *plane_normal* need not be unit-length; it is renormalised here. If
    the normal is effectively zero the input point is returned unchanged
    — the caller is responsible for gating on a real plane.
    """
    p = np.asarray(point, dtype=np.float64)
    p0 = np.asarray(plane_point, dtype=np.float64)
    n = np.asarray(plane_normal, dtype=np.float64)
    n_len = float(np.linalg.norm(n))
    if n_len < 1e-12:
        return point
    n_unit = n / n_len
    signed = float(np.dot(p - p0, n_unit))
    foot = p - signed * n_unit
    return (float(foot[0]), float(foot[1]), float(foot[2]))


def closest_points_between_lines(
    p1: Point3,
    dir1: Point3,
    p2: Point3,
    dir2: Point3,
) -> tuple[Point3, Point3] | None:
    """Closest pair ``(foot1, foot2)`` between two infinite lines.

    Solves the 2×2 normal system minimising
    ``|(p1 + t·d1) − (p2 + s·d2)|²``. When the two directions are
    (anti-)parallel the system is singular; we then project *p2* onto
    the line through *p1* and return that pair — it's still the unique
    perpendicular bridge between the parallel axes.

    Returns ``None`` when either direction is effectively zero (no line).
    """
    a = np.asarray(p1, dtype=np.float64)
    b = np.asarray(p2, dtype=np.float64)
    u = np.asarray(dir1, dtype=np.float64)
    v = np.asarray(dir2, dtype=np.float64)
    u_len = float(np.linalg.norm(u))
    v_len = float(np.linalg.norm(v))
    if u_len < 1e-12 or v_len < 1e-12:
        return None
    u /= u_len
    v /= v_len
    uv = float(np.dot(u, v))
    # uu = vv = 1 after normalisation; denom = 1 − (u·v)² = sin²θ.
    denom = 1.0 - uv * uv
    w = b - a
    wu = float(np.dot(w, u))
    wv = float(np.dot(w, v))
    if denom < 1e-12:
        # Parallel: pin foot2 at b, slide foot1 along u so the segment
        # is perpendicular to u.
        t = wu
        foot1 = a + t * u
        foot2 = b
    else:
        t = (wu - uv * wv) / denom
        s = (uv * wu - wv) / denom
        foot1 = a + t * u
        foot2 = b + s * v
    return (
        (float(foot1[0]), float(foot1[1]), float(foot1[2])),
        (float(foot2[0]), float(foot2[1]), float(foot2[2])),
    )


def plane_angle_info(
    pick1_world: Point3,
    normal1: Point3,
    pick2_world: Point3,
    normal2: Point3,
    parallel_tol_rad: float = _PARALLEL_TOL_RAD,
) -> LineAngleInfo | None:
    """Dihedral-style angle between two planes.

    The two planes are modelled as rays: each ray starts at the user's
    click point on the face and goes along the face's outward normal.
    :func:`line_angle_info_from_rays` then resolves the apex (common
    perpendicular midpoint), orients the normals toward the respective
    picks, and fills in the arc-rendering geometry.

    Returns ``None`` when the two normals are parallel within
    *parallel_tol_rad* — the caller should fall back to a plane-to-plane
    perpendicular distance reading instead.
    """
    return line_angle_info_from_rays(
        pick1_world, normal1, pick1_world,
        pick2_world, normal2, pick2_world,
        parallel_tol_rad=parallel_tol_rad,
    )
