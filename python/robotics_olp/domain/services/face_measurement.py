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
    """Dihedral angle between two planes, with rays lying *in* each face.

    The arc rays used for the annotation visual are chosen so each one
    lies in its face's plane and points perpendicular to the dihedral
    edge (the line of intersection of the two planes). This mirrors
    drafting convention: extension lines from each pick run *along*
    the face surfaces toward the fold rather than standing off them
    along the normal, and the MIN readout is the interior dihedral
    (supplement of the angle between the outward normals).

    Concretely, for unit normals ``n1`` / ``n2``:

    * ``edge_dir = n1 × n2`` — direction of the dihedral line (zero
      for parallel planes, which we reject).
    * ``t_i = n_i × edge_dir`` — in-plane direction in face ``i``
      perpendicular to the dihedral edge (sign resolved downstream by
      :func:`line_angle_info_from_rays` via the pick hint).

    Rays ``(pick_i, t_i)`` meet on the dihedral line (or their feet
    lie on it when the picks are at different offsets along the
    edge), so the computed apex / feet are positioned naturally at
    the fold — where an angle dim belongs.

    Returns ``None`` when the two normals are parallel within
    *parallel_tol_rad* — the caller should fall back to a plane-to-plane
    perpendicular distance reading instead.
    """
    n1 = np.asarray(normal1, dtype=np.float64)
    n2 = np.asarray(normal2, dtype=np.float64)
    n1_len = float(np.linalg.norm(n1))
    n2_len = float(np.linalg.norm(n2))
    if n1_len < 1e-12 or n2_len < 1e-12:
        return None
    n1u = n1 / n1_len
    n2u = n2 / n2_len
    edge = np.cross(n1u, n2u)
    edge_len = float(np.linalg.norm(edge))
    # |n1 × n2| = sin(angle_between_normals); treat planes closer than
    # parallel_tol_rad as parallel (matches the existing tolerance used
    # by line_angle_info_from_rays).
    if edge_len < float(np.sin(parallel_tol_rad)):
        return None
    edge_unit = edge / edge_len
    t1 = np.cross(n1u, edge_unit)
    t2 = np.cross(n2u, edge_unit)
    t1_len = float(np.linalg.norm(t1))
    t2_len = float(np.linalg.norm(t2))
    if t1_len < 1e-12 or t2_len < 1e-12:
        return None
    t1 /= t1_len
    t2 /= t2_len
    return line_angle_info_from_rays(
        pick1_world, (float(t1[0]), float(t1[1]), float(t1[2])), pick1_world,
        pick2_world, (float(t2[0]), float(t2[1]), float(t2[2])), pick2_world,
        parallel_tol_rad=parallel_tol_rad,
    )
