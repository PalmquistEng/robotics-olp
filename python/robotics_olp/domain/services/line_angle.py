"""Angle between two straight edges and the arc geometry for the visual.

When the user measures two straight edges that aren't parallel, the more
useful readout is the *angle* between them (in degrees), not the 3D distance.
This module centralises:

* The classification (``line_angle_info`` returns ``None`` when the edges
  aren't both straight lines or are parallel within a tolerance — callers
  fall back to the distance pipeline).
* The apex resolution — exact intersection when the lines cross, midpoint of
  the common perpendicular when they're skew.
* The oriented ``dir1`` / ``dir2`` unit vectors (pointing *from apex toward
  the respective pick*) and a consistent plane normal so the viewer can draw
  the arc-and-arrow visual without re-deriving the geometry.

The two user-selectable values (min / max) are supplied together as the
pair of sectors the two rays divide the plane into — they always sum to a
full turn (``angle_min + angle_max = 2π``). ``angle_min`` is the smaller
sector (the one going the "short way" from ``dir1`` to ``dir2``, = the
actual angle between the pick-oriented rays); ``angle_max`` is the
complementary reflex sector going the long way around the apex. Swapping
between them doesn't change the apex, just which arc-sweep the viewer
renders.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import CurveType, Edge

# Lines within this angular tolerance are treated as parallel → no angle
# measurement (caller falls back to the distance pipeline). 0.5° comfortably
# covers BRep tessellation noise on straight edges without triggering for
# user-visible angles.
_PARALLEL_TOL_RAD = 0.5 * np.pi / 180.0


@dataclass(frozen=True)
class LineAngleInfo:
    """World-space summary of the angle between two straight edges.

    ``dir1`` / ``dir2`` always point *from* ``apex`` *toward* the picked side
    of each line (so the arc naturally sits between the two picked segments
    rather than pointing off into empty space). ``normal`` is the unit plane
    normal the arc lives in; for skew lines this is the unique perpendicular
    direction, for intersecting lines it's ``dir1 × dir2``.

    ``foot1`` / ``foot2`` are the feet of the common perpendicular on each
    line — i.e. the actual points on line 1 and line 2 whose midpoint is
    the apex. For intersecting lines they coincide with each other and
    with ``apex``; for skew lines they flank the apex by half the common
    perpendicular distance, and the viewer uses them to draw extension
    lines from the arc endpoints back to the picked geometry.
    """

    apex: Point3
    foot1: Point3
    foot2: Point3
    dir1: Point3
    dir2: Point3
    normal: Point3
    angle_min_rad: float     # short-way sector between the picks, in (0, π)
    angle_max_rad: float     # long-way (reflex) sector, = 2π − angle_min, in (π, 2π)


def line_angle_info(
    edge1: Edge,
    instance1_world_matrix: np.ndarray | None,
    pick1_hint_world: Point3,
    edge2: Edge,
    instance2_world_matrix: np.ndarray | None,
    pick2_hint_world: Point3,
) -> LineAngleInfo | None:
    """Compute the angle + arc geometry for two straight edges.

    *pick_hint_world* is a world-space point on (or near) the corresponding
    line — typically the picked segment's midpoint. It's used only to resolve
    the orientation ambiguity: a line has two opposite directions, and we
    pick the one pointing toward the user's pick so the rendered arc stays
    on the "inside" of the two picks.

    Returns ``None`` when either edge is not a straight line, the edge lacks
    a resolvable direction, or the two lines are parallel within
    :data:`_PARALLEL_TOL_RAD` (caller should fall back to the distance
    pipeline).
    """
    data1 = _line_world_ray(edge1, instance1_world_matrix)
    data2 = _line_world_ray(edge2, instance2_world_matrix)
    if data1 is None or data2 is None:
        return None
    p1_on, d1 = data1
    p2_on, d2 = data2
    return line_angle_info_from_rays(
        (float(p1_on[0]), float(p1_on[1]), float(p1_on[2])),
        (float(d1[0]), float(d1[1]), float(d1[2])),
        pick1_hint_world,
        (float(p2_on[0]), float(p2_on[1]), float(p2_on[2])),
        (float(d2[0]), float(d2[1]), float(d2[2])),
        pick2_hint_world,
    )


def line_angle_info_from_rays(
    p1_on: Point3,
    dir1: Point3,
    pick1_hint_world: Point3,
    p2_on: Point3,
    dir2: Point3,
    pick2_hint_world: Point3,
    parallel_tol_rad: float = _PARALLEL_TOL_RAD,
) -> LineAngleInfo | None:
    """Angle + arc geometry for two world-space rays (``p_on`` + ``dir``).

    Used directly for plane-to-plane angles (where the "ray" is a plane's
    pick point + outward normal) and, via :func:`line_angle_info`, for
    line-edge vs line-edge angles. Inputs need not be unit vectors; they
    are renormalised here.
    """
    d1 = np.asarray(dir1, dtype=np.float64)
    d2 = np.asarray(dir2, dtype=np.float64)
    d1_len = float(np.linalg.norm(d1))
    d2_len = float(np.linalg.norm(d2))
    if d1_len < 1e-12 or d2_len < 1e-12:
        return None
    d1 /= d1_len
    d2 /= d2_len
    abs_dot = min(1.0, abs(float(np.dot(d1, d2))))
    if float(np.arccos(abs_dot)) < parallel_tol_rad:
        return None

    p1_np = np.asarray(p1_on, dtype=np.float64)
    p2_np = np.asarray(p2_on, dtype=np.float64)
    apex_info = _lines_apex(p1_np, d1, p2_np, d2)
    if apex_info is None:
        return None
    foot1_np, foot2_np, apex_np = apex_info

    hint1 = np.asarray(pick1_hint_world, dtype=np.float64)
    hint2 = np.asarray(pick2_hint_world, dtype=np.float64)
    d1o = d1 if float(np.dot(hint1 - apex_np, d1)) >= 0.0 else -d1
    d2o = d2 if float(np.dot(hint2 - apex_np, d2)) >= 0.0 else -d2

    normal_raw = np.cross(d1o, d2o)
    n_len = float(np.linalg.norm(normal_raw))
    if n_len < 1e-12:
        normal_raw = np.cross(d1, d2)
        n_len = float(np.linalg.norm(normal_raw))
        if n_len < 1e-12:
            return None
    normal = normal_raw / n_len

    oriented_dot = max(-1.0, min(1.0, float(np.dot(d1o, d2o))))
    oriented_angle = float(np.arccos(oriented_dot))
    angle_min = oriented_angle
    angle_max = 2.0 * np.pi - oriented_angle

    return LineAngleInfo(
        apex=(float(apex_np[0]), float(apex_np[1]), float(apex_np[2])),
        foot1=(float(foot1_np[0]), float(foot1_np[1]), float(foot1_np[2])),
        foot2=(float(foot2_np[0]), float(foot2_np[1]), float(foot2_np[2])),
        dir1=(float(d1o[0]), float(d1o[1]), float(d1o[2])),
        dir2=(float(d2o[0]), float(d2o[1]), float(d2o[2])),
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        angle_min_rad=angle_min,
        angle_max_rad=angle_max,
    )


def three_point_angle_info(
    world1: Point3,
    apex_world: Point3,
    world3: Point3,
    collinear_tol_rad: float = _PARALLEL_TOL_RAD,
) -> LineAngleInfo | None:
    """Compute the angle at *apex_world* formed by rays to *world1* and *world3*.

    The three points are always coplanar (any three points define a plane),
    so ``foot1`` / ``foot2`` collapse onto the apex — there's no common
    perpendicular to bridge and no extension "jog" for the viewer to draw.
    The support-line visuals (apex → world1 and apex → world3) are produced
    naturally by the angle dim's existing along-line extensions, since the
    picks' "world points" are the vertex anchors themselves.

    Returns ``None`` when either ray has zero length (two picks coincide)
    or the three points are collinear within *collinear_tol_rad* (the rays
    are (anti-)parallel, so there's no well-defined plane / angle).
    """
    apex = np.asarray(apex_world, dtype=np.float64)
    v1 = np.asarray(world1, dtype=np.float64) - apex
    v2 = np.asarray(world3, dtype=np.float64) - apex
    l1 = float(np.linalg.norm(v1))
    l2 = float(np.linalg.norm(v2))
    if l1 < 1e-9 or l2 < 1e-9:
        return None
    dir1 = v1 / l1
    dir2 = v2 / l2

    oriented_dot = float(np.dot(dir1, dir2))
    oriented_dot = max(-1.0, min(1.0, oriented_dot))
    oriented_angle = float(np.arccos(oriented_dot))  # [0, π]
    # Collinear (either 0 or π within tol) — no plane, no arc.
    if (
        oriented_angle < collinear_tol_rad
        or (np.pi - oriented_angle) < collinear_tol_rad
    ):
        return None

    normal_raw = np.cross(dir1, dir2)
    n_len = float(np.linalg.norm(normal_raw))
    if n_len < 1e-12:
        return None
    normal = normal_raw / n_len

    angle_min = oriented_angle
    angle_max = 2.0 * np.pi - oriented_angle

    # Three points are coplanar, so the apex IS the common "foot" for
    # both legs — the viewer's angle extension pass will emit the along-
    # leg support lines from each vertex back to the arc endpoint and skip
    # the perpendicular jog (it has zero length).
    apex_t = (float(apex[0]), float(apex[1]), float(apex[2]))
    return LineAngleInfo(
        apex=apex_t,
        foot1=apex_t,
        foot2=apex_t,
        dir1=(float(dir1[0]), float(dir1[1]), float(dir1[2])),
        dir2=(float(dir2[0]), float(dir2[1]), float(dir2[2])),
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        angle_min_rad=angle_min,
        angle_max_rad=angle_max,
    )


def _line_world_ray(
    edge: Edge, instance_world_matrix: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """World-space ``(point_on_line, unit_direction)`` for a straight edge.

    Uses the polyline endpoints for both the anchor point and the direction
    (matches how the UI tessellates straight edges: polyline has exactly two
    points at the segment's endpoints, so this is exact).
    """
    if edge.curve_type != CurveType.LINE:
        return None
    if edge.polyline is None or len(edge.polyline) < 2:
        return None
    mat = _ensure_matrix(instance_world_matrix)
    p0 = _transform(edge.polyline[0], mat)
    p1 = _transform(edge.polyline[-1], mat)
    vec = np.array(
        [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], dtype=np.float64,
    )
    length = float(np.linalg.norm(vec))
    if length < 1e-12:
        return None
    return np.asarray(p0, dtype=np.float64), vec / length


def _lines_apex(
    p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Solve the common-perpendicular feet for two infinite lines.

    Returns ``(foot1, foot2, apex)`` where ``foot_i`` is the foot of the
    common perpendicular on line *i* and ``apex`` is their midpoint:

    * When the lines intersect, ``foot1 == foot2 == apex`` (all three
      coincide with the intersection point).
    * When the lines are skew, ``foot1`` and ``foot2`` are the two closest
      points on the lines and ``apex`` is the midpoint of the segment
      connecting them — the correct "pivot" for an angle arc that can't
      be drawn directly on either line.

    Solves the 2×2 linear system for the parameter pair ``(t, s)`` that
    minimises ``|(p1 + t d1) − (p2 + s d2)|²``.
    """
    d1d1 = float(np.dot(d1, d1))
    d2d2 = float(np.dot(d2, d2))
    d1d2 = float(np.dot(d1, d2))
    denom = d1d1 * d2d2 - d1d2 * d1d2
    if abs(denom) < 1e-18:
        return None
    w = p2 - p1
    t = float((d2d2 * np.dot(w, d1) - d1d2 * np.dot(w, d2)) / denom)
    s = float((d1d2 * np.dot(w, d1) - d1d1 * np.dot(w, d2)) / denom)
    foot1 = p1 + t * d1
    foot2 = p2 + s * d2
    apex = 0.5 * (foot1 + foot2)
    return foot1, foot2, apex


def _ensure_matrix(mat: np.ndarray | None) -> np.ndarray:
    if mat is None:
        return np.eye(4, dtype=np.float64)
    return np.asarray(mat, dtype=np.float64).reshape(4, 4)


def _transform(pt: Point3, mat: np.ndarray) -> Point3:
    v = mat @ np.array([float(pt[0]), float(pt[1]), float(pt[2]), 1.0])
    return (float(v[0]), float(v[1]), float(v[2]))
