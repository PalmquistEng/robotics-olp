"""Internal nearest-point algorithms for :mod:`edge_measurement`.

Implementation details live here so :mod:`edge_measurement` stays a
thin public API surface. Two families:

* ``nearest_point_on_circular_edge`` / ``..._by_axis`` — analytic
  closed-form projection onto a circle or arc, falling back to the
  polyline when the analytic result lies outside the arc's sweep.
* ``nearest_point_on_polyline`` / ``..._by_axis`` — polyline-sweep
  fallback used for lines and freeform (BSpline / Bezier / offset /
  other) edges.

Plus small matrix / vector helpers shared between the two families.
Everything here is pure (no state) and numpy-only; no OCC imports.
"""

from __future__ import annotations

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import Edge

# How close a circle-edge length must be to ``2 π r`` before we treat
# it as closed for the analytic path. Kernels return slightly-off values
# for trimmed full circles; a few per mille absorbs that noise.
CLOSED_TOL = 5e-3


# ---------------------------------------------------------------------------
# Transform / vector helpers
# ---------------------------------------------------------------------------

def ensure_matrix(mat: np.ndarray | None) -> np.ndarray:
    if mat is None:
        return np.eye(4, dtype=np.float64)
    return np.asarray(mat, dtype=np.float64).reshape(4, 4)


def transform(pt: Point3, mat: np.ndarray) -> Point3:
    v = mat @ np.array([float(pt[0]), float(pt[1]), float(pt[2]), 1.0])
    return (float(v[0]), float(v[1]), float(v[2]))


def transform_dir(vec: Point3, mat: np.ndarray) -> Point3:
    v = mat[:3, :3] @ np.array(
        [float(vec[0]), float(vec[1]), float(vec[2])], dtype=np.float64,
    )
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return (float(vec[0]), float(vec[1]), float(vec[2]))
    return (float(v[0] / n), float(v[1] / n), float(v[2] / n))


def dist(a: Point3, b: Point3) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return (dx * dx + dy * dy + dz * dz) ** 0.5


def polyline_length(polyline: list[Point3], mat: np.ndarray) -> float:
    """Sum of segment lengths — approximation of the curve's arc length."""
    total = 0.0
    prev = transform(polyline[0], mat)
    for i in range(1, len(polyline)):
        curr = transform(polyline[i], mat)
        total += dist(prev, curr)
        prev = curr
    return total


def polyline_arclength_midpoint(
    polyline: list[Point3], mat: np.ndarray,
) -> Point3 | None:
    """World-space point at arc length ``total / 2`` along *polyline*.

    Walks the cumulative segment lengths and linearly interpolates
    inside the segment that straddles the half-length mark. For an
    arc-length-sampled polyline this is a close approximation of the
    true curve midpoint even for heavily non-uniform freeform curves.
    """
    if len(polyline) < 2:
        return None
    total = polyline_length(polyline, mat)
    if total <= 0.0:
        return None
    target = total / 2.0
    acc = 0.0
    prev = transform(polyline[0], mat)
    for i in range(1, len(polyline)):
        curr = transform(polyline[i], mat)
        seg = dist(prev, curr)
        if acc + seg >= target and seg > 0.0:
            t = (target - acc) / seg
            return (
                prev[0] + t * (curr[0] - prev[0]),
                prev[1] + t * (curr[1] - prev[1]),
                prev[2] + t * (curr[2] - prev[2]),
            )
        acc += seg
        prev = curr
    return prev


def _closest_point_on_segment(
    a: np.ndarray, b: np.ndarray, p: np.ndarray,
) -> np.ndarray:
    """Closest point to *p* on the segment ``[a, b]``, clamped to endpoints."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-18:
        return a
    t = float(np.dot(p - a, ab) / denom)
    t = max(0.0, min(1.0, t))
    return a + t * ab


def _clamp_t_nearest_3d(
    a: np.ndarray, b: np.ndarray, p: np.ndarray,
) -> float:
    """Parameter ``t ∈ [0, 1]`` on segment [a, b] nearest in 3D to *p*."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-18:
        return 0.0
    t = float(np.dot(p - a, ab) / denom)
    return max(0.0, min(1.0, t))


# ---------------------------------------------------------------------------
# Polyline-sweep nearest-point
# ---------------------------------------------------------------------------

def nearest_point_on_polyline(
    polyline: list[Point3],
    target_world: Point3,
    mat: np.ndarray,
) -> Point3 | None:
    target = np.asarray(target_world, dtype=np.float64)
    best_point: np.ndarray | None = None
    best_d2 = float("inf")
    prev = np.asarray(transform(polyline[0], mat), dtype=np.float64)
    for i in range(1, len(polyline)):
        curr = np.asarray(transform(polyline[i], mat), dtype=np.float64)
        cp = _closest_point_on_segment(prev, curr, target)
        d2 = float(np.dot(cp - target, cp - target))
        if d2 < best_d2:
            best_d2 = d2
            best_point = cp
        prev = curr
    if best_point is None:
        return None
    return (float(best_point[0]), float(best_point[1]), float(best_point[2]))


def nearest_point_on_polyline_by_axis(
    polyline: list[Point3],
    target_world: Point3,
    axis: int,
    mat: np.ndarray,
) -> Point3 | None:
    """Sweep the polyline, minimising ``|segment_point[axis] - target[axis]|``.

    Ties (segments whose entire extent yields the same minimum, e.g. zero
    when the target's axial value lies between the segment's endpoints)
    are broken by minimum 3D distance to *target* so the result stays
    visually close to free-mode anchors.
    """
    target = np.asarray(target_world, dtype=np.float64)
    target_a = float(target[axis])
    best: np.ndarray | None = None
    best_axial = float("inf")
    best_3d = float("inf")
    prev = np.asarray(transform(polyline[0], mat), dtype=np.float64)
    for i in range(1, len(polyline)):
        curr = np.asarray(transform(polyline[i], mat), dtype=np.float64)
        da = float(curr[axis] - prev[axis])
        if abs(da) < 1e-12:
            # Segment parallel to the dim's perpendicular plane — any t
            # yields the same axial value. Break the tie by 3D distance.
            t_star = _clamp_t_nearest_3d(prev, curr, target)
        else:
            t_raw = (target_a - float(prev[axis])) / da
            t_star = max(0.0, min(1.0, t_raw))
        pt = prev + t_star * (curr - prev)
        axial_d = abs(float(pt[axis]) - target_a)
        d3 = float(np.dot(pt - target, pt - target))
        if axial_d < best_axial - 1e-12 or (
            abs(axial_d - best_axial) <= 1e-12 and d3 < best_3d
        ):
            best_axial = axial_d
            best_3d = d3
            best = pt
        prev = curr
    if best is None:
        return None
    return (float(best[0]), float(best[1]), float(best[2]))


# ---------------------------------------------------------------------------
# Circular-edge nearest-point (analytic with arc-sweep fallback)
# ---------------------------------------------------------------------------

def nearest_point_on_circular_edge(
    edge: Edge,
    target_world: Point3,
    mat: np.ndarray,
) -> Point3 | None:
    """Exact nearest point on a circle / arc, respecting the arc's extent."""
    assert edge.circle_center is not None  # noqa: S101 — guarded by caller
    assert edge.circle_normal is not None  # noqa: S101
    assert edge.radius is not None  # noqa: S101

    center = np.asarray(transform(edge.circle_center, mat), dtype=np.float64)
    normal_raw = np.asarray(
        transform_dir(edge.circle_normal, mat), dtype=np.float64,
    )
    n_len = float(np.linalg.norm(normal_raw))
    if n_len < 1e-12:
        return None
    normal = normal_raw / n_len
    radius = float(edge.radius)
    target = np.asarray(target_world, dtype=np.float64)

    to_target = target - center
    axial = float(np.dot(to_target, normal))
    radial_vec = to_target - axial * normal
    radial_len = float(np.linalg.norm(radial_vec))
    if radial_len < 1e-9:
        # Target lies on the circle's axis — every point on the circle is
        # equidistant. Return None so the caller can fall back to polyline.
        return None
    unit_radial = radial_vec / radial_len
    candidate = center + radius * unit_radial

    # Decide whether *edge* is a closed circle or an arc. Closed circles
    # use the full analytic answer unconditionally; arcs need the
    # candidate to fall within their angular sweep (otherwise the true
    # nearest point is one of the arc endpoints).
    circumference = 2.0 * np.pi * radius
    length_mm = float(edge.length) if edge.length is not None else circumference
    is_closed = (
        circumference > 0.0
        and abs(length_mm - circumference) / circumference < CLOSED_TOL
    )
    if is_closed:
        return (float(candidate[0]), float(candidate[1]), float(candidate[2]))

    # Arc: use the tessellation to test whether the analytic point lies
    # on the arc. If the candidate is within one polyline-segment of any
    # tessellated vertex we accept it; otherwise it's on the "missing"
    # side and we fall back to the polyline sweep (which converges to
    # the nearer endpoint for a well-tessellated arc).
    poly_world = [
        np.asarray(transform(p, mat), dtype=np.float64) for p in edge.polyline
    ]
    max_seg_d2 = 0.0
    for i in range(1, len(poly_world)):
        seg_d2 = float(np.dot(poly_world[i] - poly_world[i - 1],
                              poly_world[i] - poly_world[i - 1]))
        max_seg_d2 = max(max_seg_d2, seg_d2)
    tol_d2 = max_seg_d2 * 1.25 if max_seg_d2 > 0.0 else 1.0
    nearest_vertex_d2 = min(
        float(np.dot(candidate - v, candidate - v)) for v in poly_world
    )
    if nearest_vertex_d2 <= tol_d2:
        return (float(candidate[0]), float(candidate[1]), float(candidate[2]))

    return nearest_point_on_polyline(edge.polyline, target_world, mat)


def nearest_point_on_circular_edge_by_axis(
    edge: Edge,
    target_world: Point3,
    axis: int,
    mat: np.ndarray,
) -> Point3 | None:
    """Point on a circle / arc minimising ``|p[axis] - target[axis]|``.

    Uses the in-plane orthonormal basis ``(u, v)`` to write
    ``P(θ)[axis] = C[axis] + r (cos(θ) u[axis] + sin(θ) v[axis])``, which
    in closed form equals ``C[axis] + r α cos(θ − φ)`` with
    ``α = sqrt(u[axis]² + v[axis]²)`` and ``φ = atan2(v[axis], u[axis])``.
    Collapses the problem to a 1-D clamp / solve on the axial value.
    """
    assert edge.circle_center is not None  # noqa: S101 — guarded by caller
    assert edge.circle_normal is not None  # noqa: S101
    assert edge.radius is not None  # noqa: S101

    center = np.asarray(transform(edge.circle_center, mat), dtype=np.float64)
    normal_raw = np.asarray(
        transform_dir(edge.circle_normal, mat), dtype=np.float64,
    )
    n_len = float(np.linalg.norm(normal_raw))
    if n_len < 1e-12:
        return None
    normal = normal_raw / n_len
    radius = float(edge.radius)
    target = np.asarray(target_world, dtype=np.float64)

    # Build an orthonormal basis (u, v) in the circle's plane. Pick a
    # helper vector not parallel to the normal so ``cross`` is well-
    # conditioned.
    helper = (
        np.array([1.0, 0.0, 0.0])
        if abs(normal[0]) < 0.9
        else np.array([0.0, 1.0, 0.0])
    )
    u_raw = np.cross(normal, helper)
    u_len = float(np.linalg.norm(u_raw))
    if u_len < 1e-12:
        return None
    u = u_raw / u_len
    v = np.cross(normal, u)  # already unit — n ⟂ u, both unit

    c_a = float(center[axis])
    u_a = float(u[axis])
    v_a = float(v[axis])
    target_a = float(target[axis])
    alpha = (u_a * u_a + v_a * v_a) ** 0.5

    circumference = 2.0 * np.pi * radius
    length_mm = float(edge.length) if edge.length is not None else circumference
    is_closed = (
        circumference > 0.0
        and abs(length_mm - circumference) / circumference < CLOSED_TOL
    )

    # Degenerate: circle's plane is perpendicular to the axis → every
    # point has the same axial value. Fall back to 3D nearest-to-target
    # so the anchor at least tracks the other feature visually.
    if alpha < 1e-9:
        return nearest_point_on_circular_edge(edge, target_world, mat)

    phi = float(np.arctan2(v_a, u_a))
    lo_a = c_a - radius * alpha
    hi_a = c_a + radius * alpha

    if target_a <= lo_a:
        theta = phi + np.pi
        candidates = [theta]
    elif target_a >= hi_a:
        theta = phi
        candidates = [theta]
    else:
        # Two θ solutions satisfy p[axis] == target_a. Keep both; pick
        # the one whose 3D point is closest to target so the "tie" is
        # broken by visual proximity (matches the free-mode anchor when
        # the ranges overlap).
        delta = float(np.arccos((target_a - c_a) / (radius * alpha)))
        candidates = [phi + delta, phi - delta]

    # For arcs we additionally require the candidate to lie inside the
    # angular sweep (checked via the tessellation); if neither does, fall
    # back to the polyline sweep.
    poly_world = [
        np.asarray(transform(p, mat), dtype=np.float64) for p in edge.polyline
    ]
    max_seg_d2 = 0.0
    for i in range(1, len(poly_world)):
        seg_d2 = float(np.dot(poly_world[i] - poly_world[i - 1],
                              poly_world[i] - poly_world[i - 1]))
        max_seg_d2 = max(max_seg_d2, seg_d2)
    tol_d2 = max_seg_d2 * 1.25 if max_seg_d2 > 0.0 else 1.0

    best: np.ndarray | None = None
    best_d2 = float("inf")
    for theta in candidates:
        pt = center + radius * (np.cos(theta) * u + np.sin(theta) * v)
        on_arc = is_closed or min(
            float(np.dot(pt - pv, pt - pv)) for pv in poly_world
        ) <= tol_d2
        if not on_arc:
            continue
        d2 = float(np.dot(pt - target, pt - target))
        if d2 < best_d2:
            best_d2 = d2
            best = pt

    if best is None:
        return nearest_point_on_polyline_by_axis(
            edge.polyline, target_world, axis, mat,
        )
    return (float(best[0]), float(best[1]), float(best[2]))


# Farthest-point helpers (polyline + circle) live in
# :mod:`edge_farthest_point` — kept separate so this module stays focused
# on the MIN path and stays well under the 500-line budget.
