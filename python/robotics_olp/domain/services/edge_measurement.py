"""Edge classification + metrics for single-click edge measurement previews.

When the user clicks a single edge while measurement mode is active, the UI
wants to show an immediate preview: *what* this edge is (line / arc / closed
circle) and the primary numeric value for that kind (length / radius /
diameter). This module centralises that classification so the controller, the
panel, and the 3D viewer all consume the same authoritative summary built from
the same raw :class:`~robotics_olp.domain.model.brep_model.Edge`.

Scope (v1):
    * LINE edges — straight segments (``curve_type == LINE``).
    * CIRCLE edges — circular arcs. We further split them into closed circles
      (length ≈ 2 π r) and open arcs.
    * Anything else (splines, ellipses, beziers, hyperbolas, …) returns
      ``None`` so callers fall back to today's plain edge-anchor behaviour.

A second entry point, :func:`nearest_point_on_edge`, powers the "upgrade"
path: once an edge preview is live, clicking a second feature collapses the
preview into a regular distance measurement anchored at the *nearest point on
the edge* to that second feature. The implementation is uniformly
polyline-based — for LINE edges the polyline is exactly two points so nearest
-on-segment is exact, and for CIRCLE/ARC edges the tessellated polyline is a
sufficient approximation (well within the overall UX tolerance).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import CurveType, Edge

# How close length must be to ``2 π r`` before we call a CIRCLE edge "closed".
# Relative tolerance, applied as ``abs(L - 2πr) / (2πr) < _CLOSED_TOL``. Kernels
# return slightly-off values for trimmed full circles, hence a few per mille.
_CLOSED_TOL = 5e-3


class EdgePreviewKind(str, Enum):
    """Supported edge previews (see module docstring for the scope)."""

    LINE = "line"
    ARC = "arc"
    CIRCLE = "circle"
    FREEFORM = "freeform"


@dataclass(frozen=True)
class EdgePreviewInfo:
    """World-space summary of an edge pick.

    All coordinate fields are in **world space** — the caller passes the
    owning instance's world matrix and :func:`edge_preview_info` applies it
    before returning. ``center`` / ``mid_point`` / ``normal`` / ``radius`` are
    only populated for :attr:`EdgePreviewKind.ARC` and
    :attr:`EdgePreviewKind.CIRCLE`; ``endpoint_a`` / ``endpoint_b`` are always
    set (from the polyline) so the viewer can draw a straight dim line for
    LINE edges or leader extensions for arcs.
    """

    kind: EdgePreviewKind
    length_mm: float                       # arc-length (true geodesic length along the edge)
    endpoint_a: Point3                      # polyline start, world space
    endpoint_b: Point3                      # polyline end, world space
    center: Point3 | None = None            # circle / arc only
    mid_point: Point3 | None = None         # circle / arc: a world point on the curve
    normal: Point3 | None = None            # circle / arc: unit normal of the circle plane
    radius_mm: float | None = None          # circle / arc only


def edge_preview_info(
    edge: Edge, instance_world_matrix: np.ndarray | None,
) -> EdgePreviewInfo | None:
    """Return a preview summary, or ``None`` for edges we don't handle yet.

    *instance_world_matrix* is a 4×4 homogeneous row-major transform (the same
    ``world_placement_4x4`` value the controller pulls from the viewer). May
    be ``None``, in which case coords are returned in part-local space.
    """
    if edge.polyline is None or len(edge.polyline) < 2:
        return None
    mat = _ensure_matrix(instance_world_matrix)

    endpoint_a = _transform(edge.polyline[0], mat)
    endpoint_b = _transform(edge.polyline[-1], mat)

    if edge.curve_type == CurveType.LINE:
        # The BRep ``length`` is authoritative; if missing, fall back to the
        # straight-line distance (valid for a line edge by definition).
        length_mm = float(edge.length) if edge.length is not None else _dist(
            endpoint_a, endpoint_b,
        )
        return EdgePreviewInfo(
            kind=EdgePreviewKind.LINE,
            length_mm=length_mm,
            endpoint_a=endpoint_a,
            endpoint_b=endpoint_b,
        )

    if edge.curve_type == CurveType.CIRCLE and edge.radius is not None:
        radius = float(edge.radius)
        if radius <= 0.0:
            return None
        length_mm = float(edge.length) if edge.length is not None else 0.0
        circumference = 2.0 * np.pi * radius
        is_closed = (
            circumference > 0.0
            and abs(length_mm - circumference) / circumference < _CLOSED_TOL
        )
        kind = EdgePreviewKind.CIRCLE if is_closed else EdgePreviewKind.ARC

        center_world = (
            _transform(edge.circle_center, mat) if edge.circle_center else None
        )
        mid_world = (
            _transform(edge.mid_point, mat) if edge.mid_point else None
        )
        # The normal is a direction; we pass the translation-stripped matrix
        # so the 3×3 rotation acts on the unit normal and no translation
        # bleeds in (otherwise normals become position-dependent vectors).
        normal_world = (
            _transform_dir(edge.circle_normal, mat) if edge.circle_normal else None
        )

        return EdgePreviewInfo(
            kind=kind,
            length_mm=length_mm,
            endpoint_a=endpoint_a,
            endpoint_b=endpoint_b,
            center=center_world,
            mid_point=mid_world,
            normal=normal_world,
            radius_mm=radius,
        )

    # Ellipse / BSpline / Bezier / hyperbola / parabola / offset / unknown →
    # emit a generic "freeform" preview: the panel can still display the
    # arc-length and topology label, and the viewer can anchor the label
    # at the polyline's arc-length midpoint even though we don't have
    # analytic radius / centre to draw a radial dim.
    length_mm = (
        float(edge.length) if edge.length is not None else _polyline_length(
            edge.polyline, mat,
        )
    )
    if length_mm <= 0.0:
        return None
    mid = (
        _transform(edge.mid_point, mat) if edge.mid_point is not None
        else _polyline_arclength_midpoint(edge.polyline, mat)
    )
    return EdgePreviewInfo(
        kind=EdgePreviewKind.FREEFORM,
        length_mm=length_mm,
        endpoint_a=endpoint_a,
        endpoint_b=endpoint_b,
        mid_point=mid,
    )


def nearest_point_on_edge(
    edge: Edge,
    target_world: Point3,
    instance_world_matrix: np.ndarray | None,
) -> Point3 | None:
    """Return the world-space point on *edge* closest to *target_world*.

    Circular edges (full circles and arcs with analytic center / normal /
    radius) use a closed-form projection — project the target onto the
    circle's plane, walk from the center along the in-plane direction, offset
    by ``radius``. This is exact for any 3D placement and avoids the
    tessellation artefacts the polyline fallback suffers from (off-by-a-few-
    degrees anchor points when two circles are measured against each other).

    For arcs the analytic point is only valid if it falls within the arc's
    angular sweep; we detect that by checking the candidate against the
    tessellated polyline and clamp to the nearest endpoint when the analytic
    point would lie outside the arc.

    LINE and freeform edges continue to use the polyline nearest-on-segment
    sweep (exact for lines; a close approximation for splines / freeform).
    """
    if edge.polyline is None or len(edge.polyline) < 2:
        return None
    mat = _ensure_matrix(instance_world_matrix)

    # Analytic path: circle / arc with full analytic data available.
    if (
        edge.curve_type == CurveType.CIRCLE
        and edge.circle_center is not None
        and edge.circle_normal is not None
        and edge.radius is not None
        and float(edge.radius) > 0.0
    ):
        analytic = _nearest_point_on_circular_edge(edge, target_world, mat)
        if analytic is not None:
            return analytic
        # Fall through to polyline if analytic degenerated (target on axis,
        # etc.) — polyline still yields a deterministic answer.

    return _nearest_point_on_polyline(edge.polyline, target_world, mat)


def nearest_point_on_edge_by_axis(
    edge: Edge,
    target_world: Point3,
    axis: int,
    instance_world_matrix: np.ndarray | None,
) -> Point3 | None:
    """Return the world-space point on *edge* minimizing ``|p[axis] - target[axis]|``.

    Used by the projection-aware anchor pass: when the user switches the
    measurement mode from 3D to ``X`` / ``Y`` / ``Z``, the anchor on each
    edge should slide to the point(s) that minimise the axis-component
    distance (not the 3D distance). Ties are broken by 3D proximity to the
    original target so the answer stays visually close to the free-mode
    anchors.

    * Closed circles get a closed-form answer. If ``target[axis]`` is inside
      the circle's axial range we solve the two θ satisfying
      ``P(θ)[axis] == target[axis]`` and return the one closest in 3D to
      ``target``. Otherwise θ is clamped to the extreme of the range.
    * Arcs fall back to the polyline sweep when the analytic θ lies outside
      the arc's angular sweep (detected by nearest tessellated vertex).
    * Lines and freeform edges use a 1-D linear solve per polyline segment.
    """
    if axis not in (0, 1, 2):
        return None
    if edge.polyline is None or len(edge.polyline) < 2:
        return None
    mat = _ensure_matrix(instance_world_matrix)

    if (
        edge.curve_type == CurveType.CIRCLE
        and edge.circle_center is not None
        and edge.circle_normal is not None
        and edge.radius is not None
        and float(edge.radius) > 0.0
    ):
        result = _nearest_point_on_circular_edge_by_axis(
            edge, target_world, axis, mat,
        )
        if result is not None:
            return result

    return _nearest_point_on_polyline_by_axis(
        edge.polyline, target_world, axis, mat,
    )


def _nearest_point_on_polyline(
    polyline: list[Point3],
    target_world: Point3,
    mat: np.ndarray,
) -> Point3 | None:
    target = np.asarray(target_world, dtype=np.float64)
    best_point: np.ndarray | None = None
    best_d2 = float("inf")
    prev = np.asarray(_transform(polyline[0], mat), dtype=np.float64)
    for i in range(1, len(polyline)):
        curr = np.asarray(_transform(polyline[i], mat), dtype=np.float64)
        cp = _closest_point_on_segment(prev, curr, target)
        d2 = float(np.dot(cp - target, cp - target))
        if d2 < best_d2:
            best_d2 = d2
            best_point = cp
        prev = curr
    if best_point is None:
        return None
    return (float(best_point[0]), float(best_point[1]), float(best_point[2]))


def _nearest_point_on_circular_edge(
    edge: Edge,
    target_world: Point3,
    mat: np.ndarray,
) -> Point3 | None:
    """Exact nearest point on a circle / arc, respecting the arc's extent."""
    assert edge.circle_center is not None  # noqa: S101 — guarded by caller
    assert edge.circle_normal is not None  # noqa: S101
    assert edge.radius is not None  # noqa: S101

    center = np.asarray(_transform(edge.circle_center, mat), dtype=np.float64)
    normal_raw = np.asarray(
        _transform_dir(edge.circle_normal, mat), dtype=np.float64,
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
        # equidistant. Return None so the caller can fall back to polyline
        # (which at least produces a deterministic sample).
        return None
    unit_radial = radial_vec / radial_len
    candidate = center + radius * unit_radial

    # Decide whether *edge* is a closed circle or an arc. Closed circles have
    # the full analytic answer unconditionally; arcs need the candidate to
    # fall within their angular sweep (otherwise the true nearest point is
    # one of the arc endpoints).
    circumference = 2.0 * np.pi * radius
    length_mm = float(edge.length) if edge.length is not None else circumference
    is_closed = (
        circumference > 0.0
        and abs(length_mm - circumference) / circumference < _CLOSED_TOL
    )
    if is_closed:
        return (float(candidate[0]), float(candidate[1]), float(candidate[2]))

    # Arc: use the tessellation to test whether the analytic point lies on
    # the arc. If the candidate is within one polyline-segment of any
    # tessellated vertex we accept it; otherwise the candidate is on the
    # "missing" side of the arc and we clamp to the polyline's nearest point
    # (which for a well-tessellated arc converges to the nearer endpoint).
    poly_world = [
        np.asarray(_transform(p, mat), dtype=np.float64) for p in edge.polyline
    ]
    max_seg_d2 = 0.0
    for i in range(1, len(poly_world)):
        seg_d2 = float(np.dot(poly_world[i] - poly_world[i - 1],
                              poly_world[i] - poly_world[i - 1]))
        max_seg_d2 = max(max_seg_d2, seg_d2)
    # Tolerance slightly larger than one segment so we don't falsely reject a
    # candidate that happens to land halfway between two polyline vertices.
    tol_d2 = max_seg_d2 * 1.25 if max_seg_d2 > 0.0 else 1.0
    nearest_vertex_d2 = min(
        float(np.dot(candidate - v, candidate - v)) for v in poly_world
    )
    if nearest_vertex_d2 <= tol_d2:
        return (float(candidate[0]), float(candidate[1]), float(candidate[2]))

    # Analytic point is outside the arc — fall back to the polyline sweep,
    # which returns the correct clamped endpoint.
    return _nearest_point_on_polyline(edge.polyline, target_world, mat)


def _nearest_point_on_circular_edge_by_axis(
    edge: Edge,
    target_world: Point3,
    axis: int,
    mat: np.ndarray,
) -> Point3 | None:
    """Point on a circle / arc minimising ``|p[axis] - target[axis]|``.

    Uses the in-plane orthonormal basis ``(u, v)`` to write
    ``P(θ)[axis] = C[axis] + r (cos(θ) u[axis] + sin(θ) v[axis])``, which in
    closed form equals ``C[axis] + r α cos(θ − φ)`` with
    ``α = sqrt(u[axis]² + v[axis]²)`` and ``φ = atan2(v[axis], u[axis])``.
    That collapses the problem to a 1-D clamp/solve on the axial value.
    """
    assert edge.circle_center is not None  # noqa: S101 — guarded by caller
    assert edge.circle_normal is not None  # noqa: S101
    assert edge.radius is not None  # noqa: S101

    center_local = edge.circle_center
    normal_local = edge.circle_normal
    center = np.asarray(_transform(center_local, mat), dtype=np.float64)
    normal_raw = np.asarray(_transform_dir(normal_local, mat), dtype=np.float64)
    n_len = float(np.linalg.norm(normal_raw))
    if n_len < 1e-12:
        return None
    normal = normal_raw / n_len
    radius = float(edge.radius)
    target = np.asarray(target_world, dtype=np.float64)

    # Build an orthonormal basis (u, v) in the circle's plane. Pick a helper
    # vector not parallel to the normal so ``cross`` is well-conditioned.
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
        and abs(length_mm - circumference) / circumference < _CLOSED_TOL
    )

    # Degenerate: circle's plane is perpendicular to the axis → every point
    # has the same axial value. Fall back to 3D nearest-to-target so the
    # anchor at least tracks the other feature visually.
    if alpha < 1e-9:
        return _nearest_point_on_circular_edge(edge, target_world, mat)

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
        # Two θ solutions satisfy p[axis] == target_a. Keep both; pick the
        # one whose 3D point is closest to target so the "tie" is broken by
        # visual proximity (matches the free-mode anchor when the ranges
        # overlap).
        delta = float(np.arccos((target_a - c_a) / (radius * alpha)))
        candidates = [phi + delta, phi - delta]

    # Evaluate each candidate and pick the one with smallest 3D distance to
    # target. For arcs we additionally require the candidate to lie inside
    # the angular sweep (checked via the tessellation); if neither does,
    # fall back to the polyline sweep.
    poly_world = [
        np.asarray(_transform(p, mat), dtype=np.float64) for p in edge.polyline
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
        # Arc candidates all lay outside the sweep — fall back to polyline
        # sweep minimising the axial difference, which correctly clamps to
        # an arc endpoint.
        return _nearest_point_on_polyline_by_axis(
            edge.polyline, target_world, axis, mat,
        )
    return (float(best[0]), float(best[1]), float(best[2]))


def _nearest_point_on_polyline_by_axis(
    polyline: list[Point3],
    target_world: Point3,
    axis: int,
    mat: np.ndarray,
) -> Point3 | None:
    """Sweep the polyline, minimising ``|segment_point[axis] - target[axis]|``.

    Ties (segments whose entire extent yields the same minimum, e.g. zero
    when the target's axial value lies between the segment's endpoints)
    are broken by minimum 3D distance to target so the result stays
    visually close to free-mode anchors.
    """
    target = np.asarray(target_world, dtype=np.float64)
    target_a = float(target[axis])
    best: np.ndarray | None = None
    best_axial = float("inf")
    best_3d = float("inf")
    prev = np.asarray(_transform(polyline[0], mat), dtype=np.float64)
    for i in range(1, len(polyline)):
        curr = np.asarray(_transform(polyline[i], mat), dtype=np.float64)
        # Find t ∈ [0, 1] on segment [prev, curr] minimising |p[axis] - target_a|.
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
# Internal helpers (kept private — the domain API is just the two functions
# above + the two dataclass / enum types).
# ---------------------------------------------------------------------------

def _ensure_matrix(mat: np.ndarray | None) -> np.ndarray:
    if mat is None:
        return np.eye(4, dtype=np.float64)
    return np.asarray(mat, dtype=np.float64).reshape(4, 4)


def _transform(pt: Point3, mat: np.ndarray) -> Point3:
    v = mat @ np.array([float(pt[0]), float(pt[1]), float(pt[2]), 1.0])
    return (float(v[0]), float(v[1]), float(v[2]))


def _transform_dir(vec: Point3, mat: np.ndarray) -> Point3:
    # 3×3 rotation part only; no translation and no perspective row.
    v = mat[:3, :3] @ np.array(
        [float(vec[0]), float(vec[1]), float(vec[2])], dtype=np.float64,
    )
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return (float(vec[0]), float(vec[1]), float(vec[2]))
    return (float(v[0] / n), float(v[1] / n), float(v[2] / n))


def _dist(a: Point3, b: Point3) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return (dx * dx + dy * dy + dz * dz) ** 0.5


def _polyline_length(polyline: list[Point3], mat: np.ndarray) -> float:
    """Sum of segment lengths — a close approximation of the curve's arc length."""
    total = 0.0
    prev = _transform(polyline[0], mat)
    for i in range(1, len(polyline)):
        curr = _transform(polyline[i], mat)
        total += _dist(prev, curr)
        prev = curr
    return total


def _polyline_arclength_midpoint(
    polyline: list[Point3], mat: np.ndarray,
) -> Point3 | None:
    """World-space point at arc-length ``total/2`` along the polyline.

    Walks the cumulative segment lengths and linearly interpolates
    inside the segment that straddles the half-length mark. Arc-length
    sampling in the extractor makes this a close approximation of the
    true curve midpoint even for heavily non-uniform freeform curves.
    """
    if len(polyline) < 2:
        return None
    total = _polyline_length(polyline, mat)
    if total <= 0.0:
        return None
    target = total / 2.0
    acc = 0.0
    prev = _transform(polyline[0], mat)
    for i in range(1, len(polyline)):
        curr = _transform(polyline[i], mat)
        seg = _dist(prev, curr)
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
    """Closest point to *p* on the segment [a, b]. Clamped to the endpoints."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-18:
        return a
    t = float(np.dot(p - a, ab) / denom)
    t = max(0.0, min(1.0, t))
    return a + t * ab
