"""Farthest-point algorithms for :mod:`edge_measurement`.

Sibling to :mod:`edge_nearest_point`. Two families:

* ``farthest_point_on_circular_edge`` / ``..._by_axis`` — analytic
  closed-form farthest point on a circle or arc. Mirrors the nearest-
  point circle helpers so MIN and MAX have matching precision.
* ``farthest_point_on_polyline`` / ``..._by_axis`` — brute-force
  vertex sweep for lines and freeform edges. For discretised curves
  the maximum is always attained at a polyline vertex, so this is
  exact for the tessellation.

Plus :func:`farthest_pair_on_polylines` and the axial variant, used
as seeds for the analytic ping-pong refinement in
:func:`~robotics_olp.domain.services.edge_measurement.farthest_pair_on_edges`.
"""

from __future__ import annotations

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import Edge
from robotics_olp.domain.services.edge_nearest_point import (
    CLOSED_TOL,
    transform,
    transform_dir,
)


# ---------------------------------------------------------------------------
# Polyline-sweep farthest-point (lines + freeform edges)
# ---------------------------------------------------------------------------

def farthest_point_on_polyline(
    polyline: list[Point3], target_world: Point3, mat: np.ndarray,
) -> Point3 | None:
    """Point on *polyline* that is farthest from *target_world* in 3D."""
    target = np.asarray(target_world, dtype=np.float64)
    best: np.ndarray | None = None
    best_d2 = -1.0
    for p in polyline:
        w = np.asarray(transform(p, mat), dtype=np.float64)
        d2 = float(np.dot(w - target, w - target))
        if d2 > best_d2:
            best_d2, best = d2, w
    if best is None:
        return None
    return (float(best[0]), float(best[1]), float(best[2]))


def farthest_point_on_polyline_by_axis(
    polyline: list[Point3], target_world: Point3, axis: int, mat: np.ndarray,
) -> Point3 | None:
    """Point on *polyline* maximising ``|p[axis] - target[axis]|``.

    Ties broken by minimum 3D distance so the anchor stays visually
    close to the free-mode pick.
    """
    target = np.asarray(target_world, dtype=np.float64)
    target_a = float(target[axis])
    best: np.ndarray | None = None
    best_axial = -1.0
    best_3d = float("inf")
    for p in polyline:
        w = np.asarray(transform(p, mat), dtype=np.float64)
        axial = abs(float(w[axis]) - target_a)
        d3 = float(np.dot(w - target, w - target))
        if axial > best_axial + 1e-12 or (
            abs(axial - best_axial) <= 1e-12 and d3 < best_3d
        ):
            best_axial, best_3d, best = axial, d3, w
    if best is None:
        return None
    return (float(best[0]), float(best[1]), float(best[2]))


def farthest_pair_on_polylines(
    polyline_a: list[Point3], polyline_b: list[Point3],
    mat_a: np.ndarray, mat_b: np.ndarray,
) -> tuple[Point3, Point3] | None:
    """Vertex pair (a_i, b_j) maximising 3D distance between the two curves."""
    if not polyline_a or not polyline_b:
        return None
    aw = [np.asarray(transform(p, mat_a), dtype=np.float64) for p in polyline_a]
    bw = [np.asarray(transform(p, mat_b), dtype=np.float64) for p in polyline_b]
    best: tuple[np.ndarray, np.ndarray] | None = None
    best_d2 = -1.0
    for a in aw:
        for b in bw:
            dv = a - b
            d2 = float(np.dot(dv, dv))
            if d2 > best_d2:
                best_d2, best = d2, (a, b)
    if best is None:
        return None
    a, b = best
    return (
        (float(a[0]), float(a[1]), float(a[2])),
        (float(b[0]), float(b[1]), float(b[2])),
    )


def farthest_pair_on_polylines_by_axis(
    polyline_a: list[Point3], polyline_b: list[Point3], axis: int,
    mat_a: np.ndarray, mat_b: np.ndarray,
) -> tuple[Point3, Point3] | None:
    """Vertex pair maximising ``|a[axis] - b[axis]|`` (ties → min 3D)."""
    if not polyline_a or not polyline_b:
        return None
    aw = [np.asarray(transform(p, mat_a), dtype=np.float64) for p in polyline_a]
    bw = [np.asarray(transform(p, mat_b), dtype=np.float64) for p in polyline_b]
    best: tuple[np.ndarray, np.ndarray] | None = None
    best_axial = -1.0
    best_3d = float("inf")
    for a in aw:
        for b in bw:
            axial = abs(float(a[axis]) - float(b[axis]))
            dv = a - b
            d3 = float(np.dot(dv, dv))
            if axial > best_axial + 1e-12 or (
                abs(axial - best_axial) <= 1e-12 and d3 < best_3d
            ):
                best_axial, best_3d, best = axial, d3, (a, b)
    if best is None:
        return None
    a, b = best
    return (
        (float(a[0]), float(a[1]), float(a[2])),
        (float(b[0]), float(b[1]), float(b[2])),
    )


# ---------------------------------------------------------------------------
# Circular-edge analytic farthest-point
#
# Mirror of :func:`nearest_point_on_circular_edge`: the farthest point on a
# circle from an arbitrary target is the antipode of the target's radial
# projection. For arcs the analytic point only counts if it lies within the
# arc's angular sweep, otherwise the farthest point is one of the arc's
# endpoints (whichever is farther from the target).
# ---------------------------------------------------------------------------

def _circle_polyline_world(
    edge: Edge, mat: np.ndarray,
) -> tuple[list[np.ndarray], float]:
    """Pre-computed world polyline + worst-case segment length² tolerance."""
    poly_world = [
        np.asarray(transform(p, mat), dtype=np.float64) for p in edge.polyline
    ]
    max_seg_d2 = 0.0
    for i in range(1, len(poly_world)):
        d = poly_world[i] - poly_world[i - 1]
        max_seg_d2 = max(max_seg_d2, float(np.dot(d, d)))
    tol_d2 = max_seg_d2 * 1.25 if max_seg_d2 > 0.0 else 1.0
    return poly_world, tol_d2


def farthest_point_on_circular_edge(
    edge: Edge, target_world: Point3, mat: np.ndarray,
) -> Point3 | None:
    """Exact farthest point on a circle / arc from *target_world*."""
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
        # Target on the circle's axis → all points equidistant, no
        # unique farthest. Defer to polyline fallback via the caller.
        return None
    unit_radial = radial_vec / radial_len
    # Antipode of the in-plane radial projection of the target.
    candidate = center - radius * unit_radial

    circumference = 2.0 * np.pi * radius
    length_mm = float(edge.length) if edge.length is not None else circumference
    is_closed = (
        circumference > 0.0
        and abs(length_mm - circumference) / circumference < CLOSED_TOL
    )
    if is_closed:
        return (float(candidate[0]), float(candidate[1]), float(candidate[2]))

    # Arc: accept the analytic candidate only if it's within one
    # polyline-segment of a tessellated vertex (i.e. inside the sweep).
    poly_world, tol_d2 = _circle_polyline_world(edge, mat)
    nearest_vertex_d2 = min(
        float(np.dot(candidate - v, candidate - v)) for v in poly_world
    )
    if nearest_vertex_d2 <= tol_d2:
        return (float(candidate[0]), float(candidate[1]), float(candidate[2]))

    # Outside sweep → farthest point is the more-distant endpoint.
    start = poly_world[0]
    end = poly_world[-1]
    d_start = float(np.dot(start - target, start - target))
    d_end = float(np.dot(end - target, end - target))
    pt = start if d_start >= d_end else end
    return (float(pt[0]), float(pt[1]), float(pt[2]))


def farthest_point_on_circular_edge_by_axis(
    edge: Edge, target_world: Point3, axis: int, mat: np.ndarray,
) -> Point3 | None:
    """Point on a circle / arc maximising ``|p[axis] - target[axis]|``.

    Uses the same ``C[axis] + r α cos(θ − φ)`` identity as the nearest
    variant; the maximum of ``|P[axis] − target[axis]|`` is reached at
    one of the two extremes ``C[axis] ± r α``. We pick whichever is
    farther from ``target[axis]`` and, for arcs, clamp to an endpoint
    when the analytic θ falls outside the sweep.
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
    v = np.cross(normal, u)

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

    if alpha < 1e-9:
        # Circle plane is perpendicular to the axis — every point has
        # the same axial value. Degenerate: fall back to 3D farthest so
        # the anchor stays visually meaningful.
        return farthest_point_on_circular_edge(edge, target_world, mat)

    phi = float(np.arctan2(v_a, u_a))
    lo_a = c_a - radius * alpha
    hi_a = c_a + radius * alpha
    d_hi = abs(hi_a - target_a)
    d_lo = abs(lo_a - target_a)
    theta = phi if d_hi >= d_lo else phi + np.pi
    candidate = center + radius * (np.cos(theta) * u + np.sin(theta) * v)

    if is_closed:
        return (float(candidate[0]), float(candidate[1]), float(candidate[2]))

    poly_world, tol_d2 = _circle_polyline_world(edge, mat)
    nearest_vertex_d2 = min(
        float(np.dot(candidate - pv, candidate - pv)) for pv in poly_world
    )
    if nearest_vertex_d2 <= tol_d2:
        return (float(candidate[0]), float(candidate[1]), float(candidate[2]))

    # Outside sweep → whichever endpoint has the greater axial delta.
    start = poly_world[0]
    end = poly_world[-1]
    d_start = abs(float(start[axis]) - target_a)
    d_end = abs(float(end[axis]) - target_a)
    pt = start if d_start >= d_end else end
    return (float(pt[0]), float(pt[1]), float(pt[2]))
