"""Edge classification + metrics for single-click edge measurement previews.

When the user clicks a single edge while measurement mode is active, the UI
wants to show an immediate preview: *what* this edge is (line / arc / closed
circle / freeform) and the primary numeric value for that kind (length /
radius / diameter). This module centralises that classification so the
controller, the panel, and the 3D viewer all consume the same authoritative
summary built from the same raw :class:`~robotics_olp.domain.model.brep_model.Edge`.

A second entry point, :func:`nearest_point_on_edge`, powers the "upgrade"
path: once an edge preview is live, clicking a second feature collapses the
preview into a regular distance measurement anchored at the *nearest point
on the edge* to that second feature. Circular edges use a closed-form
analytic path; lines and freeform edges use a polyline sweep.

A third entry point, :func:`nearest_point_on_edge_by_axis`, powers the
projection-aware anchor slide used when the user switches the measurement
mode from 3D to X / Y / Z.

The heavy-lift algorithms live in :mod:`edge_nearest_point`; this module is
the public domain API.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import CurveType, Edge
from robotics_olp.domain.services.edge_farthest_point import (
    farthest_pair_on_polylines,
    farthest_pair_on_polylines_by_axis,
    farthest_point_on_circular_edge,
    farthest_point_on_circular_edge_by_axis,
    farthest_point_on_polyline,
    farthest_point_on_polyline_by_axis,
)
from robotics_olp.domain.services.edge_nearest_point import (
    CLOSED_TOL,
    ensure_matrix,
    nearest_point_on_circular_edge,
    nearest_point_on_circular_edge_by_axis,
    nearest_point_on_polyline,
    nearest_point_on_polyline_by_axis,
    polyline_arclength_midpoint,
    polyline_length,
    transform,
    transform_dir,
)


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
    before returning. ``center`` / ``mid_point`` / ``normal`` / ``radius``
    are only populated for :attr:`EdgePreviewKind.ARC` and
    :attr:`EdgePreviewKind.CIRCLE`; ``endpoint_a`` / ``endpoint_b`` are
    always set (from the polyline) so the viewer can draw a straight dim
    line for LINE edges or leader extensions for arcs.
    """

    kind: EdgePreviewKind
    length_mm: float
    endpoint_a: Point3
    endpoint_b: Point3
    center: Point3 | None = None
    mid_point: Point3 | None = None
    normal: Point3 | None = None
    radius_mm: float | None = None


def edge_preview_info(
    edge: Edge, instance_world_matrix: np.ndarray | None,
) -> EdgePreviewInfo | None:
    """Return a preview summary, or ``None`` for edges that can't be classified.

    *instance_world_matrix* is a 4×4 homogeneous row-major transform (the
    same ``world_placement_4x4`` value the controller pulls from the
    viewer). May be ``None``, in which case coords are returned in
    part-local space.
    """
    if edge.polyline is None or len(edge.polyline) < 2:
        return None
    mat = ensure_matrix(instance_world_matrix)

    endpoint_a = transform(edge.polyline[0], mat)
    endpoint_b = transform(edge.polyline[-1], mat)

    if edge.curve_type == CurveType.LINE:
        length_mm = (
            float(edge.length) if edge.length is not None
            else _dist(endpoint_a, endpoint_b)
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
            and abs(length_mm - circumference) / circumference < CLOSED_TOL
        )
        kind = EdgePreviewKind.CIRCLE if is_closed else EdgePreviewKind.ARC

        center_world = (
            transform(edge.circle_center, mat) if edge.circle_center else None
        )
        mid_world = (
            transform(edge.mid_point, mat) if edge.mid_point else None
        )
        # Normals are directions; pass the rotation-only block so no
        # translation bleeds in (otherwise normals become position-
        # dependent vectors).
        normal_world = (
            transform_dir(edge.circle_normal, mat) if edge.circle_normal else None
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

    # Ellipse / BSpline / Bezier / hyperbola / parabola / offset / unknown
    # → emit a generic "freeform" preview: the panel can still display the
    # arc length and topology label, and the viewer can anchor the label
    # at the polyline's arc-length midpoint even though we don't have
    # analytic radius / centre to draw a radial dim.
    length_mm = (
        float(edge.length) if edge.length is not None
        else polyline_length(edge.polyline, mat)
    )
    if length_mm <= 0.0:
        return None
    mid = (
        transform(edge.mid_point, mat) if edge.mid_point is not None
        else polyline_arclength_midpoint(edge.polyline, mat)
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

    Circular edges (full circles and arcs with analytic centre / normal /
    radius) use a closed-form projection: project the target onto the
    circle's plane, walk from the centre along the in-plane direction,
    offset by ``radius``. This is exact for any 3D placement and avoids
    the tessellation artefacts the polyline fallback suffers from (off-
    by-a-few-degrees anchor points when two circles are measured against
    each other).

    For arcs the analytic point is only valid if it falls within the
    arc's angular sweep; when it doesn't, the polyline sweep is used as
    a clamp-to-endpoint fallback.

    LINE and freeform edges continue to use the polyline nearest-on-
    segment sweep (exact for lines, a close approximation for splines
    and freeform).
    """
    if edge.polyline is None or len(edge.polyline) < 2:
        return None
    mat = ensure_matrix(instance_world_matrix)

    if (
        edge.curve_type == CurveType.CIRCLE
        and edge.circle_center is not None
        and edge.circle_normal is not None
        and edge.radius is not None
        and float(edge.radius) > 0.0
    ):
        analytic = nearest_point_on_circular_edge(edge, target_world, mat)
        if analytic is not None:
            return analytic
        # Degenerate case (target on axis) → fall through to polyline.

    return nearest_point_on_polyline(edge.polyline, target_world, mat)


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
    distance (not the 3D distance). Ties are broken by 3D proximity to
    the original target so the answer stays visually close to the free-
    mode anchors.

    * Closed circles get a closed-form answer. If ``target[axis]`` is
      inside the circle's axial range we solve the two θ satisfying
      ``P(θ)[axis] == target[axis]`` and return the one closest in 3D
      to ``target``. Otherwise θ is clamped to the extreme of the range.
    * Arcs fall back to the polyline sweep when the analytic θ lies
      outside the arc's angular sweep.
    * Lines and freeform edges use a 1-D linear solve per polyline
      segment.
    """
    if axis not in (0, 1, 2):
        return None
    if edge.polyline is None or len(edge.polyline) < 2:
        return None
    mat = ensure_matrix(instance_world_matrix)

    if (
        edge.curve_type == CurveType.CIRCLE
        and edge.circle_center is not None
        and edge.circle_normal is not None
        and edge.radius is not None
        and float(edge.radius) > 0.0
    ):
        result = nearest_point_on_circular_edge_by_axis(
            edge, target_world, axis, mat,
        )
        if result is not None:
            return result

    return nearest_point_on_polyline_by_axis(
        edge.polyline, target_world, axis, mat,
    )


def _is_analytic_circle(edge: Edge) -> bool:
    """True iff *edge* carries the analytic circle / arc fields we need."""
    return (
        edge.curve_type == CurveType.CIRCLE
        and edge.circle_center is not None
        and edge.circle_normal is not None
        and edge.radius is not None
        and float(edge.radius) > 0.0
    )


def farthest_point_on_edge(
    edge: Edge,
    target_world: Point3,
    instance_world_matrix: np.ndarray | None,
) -> Point3 | None:
    """World-space point on *edge* **farthest** from *target_world* in 3D.

    Circular edges use an analytic closed-form (antipode of the target's
    radial projection), matching the precision of the MIN path. Lines
    and freeform edges use a polyline-vertex sweep — exact for the
    tessellation since the maximum of a continuous distance function
    over a discretised curve is always attained at a vertex.
    """
    if edge.polyline is None or len(edge.polyline) < 2:
        return None
    mat = ensure_matrix(instance_world_matrix)
    if _is_analytic_circle(edge):
        analytic = farthest_point_on_circular_edge(edge, target_world, mat)
        if analytic is not None:
            return analytic
        # Degenerate (target on axis) → fall through to polyline.
    return farthest_point_on_polyline(edge.polyline, target_world, mat)


def farthest_point_on_edge_by_axis(
    edge: Edge,
    target_world: Point3,
    axis: int,
    instance_world_matrix: np.ndarray | None,
) -> Point3 | None:
    """World-space point on *edge* maximising ``|p[axis] - target[axis]|``."""
    if axis not in (0, 1, 2):
        return None
    if edge.polyline is None or len(edge.polyline) < 2:
        return None
    mat = ensure_matrix(instance_world_matrix)
    if _is_analytic_circle(edge):
        analytic = farthest_point_on_circular_edge_by_axis(
            edge, target_world, axis, mat,
        )
        if analytic is not None:
            return analytic
    return farthest_point_on_polyline_by_axis(
        edge.polyline, target_world, axis, mat,
    )


def _farthest_on_edge_helper(
    edge: Edge, target: Point3, mat: np.ndarray,
) -> Point3 | None:
    """Dispatch to analytic (circles) or polyline (lines / freeform)."""
    if _is_analytic_circle(edge):
        analytic = farthest_point_on_circular_edge(edge, target, mat)
        if analytic is not None:
            return analytic
    return farthest_point_on_polyline(edge.polyline, target, mat)


def _farthest_on_edge_by_axis_helper(
    edge: Edge, target: Point3, axis: int, mat: np.ndarray,
) -> Point3 | None:
    if _is_analytic_circle(edge):
        analytic = farthest_point_on_circular_edge_by_axis(
            edge, target, axis, mat,
        )
        if analytic is not None:
            return analytic
    return farthest_point_on_polyline_by_axis(edge.polyline, target, axis, mat)


def farthest_pair_on_edges(
    edge_a: Edge,
    edge_b: Edge,
    mat_a: np.ndarray | None,
    mat_b: np.ndarray | None,
) -> tuple[Point3, Point3] | None:
    """Farthest pair of world points between two edges (3D).

    Seeds a ping-pong refinement from the polyline brute-force result.
    Each step uses the analytic farthest-on-circle solution when the
    edge is circular, so pairs of circles / arcs converge to the exact
    antipodal extremum (MIN-equivalent precision) instead of snapping
    to the nearest tessellated vertex — which is why the user saw
    ``19.05 + 2·r − 0.15 mm`` instead of the true ``19.05 + 2·r``.
    """
    if (
        edge_a.polyline is None or len(edge_a.polyline) < 2
        or edge_b.polyline is None or len(edge_b.polyline) < 2
    ):
        return None
    m_a = ensure_matrix(mat_a)
    m_b = ensure_matrix(mat_b)
    seed = farthest_pair_on_polylines(edge_a.polyline, edge_b.polyline, m_a, m_b)
    if seed is None:
        return None
    if not (_is_analytic_circle(edge_a) or _is_analytic_circle(edge_b)):
        return seed
    pa, pb = seed
    # Ping-pong: 8 iterations is plenty — analytic farthest on a circle
    # converges in 2–3 steps for a wide range of relative placements.
    for _ in range(8):
        new_pa = _farthest_on_edge_helper(edge_a, pb, m_a) or pa
        new_pb = _farthest_on_edge_helper(edge_b, new_pa, m_b) or pb
        moved = (
            (new_pa[0] - pa[0]) ** 2
            + (new_pa[1] - pa[1]) ** 2
            + (new_pa[2] - pa[2]) ** 2
            + (new_pb[0] - pb[0]) ** 2
            + (new_pb[1] - pb[1]) ** 2
            + (new_pb[2] - pb[2]) ** 2
        )
        pa, pb = new_pa, new_pb
        if moved < 1e-12:
            break
    return (pa, pb)


def farthest_pair_on_edges_by_axis(
    edge_a: Edge,
    edge_b: Edge,
    axis: int,
    mat_a: np.ndarray | None,
    mat_b: np.ndarray | None,
) -> tuple[Point3, Point3] | None:
    """Farthest pair between two edges maximising ``|a[axis] - b[axis]|``.

    The optimum pair always sits at the *signed* axial extremes of the
    two edges — one at its axial min, the other at its axial max. We
    extract each signed extreme by reusing the single-edge axial-
    farthest helper with large ``±`` axial targets (analytic for
    circles, polyline sweep otherwise), then return whichever diagonal
    has the bigger axial span. Replaces an older ping-pong refinement
    that could settle on a local max when the two axial sweeps overlap.
    """
    if axis not in (0, 1, 2):
        return None
    if (
        edge_a.polyline is None or len(edge_a.polyline) < 2
        or edge_b.polyline is None or len(edge_b.polyline) < 2
    ):
        return None
    m_a = ensure_matrix(mat_a)
    m_b = ensure_matrix(mat_b)
    big = 1e9
    t_lo_l = [0.0, 0.0, 0.0]
    t_hi_l = [0.0, 0.0, 0.0]
    t_lo_l[axis] = -big
    t_hi_l[axis] = big
    t_lo: Point3 = (t_lo_l[0], t_lo_l[1], t_lo_l[2])
    t_hi: Point3 = (t_hi_l[0], t_hi_l[1], t_hi_l[2])
    a_hi = _farthest_on_edge_by_axis_helper(edge_a, t_lo, axis, m_a)
    a_lo = _farthest_on_edge_by_axis_helper(edge_a, t_hi, axis, m_a)
    b_hi = _farthest_on_edge_by_axis_helper(edge_b, t_lo, axis, m_b)
    b_lo = _farthest_on_edge_by_axis_helper(edge_b, t_hi, axis, m_b)
    if a_hi is None or a_lo is None or b_hi is None or b_lo is None:
        return None
    d1 = abs(a_hi[axis] - b_lo[axis])
    d2 = abs(b_hi[axis] - a_lo[axis])
    return (a_hi, b_lo) if d1 >= d2 else (a_lo, b_hi)


def _dist(a: Point3, b: Point3) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return (dx * dx + dy * dy + dz * dz) ** 0.5
