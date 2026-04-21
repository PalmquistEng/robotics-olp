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


def _dist(a: Point3, b: Point3) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return (dx * dx + dy * dy + dz * dz) ** 0.5
