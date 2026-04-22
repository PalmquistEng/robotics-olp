"""Unit tests for edge-measurement classification and nearest-point routines.

Covers :mod:`robotics_olp.domain.services.edge_measurement`:

* :func:`edge_preview_info` — classify a picked edge (LINE / ARC / CIRCLE)
  and compute the preview values (length, radius) the UI panel and the 3D
  viewer both read from.
* :func:`nearest_point_on_edge` — closed-form nearest-point projection for
  circular edges, polyline sweep for everything else.
* :func:`nearest_point_on_edge_by_axis` — projection-aware anchor slide
  when the user switches to an X / Y / Z projected measurement.

Tests use synthetic ``Edge`` pydantic models so they run without OCC.
"""

from __future__ import annotations

import math

import numpy as np

from robotics_olp.domain.model.brep_model import CurveType, Edge
from robotics_olp.domain.services.edge_measurement import (
    EdgePreviewKind,
    edge_preview_info,
    nearest_point_on_edge,
    nearest_point_on_edge_by_axis,
)


def _approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def _vec_approx(v, w, tol: float = 1e-9) -> bool:
    return all(_approx(float(v[i]), float(w[i]), tol) for i in range(3))


def _line(p0, p1, *, length: float | None = None) -> Edge:
    return Edge(
        occ_index=0,
        polyline=[p0, p1],
        curve_type=CurveType.LINE,
        length=length,
    )


def _tessellate_circle_xy(
    center: tuple[float, float, float],
    radius: float,
    *,
    start_deg: float = 0.0,
    end_deg: float = 360.0,
    steps: int = 64,
) -> list[tuple[float, float, float]]:
    """Dense tessellation of an arc / circle in the z = center.z plane."""
    cx, cy, cz = center
    pts: list[tuple[float, float, float]] = []
    for i in range(steps + 1):
        t = start_deg + (end_deg - start_deg) * (i / steps)
        rad = math.radians(t)
        pts.append(
            (cx + radius * math.cos(rad),
             cy + radius * math.sin(rad),
             cz),
        )
    return pts


def _circle_edge(
    center: tuple[float, float, float],
    radius: float,
    *,
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0),
    closed: bool = True,
    arc_end_deg: float = 360.0,
) -> Edge:
    """Synthetic circle (or arc) edge in its analytic + polyline form."""
    if closed:
        polyline = _tessellate_circle_xy(center, radius)
        length = 2.0 * math.pi * radius
    else:
        polyline = _tessellate_circle_xy(
            center, radius, start_deg=0.0, end_deg=arc_end_deg, steps=64,
        )
        length = 2.0 * math.pi * radius * (arc_end_deg / 360.0)

    # Midpoint along the tessellation (matches how the real BRep returns it)
    mid = polyline[len(polyline) // 2]

    return Edge(
        occ_index=0,
        polyline=polyline,
        curve_type=CurveType.CIRCLE,
        length=length,
        radius=radius,
        mid_point=mid,
        circle_center=center,
        circle_normal=normal,
    )


class TestEdgePreviewInfoLine:
    """LINE edges produce an ``EdgePreviewKind.LINE`` preview."""

    def test_line_length_from_field(self):
        edge = _line((0.0, 0.0, 0.0), (3.0, 4.0, 0.0), length=5.0)
        info = edge_preview_info(edge, None)
        assert info is not None
        assert info.kind == EdgePreviewKind.LINE
        assert _approx(info.length_mm, 5.0)
        assert info.radius_mm is None
        assert info.center is None
        assert _vec_approx(info.endpoint_a, (0.0, 0.0, 0.0))
        assert _vec_approx(info.endpoint_b, (3.0, 4.0, 0.0))

    def test_line_length_fallback_to_endpoint_distance(self):
        # No analytic length available — fall back to the straight-line
        # distance between the polyline endpoints.
        edge = _line((0.0, 0.0, 0.0), (0.0, 0.0, 10.0))
        info = edge_preview_info(edge, None)
        assert info is not None
        assert info.kind == EdgePreviewKind.LINE
        assert _approx(info.length_mm, 10.0)

    def test_line_endpoints_transformed_by_instance_matrix(self):
        edge = _line((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), length=1.0)
        # Translate by (10, 20, 30); length must stay 1 mm.
        mat = np.eye(4)
        mat[0, 3], mat[1, 3], mat[2, 3] = 10.0, 20.0, 30.0
        info = edge_preview_info(edge, mat)
        assert info is not None
        assert _vec_approx(info.endpoint_a, (10.0, 20.0, 30.0), tol=1e-9)
        assert _vec_approx(info.endpoint_b, (11.0, 20.0, 30.0), tol=1e-9)
        assert _approx(info.length_mm, 1.0)


class TestEdgePreviewInfoCircleAndArc:
    """CIRCLE edges split into closed circles vs arcs."""

    def test_closed_circle(self):
        edge = _circle_edge((1.0, 2.0, 3.0), 5.0, closed=True)
        info = edge_preview_info(edge, None)
        assert info is not None
        assert info.kind == EdgePreviewKind.CIRCLE
        assert info.radius_mm is not None
        assert _approx(info.radius_mm, 5.0)
        assert _approx(info.length_mm, 2.0 * math.pi * 5.0, tol=1e-6)
        assert info.center is not None
        assert _vec_approx(info.center, (1.0, 2.0, 3.0), tol=1e-9)
        assert info.normal is not None
        assert _vec_approx(info.normal, (0.0, 0.0, 1.0), tol=1e-9)

    def test_arc_below_tolerance_classifies_as_arc(self):
        # Half circle (180°) — well below the closed-circle tolerance.
        edge = _circle_edge(
            (0.0, 0.0, 0.0), 5.0, closed=False, arc_end_deg=180.0,
        )
        info = edge_preview_info(edge, None)
        assert info is not None
        assert info.kind == EdgePreviewKind.ARC
        assert _approx(info.length_mm, math.pi * 5.0, tol=1e-6)
        assert info.radius_mm is not None
        assert _approx(info.radius_mm, 5.0)

    def test_near_closed_within_tolerance_still_circle(self):
        # Kernel rounding: a full circle whose length misses 2πr by <0.5%
        # must still classify as CLOSED (the _CLOSED_TOL is 5e-3).
        r = 10.0
        true_len = 2.0 * math.pi * r
        edge = Edge(
            occ_index=0,
            polyline=_tessellate_circle_xy((0.0, 0.0, 0.0), r),
            curve_type=CurveType.CIRCLE,
            length=true_len * (1.0 - 1e-3),  # 0.1% short → within tol
            radius=r,
            mid_point=(r, 0.0, 0.0),
            circle_center=(0.0, 0.0, 0.0),
            circle_normal=(0.0, 0.0, 1.0),
        )
        info = edge_preview_info(edge, None)
        assert info is not None
        assert info.kind == EdgePreviewKind.CIRCLE

    def test_zero_radius_rejects(self):
        edge = Edge(
            occ_index=0,
            polyline=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
            curve_type=CurveType.CIRCLE,
            length=0.0,
            radius=0.0,
            circle_center=(0.0, 0.0, 0.0),
            circle_normal=(0.0, 0.0, 1.0),
        )
        assert edge_preview_info(edge, None) is None

    def test_circle_with_translation_transforms_center(self):
        edge = _circle_edge((0.0, 0.0, 0.0), 3.0, closed=True)
        mat = np.eye(4)
        mat[0, 3] = 5.0
        info = edge_preview_info(edge, mat)
        assert info is not None
        assert info.center is not None
        assert _vec_approx(info.center, (5.0, 0.0, 0.0), tol=1e-9)

    def test_circle_normal_is_unit_after_transform(self):
        edge = _circle_edge((0.0, 0.0, 0.0), 2.0, closed=True)
        # 90° rotation about X: Z-normal becomes −Y.
        c, s = math.cos(math.pi / 2.0), math.sin(math.pi / 2.0)
        mat = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c, -s, 0.0],
            [0.0, s, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        info = edge_preview_info(edge, mat)
        assert info is not None
        assert info.normal is not None
        assert _approx(math.hypot(info.normal[0],
                                  math.hypot(info.normal[1], info.normal[2])),
                       1.0, tol=1e-9)
        assert _vec_approx(info.normal, (0.0, -1.0, 0.0), tol=1e-9)


class TestEdgePreviewInfoRejections:
    """Cases where ``edge_preview_info`` falls through to the no-preview path."""

    def test_bspline_returns_freeform_preview(self):
        """BSpline / freeform edges classify as FREEFORM and expose arc length."""
        edge = Edge(
            occ_index=0,
            polyline=[
                (0.0, 0.0, 0.0),
                (1.0, 1.0, 0.0),
                (2.0, 0.0, 0.0),
                (3.0, -1.0, 0.0),
                (4.0, 0.0, 0.0),
            ],
            curve_type=CurveType.BSPLINE,
            length=6.0,
        )
        info = edge_preview_info(edge, None)
        assert info is not None
        assert info.kind == EdgePreviewKind.FREEFORM
        assert math.isclose(info.length_mm, 6.0, abs_tol=1e-9)
        # Mid-point should be populated for panel rendering; arc-length
        # midpoint of this symmetric W polyline lies near (2, 0, 0).
        assert info.mid_point is not None
        assert _vec_approx(info.mid_point, (2.0, 0.0, 0.0), tol=1e-6)

    def test_short_polyline_returns_none(self):
        edge = Edge(occ_index=0, polyline=[(0.0, 0.0, 0.0)],
                    curve_type=CurveType.LINE)
        assert edge_preview_info(edge, None) is None

    def test_circle_without_radius_falls_back_to_length_preview(self):
        # A CIRCLE classification without a usable radius shouldn't
        # disable the preview entirely — we can still report the
        # polyline length, so the user at least sees *something* in
        # the panel instead of a silent no-op selection.
        edge = Edge(
            occ_index=0,
            polyline=_tessellate_circle_xy((0.0, 0.0, 0.0), 1.0),
            curve_type=CurveType.CIRCLE,
            length=2.0 * math.pi,
            radius=None,
            circle_center=(0.0, 0.0, 0.0),
            circle_normal=(0.0, 0.0, 1.0),
        )
        info = edge_preview_info(edge, None)
        assert info is not None
        assert info.kind == EdgePreviewKind.FREEFORM
        assert math.isclose(info.length_mm, 2.0 * math.pi, abs_tol=1e-9)
        assert info.radius_mm is None


class TestEdgePreviewInfoFreeform:
    """Freeform (BSpline / Bezier / offset / other) edges."""

    def test_length_falls_back_to_polyline_when_unset(self):
        # No ``length`` field on the edge → ``edge_preview_info`` must
        # synthesise it from the polyline so the panel still shows a
        # value for freeform edges.
        edge = Edge(
            occ_index=0,
            polyline=[(0.0, 0.0, 0.0), (3.0, 4.0, 0.0), (3.0, 4.0, 12.0)],
            curve_type=CurveType.BSPLINE,
        )
        info = edge_preview_info(edge, None)
        assert info is not None
        assert info.kind == EdgePreviewKind.FREEFORM
        # sqrt(9 + 16) + 12 = 5 + 12 = 17
        assert math.isclose(info.length_mm, 17.0, abs_tol=1e-9)

    def test_zero_length_returns_none(self):
        # Degenerate edge with zero polyline length (all points coincident):
        # no usable preview info to show.
        edge = Edge(
            occ_index=0,
            polyline=[(1.0, 2.0, 3.0), (1.0, 2.0, 3.0), (1.0, 2.0, 3.0)],
            curve_type=CurveType.BSPLINE,
        )
        assert edge_preview_info(edge, None) is None

    def test_mid_point_from_polyline_when_unset(self):
        # When ``mid_point`` isn't stored on the edge, the service must
        # derive an arc-length midpoint from the polyline. Test a
        # pathologically non-uniform polyline — short cluster at the
        # start, long tail — where the middle-index sample would be
        # nowhere near the visual midpoint.
        edge = Edge(
            occ_index=0,
            polyline=[
                (0.0, 0.0, 0.0),
                (0.1, 0.0, 0.0),
                (0.2, 0.0, 0.0),
                (10.0, 0.0, 0.0),
            ],
            curve_type=CurveType.BSPLINE,
            length=10.0,
        )
        info = edge_preview_info(edge, None)
        assert info is not None
        assert info.kind == EdgePreviewKind.FREEFORM
        assert info.mid_point is not None
        # Polyline arc length is 10; midpoint is at x = 5 (halfway along
        # the final long segment). The middle-index sample would have
        # returned (0.2, 0, 0) — ~50× further from the truth.
        assert _vec_approx(info.mid_point, (5.0, 0.0, 0.0), tol=1e-9)

    def test_endpoints_and_length_respect_world_matrix(self):
        # Freeform edge + translation. Endpoints, midpoint, and arc-
        # length-derived length must all be world-space. Length is
        # translation-invariant; endpoints/midpoint slide by the
        # translation.
        edge = Edge(
            occ_index=0,
            polyline=[(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (3.0, 4.0, 0.0)],
            curve_type=CurveType.BSPLINE,
        )
        mat = np.eye(4)
        mat[0, 3] = 100.0
        mat[1, 3] = 200.0
        info = edge_preview_info(edge, mat)
        assert info is not None
        assert info.kind == EdgePreviewKind.FREEFORM
        assert _vec_approx(info.endpoint_a, (100.0, 200.0, 0.0), tol=1e-9)
        assert _vec_approx(info.endpoint_b, (103.0, 204.0, 0.0), tol=1e-9)
        # Total polyline length is 3 + 4 = 7; midpoint is at arc-length
        # 3.5 → halfway down the second segment → (103, 200.5, 0).
        assert info.mid_point is not None
        assert math.isclose(info.length_mm, 7.0, abs_tol=1e-9)
        assert _vec_approx(info.mid_point, (103.0, 200.5, 0.0), tol=1e-9)


class TestNearestPointOnEdgeLine:
    """Polyline sweep is exact for LINE edges (2-point polyline)."""

    def test_projects_onto_segment_interior(self):
        edge = _line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), length=10.0)
        # Target directly above the midpoint: nearest point is (5, 0, 0).
        p = nearest_point_on_edge(edge, (5.0, 4.0, 0.0), None)
        assert p is not None
        assert _vec_approx(p, (5.0, 0.0, 0.0), tol=1e-9)

    def test_clamps_to_near_endpoint(self):
        edge = _line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), length=10.0)
        # Target past the +X end.
        p = nearest_point_on_edge(edge, (20.0, 0.0, 0.0), None)
        assert p is not None
        assert _vec_approx(p, (10.0, 0.0, 0.0), tol=1e-9)

    def test_short_polyline_returns_none(self):
        edge = Edge(occ_index=0, polyline=[(0.0, 0.0, 0.0)],
                    curve_type=CurveType.LINE)
        assert nearest_point_on_edge(edge, (1.0, 0.0, 0.0), None) is None

    def test_instance_transform_applied(self):
        edge = _line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), length=10.0)
        mat = np.eye(4)
        mat[1, 3] = 5.0
        # Edge in world sits on y=5. Target (5, 8, 0) → nearest (5, 5, 0).
        p = nearest_point_on_edge(edge, (5.0, 8.0, 0.0), mat)
        assert p is not None
        assert _vec_approx(p, (5.0, 5.0, 0.0), tol=1e-9)


class TestNearestPointOnEdgeFreeform:
    """Polyline sweep on freeform (BSpline / Bezier / ...) edges."""

    def test_sweeps_all_segments_not_just_endpoints(self):
        # V-shape polyline: the nearest point to (2, -10, 0) is the
        # apex (2, -2, 0), which is neither endpoint. Proves the sweep
        # visits interior segments instead of clamping to polyline ends.
        edge = Edge(
            occ_index=0,
            polyline=[(0.0, 0.0, 0.0), (2.0, -2.0, 0.0), (4.0, 0.0, 0.0)],
            curve_type=CurveType.BSPLINE,
            length=2.0 * math.hypot(2.0, 2.0),
        )
        p = nearest_point_on_edge(edge, (2.0, -10.0, 0.0), None)
        assert p is not None
        assert _vec_approx(p, (2.0, -2.0, 0.0), tol=1e-9)

    def test_non_uniform_polyline_projects_onto_long_segment(self):
        # Cluster of 3 short segments near the origin, one long one to
        # +X = 10. Target (5, 5, 0) projects onto the long segment at
        # (5, 0, 0). A middle-index fallback would have picked one of
        # the cluster points — proves we're doing a real sweep.
        edge = Edge(
            occ_index=0,
            polyline=[
                (0.0, 0.0, 0.0),
                (0.1, 0.0, 0.0),
                (0.2, 0.0, 0.0),
                (10.0, 0.0, 0.0),
            ],
            curve_type=CurveType.BSPLINE,
            length=10.0,
        )
        p = nearest_point_on_edge(edge, (5.0, 5.0, 0.0), None)
        assert p is not None
        assert _vec_approx(p, (5.0, 0.0, 0.0), tol=1e-9)

    def test_instance_transform_applied_on_freeform(self):
        # Same V-shape, rotated+translated via an instance matrix.
        edge = Edge(
            occ_index=0,
            polyline=[(0.0, 0.0, 0.0), (2.0, -2.0, 0.0), (4.0, 0.0, 0.0)],
            curve_type=CurveType.BSPLINE,
        )
        mat = np.eye(4)
        mat[0, 3] = 100.0
        mat[2, 3] = 50.0
        # World apex is (102, -2, 50); target directly below it in Y.
        p = nearest_point_on_edge(edge, (102.0, -99.0, 50.0), mat)
        assert p is not None
        assert _vec_approx(p, (102.0, -2.0, 50.0), tol=1e-9)


class TestNearestPointOnEdgeByAxisFreeform:
    """Axis-constrained slide on freeform edges (polyline path)."""

    def test_axis_x_inside_range_on_multi_segment(self):
        # V-shape in XY. target_x = 3 → find point(s) on the polyline
        # where x == 3. That falls on the descending leg at (3, -1, 0)
        # and the ascending leg at (3, -1, 0)? Actually: legs are
        # (0,0)→(2,-2) and (2,-2)→(4,0). x=3 on second leg → y = -1.
        # Tie-break on 3D distance picks that single candidate; target
        # in +Y forces the solver to clamp to the axial minimum, which
        # is still x = 3.
        edge = Edge(
            occ_index=0,
            polyline=[(0.0, 0.0, 0.0), (2.0, -2.0, 0.0), (4.0, 0.0, 0.0)],
            curve_type=CurveType.BSPLINE,
        )
        p = nearest_point_on_edge_by_axis(
            edge, (3.0, -1.0, 0.0), axis=0, instance_world_matrix=None,
        )
        assert p is not None
        assert _approx(p[0], 3.0, tol=1e-9)

    def test_axis_x_outside_range_clamps_to_polyline_extreme(self):
        edge = Edge(
            occ_index=0,
            polyline=[(0.0, 0.0, 0.0), (2.0, -2.0, 0.0), (4.0, 0.0, 0.0)],
            curve_type=CurveType.BSPLINE,
        )
        # Target_x = 99 is way past the polyline's max_x = 4. Expect
        # clamp to the rightmost polyline endpoint.
        p = nearest_point_on_edge_by_axis(
            edge, (99.0, 0.0, 0.0), axis=0, instance_world_matrix=None,
        )
        assert p is not None
        assert _vec_approx(p, (4.0, 0.0, 0.0), tol=1e-9)


class TestNearestPointOnEdgeCircle:
    """Closed-form nearest-point projection on circular edges."""

    def test_closed_circle_radial_projection(self):
        edge = _circle_edge((0.0, 0.0, 0.0), 5.0, closed=True)
        # Target at (10, 0, 0) outside the circle on +X axis → nearest is
        # (5, 0, 0).
        p = nearest_point_on_edge(edge, (10.0, 0.0, 0.0), None)
        assert p is not None
        assert _vec_approx(p, (5.0, 0.0, 0.0), tol=1e-6)

    def test_closed_circle_projection_drops_axial_component(self):
        # Circle in XY at z=0; target above the plane at the same (x, y).
        edge = _circle_edge((0.0, 0.0, 0.0), 5.0, closed=True)
        p = nearest_point_on_edge(edge, (10.0, 0.0, 7.0), None)
        assert p is not None
        # Z of the nearest point is the circle's plane (z=0).
        assert _vec_approx(p, (5.0, 0.0, 0.0), tol=1e-6)

    def test_target_on_circle_axis_returns_none(self):
        # Target directly on the circle axis → every circle point is
        # equidistant; the analytic path bails so the caller can fall back.
        edge = _circle_edge((0.0, 0.0, 0.0), 5.0, closed=True)
        # Ambient-ordered polyline doesn't actually matter here; the
        # function first tries the analytic path and bails with None only
        # when there's no radial component.
        p = nearest_point_on_edge(edge, (0.0, 0.0, 7.0), None)
        # The closed-form path returns None; the public function then falls
        # back to the polyline sweep which *does* return a valid point on
        # the tessellation. What we assert is just that we get *some*
        # point on the circle (not a crash / None).
        assert p is not None
        # It has to lie ~ on the circle. The polyline sweep returns a
        # point on a chord of the tessellation, so the tolerance here
        # reflects the (coarse) chord sag at 64 steps, not the analytic
        # exactness of the ``circle_edge`` path.
        dx, dy, dz = p[0], p[1], p[2]
        assert _approx(math.hypot(dx, dy), 5.0, tol=1e-2)
        assert _approx(dz, 0.0, tol=1e-9)

    def test_arc_analytic_inside_sweep_returns_analytic_point(self):
        # Half-circle 0→180° with r=5: analytic nearest to (0, 10, 0) is
        # (0, 5, 0) — that's at 90° which is well inside the sweep.
        edge = _circle_edge(
            (0.0, 0.0, 0.0), 5.0, closed=False, arc_end_deg=180.0,
        )
        p = nearest_point_on_edge(edge, (0.0, 10.0, 0.0), None)
        assert p is not None
        assert _vec_approx(p, (0.0, 5.0, 0.0), tol=1e-3)

    def test_arc_analytic_outside_sweep_clamps_to_endpoint(self):
        # Half-circle 0→180°: the analytic nearest to (5, -10, 0) would
        # sit at 270° (i.e. (0, -5, 0)), which is OUTSIDE the sweep. The
        # function must fall back to the polyline and clamp to the (5, 0, 0)
        # endpoint of the arc.
        edge = _circle_edge(
            (0.0, 0.0, 0.0), 5.0, closed=False, arc_end_deg=180.0,
        )
        p = nearest_point_on_edge(edge, (5.0, -10.0, 0.0), None)
        assert p is not None
        assert _vec_approx(p, (5.0, 0.0, 0.0), tol=1e-1)


class TestNearestPointOnEdgeByAxis:
    """Projection-aware anchor slide (X / Y / Z axis)."""

    def test_invalid_axis_returns_none(self):
        edge = _line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), length=10.0)
        assert nearest_point_on_edge_by_axis(
            edge, (5.0, 0.0, 0.0), axis=3, instance_world_matrix=None,
        ) is None
        assert nearest_point_on_edge_by_axis(
            edge, (5.0, 0.0, 0.0), axis=-1, instance_world_matrix=None,
        ) is None

    def test_line_axis_x_interior_match(self):
        # Line along X from 0 to 10; target_x = 4 inside range → exact match.
        edge = _line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), length=10.0)
        p = nearest_point_on_edge_by_axis(
            edge, (4.0, 99.0, 99.0), axis=0, instance_world_matrix=None,
        )
        assert p is not None
        assert _approx(p[0], 4.0, tol=1e-9)

    def test_line_axis_x_outside_clamps(self):
        edge = _line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), length=10.0)
        p = nearest_point_on_edge_by_axis(
            edge, (-5.0, 99.0, 99.0), axis=0, instance_world_matrix=None,
        )
        assert p is not None
        assert _approx(p[0], 0.0, tol=1e-9)

    def test_line_axis_parallel_to_line_tiebreak_by_3d(self):
        # Line is horizontal in X; choose axis=Y. Every point on the line
        # has Y=0, so the axial distance tie breaks on 3D proximity to
        # target. Target = (7, 0, 0) → nearest is (7, 0, 0).
        edge = _line((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), length=10.0)
        p = nearest_point_on_edge_by_axis(
            edge, (7.0, 0.0, 0.0), axis=1, instance_world_matrix=None,
        )
        assert p is not None
        assert _vec_approx(p, (7.0, 0.0, 0.0), tol=1e-9)

    def test_circle_axis_x_inside_range_picks_nearest_of_two_candidates(self):
        # Circle in XY at (0,0,0), r=5. target_x = 3 is inside [-5, +5]
        # so two candidates satisfy P(θ).x == 3. Tie broken by 3D
        # proximity to target.
        edge = _circle_edge((0.0, 0.0, 0.0), 5.0, closed=True)
        target = (3.0, 4.1, 0.0)  # nearer to θ with +Y
        p = nearest_point_on_edge_by_axis(
            edge, target, axis=0, instance_world_matrix=None,
        )
        assert p is not None
        # Both candidates have x≈3; expected one with +Y sign.
        assert _approx(p[0], 3.0, tol=1e-6)
        assert p[1] > 0.0  # picked the positive-Y branch
        # Lie on the circle.
        assert _approx(math.hypot(p[0], p[1]), 5.0, tol=1e-6)

    def test_circle_axis_x_outside_range_clamps_to_extreme(self):
        # target_x = 99 is above the max x (+5) → θ collapses to +X.
        edge = _circle_edge((0.0, 0.0, 0.0), 5.0, closed=True)
        p = nearest_point_on_edge_by_axis(
            edge, (99.0, 0.0, 0.0), axis=0, instance_world_matrix=None,
        )
        assert p is not None
        assert _vec_approx(p, (5.0, 0.0, 0.0), tol=1e-6)

    def test_circle_axis_perpendicular_to_plane_falls_back_to_3d(self):
        # Circle in XY (normal = +Z). Axis = Z: every circle point has
        # z = 0, so α = 0 and the code falls back to the regular
        # 3D-nearest path. Target at (10, 0, 7) → nearest (5, 0, 0).
        edge = _circle_edge((0.0, 0.0, 0.0), 5.0, closed=True)
        p = nearest_point_on_edge_by_axis(
            edge, (10.0, 0.0, 7.0), axis=2, instance_world_matrix=None,
        )
        assert p is not None
        assert _vec_approx(p, (5.0, 0.0, 0.0), tol=1e-6)

    def test_short_polyline_returns_none(self):
        edge = Edge(occ_index=0, polyline=[(0.0, 0.0, 0.0)],
                    curve_type=CurveType.LINE)
        assert nearest_point_on_edge_by_axis(
            edge, (1.0, 0.0, 0.0), axis=0, instance_world_matrix=None,
        ) is None
