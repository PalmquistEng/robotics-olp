"""Hit-testing for committed measurement dims.

Single-entry predicate (:meth:`hit_test_committed_measurement`) plus
the per-entry dispatch (:meth:`_measurement_entry_hit`) that routes to
linear / radial / angle-specific point-to-segment or point-to-ring
tests in 2D screen space. Reproduces the rebuild's key world points
(arc endpoints, arc midpoint, leader outer tip) so the click region
matches the rendered geometry.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from uuid import UUID

from robotics_olp.domain.model.measurement import MeasurementMethod, MeasurementType
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_helpers import (
    _DimensionDisplay,
    _point_segment_distance_px,
    _unit_vec3,
)

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerHighlightConfig


class OccViewerMeasurementHitTestMixin:
    """Screen-space hit test over committed dimension entries."""

    def hit_test_committed_measurement(
        self, px: float, py: float, tol_px: float | None = None,
    ) -> UUID | None:
        """Return the id of the committed measurement under ``(px, py)``.

        Hit region = dim line segment (between effective endpoints) plus
        a small circle around the text anchor. L∞ bbox reject then a
        point-to-segment test in 2D screen space. Iterates in reverse
        so the most recent measurement wins on overlap.
        """
        displays = self._ensure_measurement_displays()
        if not displays:
            return None
        h: ViewerHighlightConfig = self._highlight
        tol = float(
            tol_px if tol_px is not None else h.measurement_dim_hit_tolerance_px,
        )

        hit_id: UUID | None = None
        for mid, entry in reversed(list(displays.items())):
            if self._measurement_entry_hit(entry, px, py, tol):
                hit_id = mid
                break
        return hit_id

    def _measurement_entry_hit(
        self, entry: _DimensionDisplay, px: float, py: float, tol: float,
    ) -> bool:
        project = getattr(self, "project_world_to_screen", None)
        if project is None:
            return False
        if entry.kind == MeasurementType.ANGLE:
            return self._angle_entry_hit(entry, px, py, tol, project)
        if entry.kind in (MeasurementType.RADIUS, MeasurementType.DIAMETER):
            return self._radial_entry_hit(entry, px, py, tol, project)
        return self._linear_entry_hit(entry, px, py, tol, project)

    def _angle_entry_hit(
        self, entry: _DimensionDisplay, px: float, py: float, tol: float, project,
    ) -> bool:
        """Arc midpoint + two arc endpoints, each with a tolerance ring.

        Three points are enough to make the dim clickable without
        tessellating the full arc in screen space.
        """
        apex = entry.angle_apex
        d1 = entry.angle_dir1
        d2 = entry.angle_dir2
        n = entry.angle_normal
        if (
            apex is None or d1 is None or d2 is None or n is None
            or entry.angle_min_rad is None or entry.angle_max_rad is None
        ):
            return False
        # Reproduce the rebuild's arc radius so hit points match the rendered arc.
        r_candidates: list[float] = []
        for hint in (entry.angle_hint1, entry.angle_hint2):
            if hint is None:
                continue
            dx = float(hint[0]) - float(apex[0])
            dy = float(hint[1]) - float(apex[1])
            dz = float(hint[2]) - float(apex[2])
            r_candidates.append((dx * dx + dy * dy + dz * dz) ** 0.5)
        short_hint = min(r_candidates) if r_candidates else 1.0
        arc_radius_mm = max(0.5, short_hint * 0.4)
        u = _unit_vec3(d1)
        d2u = _unit_vec3(d2)
        if u is None or d2u is None:
            return False
        v_raw = (
            n[1] * u[2] - n[2] * u[1],
            n[2] * u[0] - n[0] * u[2],
            n[0] * u[1] - n[1] * u[0],
        )
        vlen = (v_raw[0] ** 2 + v_raw[1] ** 2 + v_raw[2] ** 2) ** 0.5
        if vlen < 1e-12:
            return False
        v = (v_raw[0] / vlen, v_raw[1] / vlen, v_raw[2] / vlen)
        v_dot_d2 = v[0] * d2u[0] + v[1] * d2u[1] + v[2] * d2u[2]
        if v_dot_d2 < 0.0:
            v = (-v[0], -v[1], -v[2])
        oriented_dot = max(
            -1.0, min(1.0, u[0] * d2u[0] + u[1] * d2u[1] + u[2] * d2u[2]),
        )
        oriented_angle = math.acos(oriented_dot)
        if entry.method == MeasurementMethod.MAX:
            theta_start = oriented_angle
            theta_end = 2.0 * math.pi
        else:
            theta_start = 0.0
            theta_end = oriented_angle
        text_tol = max(tol, 0.5 * float(
            self._highlight.measurement_dim_text_height_px,
        ))
        mid_theta = 0.5 * (theta_start + theta_end)
        for theta in (theta_start, mid_theta, theta_end):
            c = math.cos(theta)
            s = math.sin(theta)
            p_world = (
                float(apex[0]) + arc_radius_mm * (c * u[0] + s * v[0]),
                float(apex[1]) + arc_radius_mm * (c * u[1] + s * v[1]),
                float(apex[2]) + arc_radius_mm * (c * u[2] + s * v[2]),
            )
            s_pt = project(p_world)
            if s_pt is None:
                continue
            dxm = float(px) - float(s_pt[0])
            dym = float(py) - float(s_pt[1])
            if (dxm * dxm + dym * dym) ** 0.5 <= text_tol:
                return True
        return False

    def _radial_entry_hit(
        self, entry: _DimensionDisplay, px: float, py: float, tol: float, project,
    ) -> bool:
        """Arrow-tip → leader-outer segment + region around leader outer tip.

        Approximate the leader outer tip by projecting ``centre → mid``
        along the screen-space radial direction by ``2 × arrow_length``
        (leader + arrow body).
        """
        mid = entry.radial_mid
        center = entry.radial_center
        if mid is None or center is None:
            return False
        s_mid = project(mid)
        s_ctr = project(center)
        if s_mid is None or s_ctr is None:
            return False
        dx = float(s_mid[0]) - float(s_ctr[0])
        dy = float(s_mid[1]) - float(s_ctr[1])
        r = (dx * dx + dy * dy) ** 0.5
        if r < 1e-6:
            return False
        nx = dx / r
        ny = dy / r
        total_px = 2.0 * float(self._highlight.measurement_dim_arrow_length_px)
        outer_sx = float(s_mid[0]) + nx * total_px
        outer_sy = float(s_mid[1]) + ny * total_px
        if _point_segment_distance_px(
            px, py, float(s_mid[0]), float(s_mid[1]), outer_sx, outer_sy,
        ) <= tol:
            return True
        text_tol = max(tol, 0.5 * float(
            self._highlight.measurement_dim_text_height_px,
        ))
        dxm = float(px) - outer_sx
        dym = float(py) - outer_sy
        return (dxm * dxm + dym * dym) ** 0.5 <= text_tol

    def _linear_entry_hit(
        self, entry: _DimensionDisplay, px: float, py: float, tol: float, project,
    ) -> bool:
        """Dim segment (between effective endpoints) + midpoint tolerance ring."""
        e1, e2 = entry.effective_endpoints()
        s1 = project(e1)
        s2 = project(e2)
        if s1 is None or s2 is None:
            return False
        if _point_segment_distance_px(px, py, s1[0], s1[1], s2[0], s2[1]) <= tol:
            return True
        mx = 0.5 * (float(s1[0]) + float(s2[0]))
        my = 0.5 * (float(s1[1]) + float(s2[1]))
        dxm = float(px) - mx
        dym = float(py) - my
        text_tol = max(tol, 0.5 * float(
            self._highlight.measurement_dim_text_height_px,
        ))
        return (dxm * dxm + dym * dym) ** 0.5 <= text_tol
