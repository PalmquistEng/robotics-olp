"""Angle dimension rendering (arc + tangent arrows + extension lines).

Owns ``add_angle_measurement`` plus the rebuild path for ANGLE entries
and the extension-line helpers bridging each pick to its arc endpoint
(coplanar ⇒ one segment, skew ⇒ two segments, 3-point ⇒ straight leg
from pick all the way to apex).

Sibling of the distance + radial mixins under
:class:`OccViewerMeasurementDisplayMixin`.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any
from uuid import UUID

from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCC.Core.Graphic3d import (
    Graphic3d_HTA_CENTER,
    Graphic3d_VTA_CENTER,
)
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.gp import gp_Pnt, gp_Vec

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.measurement import MeasurementMethod, MeasurementType
from robotics_olp.domain.model.selection import PickResult
from robotics_olp.infrastructure.occ_viewer.shape_display import rgba_to_quantity_color
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_helpers import (
    _ais_set_shape_and_redisplay,
    _DimensionDisplay,
    _build_line_compound,
    _build_single_arrow_compound,
    _erase_text_structure,
    _make_shaded_ais,
    _make_text_structure,
    _make_wire_ais,
    _push_to_topmost,
    _unit_vec3,
)

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerHighlightConfig

log = logging.getLogger(__name__)


class OccViewerMeasurementAngleMixin:
    """Angle measurement rendering (arc + tangent arrows + extension lines)."""

    def add_angle_measurement(
        self,
        measurement_id: UUID,
        apex_world: Point3,
        dir1_world: Point3,
        dir2_world: Point3,
        normal_world: Point3,
        angle_min_rad: float,
        angle_max_rad: float,
        label_text: str,
        hint1_world: Point3,
        hint2_world: Point3,
        method: MeasurementMethod = MeasurementMethod.MIN,
        anchors: list[tuple[PickResult, Point3 | None]] | None = None,
        foot1_world: Point3 | None = None,
        foot2_world: Point3 | None = None,
        is_three_point: bool = False,
    ) -> None:
        """Display an ANGLE dimension between two straight edges.

        Tessellated arc in the plane through *apex_world* defined by
        *normal_world*, tangent arrows at each endpoint, label outside
        the arc midpoint. *method* is MIN (short way) or MAX (reflex).
        """
        if method not in (MeasurementMethod.MIN, MeasurementMethod.MAX):
            method = MeasurementMethod.MIN
        displays = self._ensure_measurement_displays()
        if measurement_id in displays:
            self.remove_measurement(measurement_id)

        h: ViewerHighlightConfig = self._highlight
        ctx = self._viewport.context
        line_q = rgba_to_quantity_color(h.measurement_dim_line_color)

        line_ais = _make_wire_ais(
            _build_line_compound(gp_Pnt(0, 0, 0), gp_Pnt(1, 0, 0)),
            line_q,
            float(h.measurement_dim_line_px),
        )
        try:
            ctx.Display(line_ais, False)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("angle arc Display failed", exc_info=True)
            return
        try:
            ctx.Deactivate(line_ais)
        except (TypeError, RuntimeError, AttributeError):
            pass
        _push_to_topmost(ctx, line_ais)

        arrow_ais = _make_shaded_ais(
            _build_line_compound(gp_Pnt(0, 0, 0), gp_Pnt(1, 0, 0)), line_q,
        )
        try:
            ctx.Display(arrow_ais, False)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("angle arrow Display failed", exc_info=True)
        try:
            ctx.Deactivate(arrow_ais)
        except (TypeError, RuntimeError, AttributeError):
            pass
        _push_to_topmost(ctx, arrow_ais)

        entry = _DimensionDisplay(
            p1=hint1_world,
            p2=hint2_world,
            text=label_text,
            line_ais=line_ais,
            arrow_ais=arrow_ais,
            method=method,
            anchors=list(anchors) if anchors else [],
            kind=MeasurementType.ANGLE,
            angle_apex=apex_world,
            angle_dir1=dir1_world,
            angle_dir2=dir2_world,
            angle_normal=normal_world,
            angle_hint1=hint1_world,
            angle_hint2=hint2_world,
            angle_min_rad=float(angle_min_rad),
            angle_max_rad=float(angle_max_rad),
            angle_foot1=foot1_world if foot1_world is not None else apex_world,
            angle_foot2=foot2_world if foot2_world is not None else apex_world,
            angle_is_three_point=bool(is_three_point),
        )
        displays[measurement_id] = entry
        self._rebuild_dimension_geometry(entry)
        if entry.anchors:
            self._rebuild_anchor_overlays_for(entry, active=False)
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def _rebuild_angle_dimension_geometry(
        self, entry: _DimensionDisplay,
    ) -> None:
        """Rebuild arc + tangent arrows + label for an ANGLE dim in place.

        Plane basis ``(u = dir1, v)`` with ``v`` oriented toward dir2;
        MIN sweeps ``[0, oriented_angle]``, MAX continues to ``2π`` so
        it's the reflex extension of MIN rather than the opposite sector.
        """
        ctx = self._viewport.context
        h: ViewerHighlightConfig = self._highlight
        line_q = rgba_to_quantity_color(h.measurement_dim_line_color)
        text_q = rgba_to_quantity_color(h.measurement_dim_text_color)

        for ais in entry.extension_ais:
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
        entry.extension_ais = []

        if (
            entry.angle_apex is None
            or entry.angle_dir1 is None
            or entry.angle_dir2 is None
            or entry.angle_normal is None
            or entry.angle_min_rad is None
            or entry.angle_max_rad is None
        ):
            return

        ax, ay, az = entry.angle_apex
        d1 = _unit_vec3(entry.angle_dir1)
        d2 = _unit_vec3(entry.angle_dir2)
        n = _unit_vec3(entry.angle_normal)
        if d1 is None or d2 is None or n is None:
            return

        r_candidates: list[float] = []
        for hint in (entry.angle_hint1, entry.angle_hint2):
            if hint is None:
                continue
            dx = float(hint[0]) - ax
            dy = float(hint[1]) - ay
            dz = float(hint[2]) - az
            r_candidates.append((dx * dx + dy * dy + dz * dz) ** 0.5)
        short_hint = min(r_candidates) if r_candidates else 1.0
        arc_radius_mm = max(0.5, short_hint * 0.4)

        u = d1
        v_raw = (
            n[1] * u[2] - n[2] * u[1],
            n[2] * u[0] - n[0] * u[2],
            n[0] * u[1] - n[1] * u[0],
        )
        vlen = (v_raw[0] ** 2 + v_raw[1] ** 2 + v_raw[2] ** 2) ** 0.5
        if vlen < 1e-12:
            return
        v = (v_raw[0] / vlen, v_raw[1] / vlen, v_raw[2] / vlen)
        v_dot_d2 = v[0] * d2[0] + v[1] * d2[1] + v[2] * d2[2]
        if v_dot_d2 < 0.0:
            v = (-v[0], -v[1], -v[2])

        oriented_dot = max(
            -1.0, min(1.0, d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]),
        )
        oriented_angle = math.acos(oriented_dot)
        if entry.method == MeasurementMethod.MAX:
            theta_start = oriented_angle
            theta_end = 2.0 * math.pi
            target_angle = 2.0 * math.pi - oriented_angle
        else:
            theta_start = 0.0
            theta_end = oriented_angle
            target_angle = oriented_angle

        segments = max(24, int(math.degrees(target_angle) / 4.0) + 1)
        arc_points: list[gp_Pnt] = []
        for i in range(segments + 1):
            t = i / segments
            theta = theta_start + t * (theta_end - theta_start)
            c = math.cos(theta)
            s = math.sin(theta)
            px = ax + arc_radius_mm * (c * u[0] + s * v[0])
            py = ay + arc_radius_mm * (c * u[1] + s * v[1])
            pz = az + arc_radius_mm * (c * u[2] + s * v[2])
            arc_points.append(gp_Pnt(px, py, pz))

        arc_shape = TopoDS_Compound()
        b = BRep_Builder()
        b.MakeCompound(arc_shape)
        for i in range(len(arc_points) - 1):
            try:
                b.Add(
                    arc_shape,
                    BRepBuilderAPI_MakeEdge(arc_points[i], arc_points[i + 1]).Edge(),
                )
            except (TypeError, RuntimeError, AttributeError):
                continue
        _ais_set_shape_and_redisplay(
            ctx, entry.line_ais, arc_shape, line_q, log_tag="angle arc",
        )

        tip_start = arc_points[0]
        tip_end = arc_points[-1]
        cos_ts = math.cos(theta_start)
        sin_ts = math.sin(theta_start)
        cos_te = math.cos(theta_end)
        sin_te = math.sin(theta_end)
        tangent_start = (
            -sin_ts * u[0] + cos_ts * v[0],
            -sin_ts * u[1] + cos_ts * v[1],
            -sin_ts * u[2] + cos_ts * v[2],
        )
        tangent_end = (
            -sin_te * u[0] + cos_te * v[0],
            -sin_te * u[1] + cos_te * v[1],
            -sin_te * u[2] + cos_te * v[2],
        )
        # Conventional drawing style: arrow tips sit on the arc endpoints
        # and *point outward* along the arc tangent (away from the arc
        # interior), with the bodies extending *into* the arc. The arrow
        # builder lays its body from ``tip`` along ``+tail_dir``, so we
        # hand it the into-arc tangent at each endpoint — +tangent at
        # theta_start (CCW points into the sweep) and -tangent at
        # theta_end (CCW points past the sweep, so we negate).
        tail_start = gp_Vec(tangent_start[0], tangent_start[1], tangent_start[2])
        tail_end = gp_Vec(-tangent_end[0], -tangent_end[1], -tangent_end[2])

        half_theta = 0.5 * (theta_start + theta_end)
        cos_h = math.cos(half_theta)
        sin_h = math.sin(half_theta)
        view_dir = gp_Vec(self._viewport.view.Camera().Direction())
        mm_per_px_mid = self._world_mm_per_pixel_at(
            gp_Pnt(
                ax + arc_radius_mm * (cos_h * u[0] + sin_h * v[0]),
                ay + arc_radius_mm * (cos_h * u[1] + sin_h * v[1]),
                az + arc_radius_mm * (cos_h * u[2] + sin_h * v[2]),
            ),
        )
        arrow_len_mm = max(
            0.05, float(h.measurement_dim_arrow_length_px) * mm_per_px_mid,
        )
        arrow_hw_mm = max(
            0.025, float(h.measurement_dim_arrow_half_width_px) * mm_per_px_mid,
        )

        arrow_comp = TopoDS_Compound()
        ab = BRep_Builder()
        ab.MakeCompound(arrow_comp)
        try:
            start_arrow = _build_single_arrow_compound(
                tip_start, tail_start, view_dir, arrow_len_mm, arrow_hw_mm,
            )
            ab.Add(arrow_comp, start_arrow)
            end_arrow = _build_single_arrow_compound(
                tip_end, tail_end, view_dir, arrow_len_mm, arrow_hw_mm,
            )
            ab.Add(arrow_comp, end_arrow)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("angle arrow build failed", exc_info=True)
        _ais_set_shape_and_redisplay(
            ctx, entry.arrow_ais, arrow_comp, line_q, log_tag="angle arrow",
        )

        self._draw_angle_extensions(
            entry=entry,
            apex=(ax, ay, az),
            u=u,
            v=v,
            theta_start=theta_start,
            theta_end=theta_end,
            arc_radius_mm=arc_radius_mm,
            oriented_angle=oriented_angle,
        )

        mid_outward = (
            cos_h * u[0] + sin_h * v[0],
            cos_h * u[1] + sin_h * v[1],
            cos_h * u[2] + sin_h * v[2],
        )
        offset_mm = float(h.measurement_dim_text_offset_px) * mm_per_px_mid
        label_r = arc_radius_mm + offset_mm + arrow_len_mm
        label_anchor = gp_Pnt(
            ax + label_r * mid_outward[0],
            ay + label_r * mid_outward[1],
            az + label_r * mid_outward[2],
        )

        _erase_text_structure(entry.text_struct)
        entry.text_struct = None
        entry.text_aspect_ref = None
        struc_mgr = self._struc_mgr()
        if struc_mgr is not None:
            struct, aspect = _make_text_structure(
                struc_mgr,
                label_anchor,
                entry.text,
                text_q,
                float(h.measurement_dim_text_height_px),
                Graphic3d_HTA_CENTER,
                Graphic3d_VTA_CENTER,
            )
            entry.text_struct = struct
            entry.text_aspect_ref = aspect

    def _draw_angle_extensions(
        self,
        *,
        entry: _DimensionDisplay,
        apex: tuple[float, float, float],
        u: tuple[float, float, float],
        v: tuple[float, float, float],
        theta_start: float,  # noqa: ARG002  (reserved for future tweaks)
        theta_end: float,  # noqa: ARG002
        arc_radius_mm: float,
        oriented_angle: float,
    ) -> None:
        """Extension lines from each pick to its arc endpoint.

        Two-segment polyline (along-line → perpendicular jog) for 2-line
        angles; single straight leg to the apex for 3-point angles.
        """
        foot1, foot2 = entry.angle_foot1, entry.angle_foot2
        hint1, hint2 = entry.angle_hint1, entry.angle_hint2
        if foot1 is None or foot2 is None or hint1 is None or hint2 is None:
            return

        ax, ay, az = apex
        cos_o, sin_o = math.cos(oriented_angle), math.sin(oriented_angle)
        dir1 = u
        dir2 = (
            cos_o * u[0] + sin_o * v[0],
            cos_o * u[1] + sin_o * v[1],
            cos_o * u[2] + sin_o * v[2],
        )

        h: ViewerHighlightConfig = self._highlight
        ctx = self._viewport.context
        ext_q = rgba_to_quantity_color(h.measurement_dim_extension_line_color)
        ext_width = float(h.measurement_dim_extension_line_px)
        gap_px = float(h.measurement_dim_extension_gap_px) + float(
            h.measurement_committed_anchor_arm_px,
        )
        overshoot_px = float(h.measurement_dim_extension_overshoot_px)

        for foot, d, hint in ((foot1, dir1, hint1), (foot2, dir2, hint2)):
            foot_f = (float(foot[0]), float(foot[1]), float(foot[2]))
            hint_f = (float(hint[0]), float(hint[1]), float(hint[2]))
            arc_pt = (ax + arc_radius_mm * d[0],
                      ay + arc_radius_mm * d[1],
                      az + arc_radius_mm * d[2])
            line_pt = (foot_f[0] + arc_radius_mm * d[0],
                       foot_f[1] + arc_radius_mm * d[1],
                       foot_f[2] + arc_radius_mm * d[2])
            hint_along = ((hint_f[0] - foot_f[0]) * d[0]
                          + (hint_f[1] - foot_f[1]) * d[1]
                          + (hint_f[2] - foot_f[2]) * d[2])

            mm_per_px = self._world_mm_per_pixel_at(gp_Pnt(*hint_f))
            gap_mm = gap_px * mm_per_px
            overshoot_mm = overshoot_px * mm_per_px
            emit = lambda s, e: self._emit_extension_segment(  # noqa: E731
                entry=entry, ctx=ctx, ext_q=ext_q, ext_width=ext_width,
                start=s, end=e,
            )
            back = lambda p, k: (p[0] - d[0] * k, p[1] - d[1] * k, p[2] - d[2] * k)  # noqa: E731

            if entry.angle_is_three_point:
                if hint_along > gap_mm:
                    emit(back(hint_f, gap_mm), (ax, ay, az))
                continue

            along_len = hint_along - arc_radius_mm
            jog_dx, jog_dy, jog_dz = (arc_pt[0] - line_pt[0],
                                      arc_pt[1] - line_pt[1],
                                      arc_pt[2] - line_pt[2])
            jog_len = (jog_dx * jog_dx + jog_dy * jog_dy + jog_dz * jog_dz) ** 0.5

            if along_len > gap_mm:
                start_a = back(hint_f, gap_mm)
                if jog_len < 1e-9:
                    # Coplanar: the extension travels toward apex along
                    # ``-d`` and reaches ``arc_pt = line_pt``. To land
                    # *past* the arrow tip (drawing convention) we
                    # continue in the same direction — i.e. ``arc_pt``
                    # nudged further toward apex by ``overshoot_mm``.
                    end_a = back(line_pt, overshoot_mm)
                else:
                    end_a = line_pt
                emit(start_a, end_a)

            if jog_len >= 1e-9:
                nx, ny, nz = jog_dx / jog_len, jog_dy / jog_len, jog_dz / jog_len
                if along_len > gap_mm:
                    start_b = line_pt
                else:
                    start_b = (line_pt[0] - nx * gap_mm,
                               line_pt[1] - ny * gap_mm,
                               line_pt[2] - nz * gap_mm)
                    if jog_len <= gap_mm:
                        continue
                end_b = (arc_pt[0] + nx * overshoot_mm,
                         arc_pt[1] + ny * overshoot_mm,
                         arc_pt[2] + nz * overshoot_mm)
                emit(start_b, end_b)

    def _emit_extension_segment(
        self,
        *,
        entry: _DimensionDisplay,
        ctx: Any,
        ext_q: Any,
        ext_width: float,
        start: tuple[float, float, float],
        end: tuple[float, float, float],
    ) -> None:
        """Build + display a single solid extension line segment."""
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        dz = end[2] - start[2]
        if (dx * dx + dy * dy + dz * dz) < 1e-18:
            return
        shape = _build_line_compound(gp_Pnt(*start), gp_Pnt(*end))
        ais = _make_wire_ais(shape, ext_q, ext_width)
        try:
            ctx.Display(ais, False)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("angle extension line display failed", exc_info=True)
            return
        try:
            ctx.Deactivate(ais)
        except (TypeError, RuntimeError, AttributeError):
            pass
        _push_to_topmost(ctx, ais)
        entry.extension_ais.append(ais)
