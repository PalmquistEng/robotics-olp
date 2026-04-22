"""Angle dimension rendering (arc + tangent arrows + extension-line V)."""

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
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.infrastructure.occ_viewer.shape_display import rgba_to_quantity_color
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_helpers import (
    _DimensionDisplay,
    _build_line_compound,
    _build_single_arrow_compound,
    _erase_text_structure,
    _make_shaded_ais,
    _make_text_structure,
    _make_wire_ais,
    _push_to_topmost,
    _replace_ais_passive,
    _unit_vec3,
)

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerHighlightConfig

log = logging.getLogger(__name__)


def _angle_has_face_anchor(entry: _DimensionDisplay) -> bool:
    """True iff any of the angle's picks is a face (face-face angle)."""
    return any(
        pick is not None and pick.mode == PickMode.FACE
        for pick, _ in (entry.anchors or ())
    )


def _project_hints_onto_rays(
    apex: tuple[float, float, float],
    dirs: tuple[tuple[float, float, float], tuple[float, float, float]],
    hints: tuple[Point3 | None, Point3 | None],
) -> list[float]:
    """``t_i = (hint_i − apex)·d_i``, clamped to ≥ 0, for each non-None hint."""
    ax, ay, az = apex
    out: list[float] = []
    for d, hint in zip(dirs, hints, strict=True):
        if hint is None:
            continue
        t = ((float(hint[0]) - ax) * d[0]
             + (float(hint[1]) - ay) * d[1]
             + (float(hint[2]) - az) * d[2])
        out.append(max(0.0, t))
    return out


def _arc_tangent(
    theta: float,
    u: tuple[float, float, float],
    v: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Tangent ``d/dθ (cosθ·u + sinθ·v) = -sinθ·u + cosθ·v`` (CCW in the (u,v) plane)."""
    c, s = math.cos(theta), math.sin(theta)
    return (
        -s * u[0] + c * v[0],
        -s * u[1] + c * v[1],
        -s * u[2] + c * v[2],
    )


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

        t_hints = _project_hints_onto_rays(
            (ax, ay, az), (d1, d2),
            (entry.angle_hint1, entry.angle_hint2),
        )
        short_hint = min(t_hints) if t_hints else 1.0
        long_hint = max(t_hints) if t_hints else 1.0

        mm_per_px_apex = self._world_mm_per_pixel_at(gp_Pnt(ax, ay, az))
        arrow_len_px = float(h.measurement_dim_arrow_length_px)
        arc_screen_mm = 4.0 * arrow_len_px * mm_per_px_apex
        gap_mm_apex = (
            float(h.measurement_dim_extension_gap_px)
            + float(h.measurement_committed_anchor_arm_px)
        ) * mm_per_px_apex
        overshoot_mm_apex = (
            float(h.measurement_dim_extension_overshoot_px) * mm_per_px_apex
        )
        # Line-line / 3-point: arc stays at a constant pixel size so the
        # annotation reads cleanly at every zoom. Face-face grows the arc
        # out so the legs physically reach the face surfaces (apex sits
        # on the dihedral edge *off* both faces).
        arc_radius_mm = max(0.5, arc_screen_mm)
        if entry.angle_is_three_point:
            if short_hint > 1e-6:
                arc_radius_mm = min(arc_radius_mm, short_hint * 0.8)
        elif _angle_has_face_anchor(entry):
            arc_radius_mm = max(
                arc_radius_mm, long_hint - gap_mm_apex - overshoot_mm_apex,
            )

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
        entry.line_ais = _replace_ais_passive(
            ctx, entry.line_ais,
            _make_wire_ais(
                arc_shape, line_q, float(h.measurement_dim_line_px),
            ),
        )

        tip_start = arc_points[0]
        tip_end = arc_points[-1]
        # Drafting-convention arrows: tips sit on the arc endpoints and
        # point outward along the arc tangent, with the body extending
        # *into* the sweep. The arrow builder lays the body from ``tip``
        # along ``+tail_dir``, so the into-arc tangent is ``+tangent``
        # at ``theta_start`` and ``-tangent`` at ``theta_end``.
        t_start = _arc_tangent(theta_start, u, v)
        t_end = _arc_tangent(theta_end, u, v)
        tail_start = gp_Vec(*t_start)
        tail_end = gp_Vec(-t_end[0], -t_end[1], -t_end[2])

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
        entry.arrow_ais = _replace_ais_passive(
            ctx, entry.arrow_ais, _make_shaded_ais(arrow_comp, line_q),
        )

        self._draw_angle_extensions(
            entry=entry,
            apex=(ax, ay, az),
            d1=d1,
            d2=d2,
            arc_radius_mm=arc_radius_mm,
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
        d1: tuple[float, float, float],
        d2: tuple[float, float, float],
        arc_radius_mm: float,
    ) -> None:
        """Draw the V legs along each dim ray from the apex.

        Each leg lies on ``apex + t·d_i`` (coplanar with the arc). The
        leg length depends on what the angle is measuring:

        * face-face / 3-point: ``end_t = max(arc_r + overshoot, t_hint − gap)``
          so the leg reaches the feature (face surface or outer pick).
        * line-line: ``end_t = arc_r + overshoot`` — pure screen-space,
          constant pixel size at every zoom.
        """
        hint1, hint2 = entry.angle_hint1, entry.angle_hint2
        if hint1 is None or hint2 is None:
            return

        ax, ay, az = apex
        h: ViewerHighlightConfig = self._highlight
        ctx = self._viewport.context
        ext_q = rgba_to_quantity_color(h.measurement_dim_extension_line_color)
        ext_width = float(h.measurement_dim_extension_line_px)
        gap_px = float(h.measurement_dim_extension_gap_px) + float(
            h.measurement_committed_anchor_arm_px,
        )
        overshoot_px = float(h.measurement_dim_extension_overshoot_px)
        reach_to_pick = (
            entry.angle_is_three_point or _angle_has_face_anchor(entry)
        )

        for d, hint in ((d1, hint1), (d2, hint2)):
            hint_f = (float(hint[0]), float(hint[1]), float(hint[2]))
            mm_per_px = self._world_mm_per_pixel_at(gp_Pnt(*hint_f))
            gap_mm = gap_px * mm_per_px
            overshoot_mm = overshoot_px * mm_per_px
            if reach_to_pick:
                t_hint = ((hint_f[0] - ax) * d[0]
                          + (hint_f[1] - ay) * d[1]
                          + (hint_f[2] - az) * d[2])
                end_t = max(arc_radius_mm + overshoot_mm, t_hint - gap_mm)
            else:
                end_t = arc_radius_mm + overshoot_mm
            if end_t <= 0.0:
                continue
            end_pt = (ax + end_t * d[0],
                      ay + end_t * d[1],
                      az + end_t * d[2])
            self._emit_extension_segment(
                entry=entry, ctx=ctx, ext_q=ext_q, ext_width=ext_width,
                start=(ax, ay, az), end=end_pt,
            )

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
