"""Measurement: snap hover / candidates / anchors (view-aligned + markers where appropriate)."""

from __future__ import annotations

import logging

from OCC.Core.AIS import AIS_Shape
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.gp import gp_Pnt

from robotics_olp.core_types import Point3
from robotics_olp.infrastructure.occ_viewer.shape_display import rgba_to_quantity_color
from robotics_olp.infrastructure.occ_viewer.vertex_marker import (
    apply_marker_presentation,
    make_vertex_cross_ais,
    make_vertex_screen_plane_cross_ais,
    replace_vertex_cross_shape,
    replace_vertex_screen_plane_cross_shape,
)

log = logging.getLogger(__name__)


def _snap_cross_unpickable(ais: AIS_Shape) -> None:
    """Keep POI / anchor crosses from intercepting ``MoveTo`` picking on the body underneath."""
    try:
        ais.SetSelectable(False)
    except (AttributeError, TypeError, RuntimeError):
        pass


def _identity_location() -> TopLoc_Location:
    return TopLoc_Location()


class OccViewerMeasurementSnapMixin:
    """Measurement snap markers (view-plane + for vertex-style hover / POI points)."""

    def clear_snap(self) -> None:
        ctx = self._viewport.context
        self._measure_snap_hover_vertex_style = False
        if getattr(self, "_measure_snap_hover_ais", None) is not None:
            try:
                ctx.Remove(self._measure_snap_hover_ais, False)
            except (TypeError, RuntimeError):
                pass
            self._measure_snap_hover_ais = None
        self._measure_snap_hover_tune = None
        for ais in getattr(self, "_measure_snap_point_aiss", []) or []:
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
        self._measure_snap_point_aiss = []
        self._measure_snap_point_tunes = []
        for ais in getattr(self, "_measure_snap_alt_aiss", []) or []:
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
        self._measure_snap_alt_aiss = []
        self._measure_snap_alt_tunes = []
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def set_snap_hover_and_points(
        self,
        hover_pos: Point3 | None,
        points: list[Point3],
        candidates: list[Point3] | None = None,
        *,
        hover_arm_px: float | None = None,
        alt_arm_px: float | None = None,
        alt_line_px: float | None = None,
        hover_match_vertex_cross: bool = False,
    ) -> None:
        self._measure_snap_last_hover = hover_pos
        self._measure_snap_last_points = list(points)
        self._measure_snap_last_alts = list(candidates) if candidates else None

        if not hasattr(self, "_measure_snap_hover_ais"):
            self._measure_snap_hover_ais: AIS_Shape | None = None
            self._measure_snap_hover_tune: tuple[gp_Pnt, TopLoc_Location, float] | None = None
            self._measure_snap_point_aiss: list[AIS_Shape] = []
            self._measure_snap_point_tunes: list[tuple[AIS_Shape, gp_Pnt, TopLoc_Location, float]] = []
            self._measure_snap_alt_aiss: list[AIS_Shape] = []
            self._measure_snap_alt_tunes: list[tuple[AIS_Shape, gp_Pnt, TopLoc_Location, float]] = []

        ctx = self._viewport.context
        h = self._highlight

        if hover_pos is None:
            self._measure_snap_hover_vertex_style = False
            if self._measure_snap_hover_ais is not None:
                try:
                    ctx.Remove(self._measure_snap_hover_ais, False)
                except (TypeError, RuntimeError):
                    pass
                self._measure_snap_hover_ais = None
                self._measure_snap_hover_tune = None
        else:
            self._measure_snap_hover_vertex_style = bool(hover_match_vertex_cross)
            hp = gp_Pnt(float(hover_pos[0]), float(hover_pos[1]), float(hover_pos[2]))
            if hover_match_vertex_cross:
                arm_px = float(h.hover_vertex_dot_radius_px)
                col = rgba_to_quantity_color(h.measurement_hover)
                lw = max(2.0, float(h.vertex_marker_arm_width_px) * 0.9)
            else:
                arm_px = float(hover_arm_px) if hover_arm_px is not None else float(h.measurement_hover_arm_px)
                col = rgba_to_quantity_color(h.measurement_hover)
                lw = max(float(h.vertex_marker_arm_width_px), 2.0)
            arm = self._vertex_half_arm_mm(hp, arm_px)
            loc0 = _identity_location()
            view = self._viewport.view
            if self._measure_snap_hover_ais is not None:
                want_plane = bool(hover_match_vertex_cross)
                has_plane = bool(getattr(self._measure_snap_hover_ais, "_robotics_screen_plane_cross", False))
                if want_plane != has_plane:
                    try:
                        ctx.Remove(self._measure_snap_hover_ais, False)
                    except (TypeError, RuntimeError):
                        pass
                    self._measure_snap_hover_ais = None
                    self._measure_snap_hover_tune = None
            if self._measure_snap_hover_ais is None:
                if hover_match_vertex_cross:
                    self._measure_snap_hover_ais = make_vertex_screen_plane_cross_ais(
                        hp, col, lw, loc0, view, half_arm_mm=arm,
                    )
                else:
                    self._measure_snap_hover_ais = make_vertex_cross_ais(hp, col, lw, half_arm_mm=arm)
                apply_marker_presentation(ctx, self._measure_snap_hover_ais)
                ctx.Display(self._measure_snap_hover_ais, False)
                _snap_cross_unpickable(self._measure_snap_hover_ais)
            else:
                try:
                    if hover_match_vertex_cross:
                        replace_vertex_screen_plane_cross_shape(
                            self._measure_snap_hover_ais, hp, arm, loc0, view,
                        )
                    else:
                        replace_vertex_cross_shape(self._measure_snap_hover_ais, hp, arm)
                    try:
                        ctx.SetColor(self._measure_snap_hover_ais, col, False)
                    except (TypeError, RuntimeError, AttributeError):
                        pass
                    try:
                        ctx.SetWidth(self._measure_snap_hover_ais, lw, False)
                    except (TypeError, RuntimeError, AttributeError):
                        pass
                    ctx.Redisplay(self._measure_snap_hover_ais, False)
                    _snap_cross_unpickable(self._measure_snap_hover_ais)
                except (TypeError, RuntimeError, AttributeError):
                    log.debug("measurement hover marker update failed", exc_info=True)
            self._measure_snap_hover_tune = (hp, loc0, arm_px)

        for ais in self._measure_snap_point_aiss:
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
        self._measure_snap_point_aiss = []
        self._measure_snap_point_tunes = []
        col = rgba_to_quantity_color(h.selection_topology_wire)
        lw = max(float(h.vertex_marker_arm_width_px), 2.0)
        view = self._viewport.view
        loc0 = _identity_location()
        for wp in points:
            p = gp_Pnt(float(wp[0]), float(wp[1]), float(wp[2]))
            arm = self._vertex_half_arm_mm(p, float(h.measurement_selected_arm_px))
            ais = make_vertex_screen_plane_cross_ais(p, col, lw, loc0, view, half_arm_mm=arm)
            apply_marker_presentation(ctx, ais)
            ctx.Display(ais, False)
            _snap_cross_unpickable(ais)
            self._measure_snap_point_aiss.append(ais)
            self._measure_snap_point_tunes.append(
                (ais, p, _identity_location(), float(h.measurement_selected_arm_px)),
            )

        alts = candidates or []
        for ais in self._measure_snap_alt_aiss:
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
        self._measure_snap_alt_aiss = []
        self._measure_snap_alt_tunes = []
        col = rgba_to_quantity_color(h.measurement_alternate)
        lw = max(
            float(alt_line_px) if alt_line_px is not None else float(h.measurement_alternate_line_px),
            3.0,
        )
        alt_px = float(alt_arm_px) if alt_arm_px is not None else float(h.measurement_alternate_arm_px)
        view = self._viewport.view
        loc0 = _identity_location()
        for wp in alts:
            p = gp_Pnt(float(wp[0]), float(wp[1]), float(wp[2]))
            arm = self._vertex_half_arm_mm(p, alt_px)
            ais = make_vertex_screen_plane_cross_ais(p, col, lw, loc0, view, half_arm_mm=arm)
            apply_marker_presentation(ctx, ais)
            ctx.Display(ais, False)
            _snap_cross_unpickable(ais)
            self._measure_snap_alt_aiss.append(ais)
            self._measure_snap_alt_tunes.append((ais, p, _identity_location(), alt_px))

        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def set_snap_hover(self, world_pos: Point3 | None) -> None:
        points: list[Point3] = getattr(self, "_measure_snap_last_points", [])
        alts = getattr(self, "_measure_snap_last_alts", None)
        vs = bool(world_pos is not None and getattr(self, "_measure_snap_hover_vertex_style", False))
        self.set_snap_hover_and_points(world_pos, points, alts, hover_match_vertex_cross=vs)

    def set_snap_points(self, points: list[Point3]) -> None:
        hover = getattr(self, "_measure_snap_last_hover", None)
        alts = getattr(self, "_measure_snap_last_alts", None)
        vs = bool(hover is not None and getattr(self, "_measure_snap_hover_vertex_style", False))
        self.set_snap_hover_and_points(hover, points, alts, hover_match_vertex_cross=vs)
