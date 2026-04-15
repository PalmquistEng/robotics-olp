"""Hover and selection highlights (instance and focused topology)."""

from __future__ import annotations

from uuid import UUID

from OCC.Core.AIS import AIS_Shape, AIS_WireFrame
from OCC.Core.BRep import BRep_Tool
from OCC.Core.TopoDS import topods

from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.infrastructure.occ_viewer.shape_display import rgba_to_quantity_color
from robotics_olp.infrastructure.occ_viewer.vertex_marker import (
    apply_marker_presentation,
    make_vertex_cross_ais,
)
from robotics_olp.infrastructure.occ_viewer.viewer_constants import SELECT_GREEN, topology_pick_key


class OccViewerHighlightMixin:
    """Programmatic Hilight, topology overlays, and assembly hover."""

    def _clear_hover_vertex_overlay(self) -> None:
        """Remove the transient vertex hover cross (wire AIS)."""
        if self._hover_vertex_overlay is None:
            return
        ctx = self._viewport.context
        try:
            self._hover_vertex_overlay.SetTransformPersistence(None)
        except (TypeError, RuntimeError):
            pass
        try:
            ctx.Remove(self._hover_vertex_overlay, False)
        except (TypeError, RuntimeError):
            pass
        self._hover_vertex_overlay = None
        self._hover_vertex_tune = None

    def _clear_hover_subshape_overlay(self) -> None:
        """Remove transient face/edge hover overlay (focused-instance topology hover)."""
        if self._hover_subshape_overlay is None:
            return
        ctx = self._viewport.context
        try:
            ctx.Remove(self._hover_subshape_overlay, False)
        except (TypeError, RuntimeError):
            pass
        self._hover_subshape_overlay = None

    def _clear_detected_dynamic_highlight(self) -> None:
        """Clear AIS MoveTo detection state without forcing a full viewer redraw."""
        ctx = self._viewport.context
        try:
            ctx.ClearDetected(False)
        except (AttributeError, TypeError, RuntimeError):
            pass

    def _clear_hover_hilight(self) -> None:
        """Remove all programmatic hover highlights."""
        ctx = self._viewport.context
        for ais in self._hover_hilighted:
            ctx.Unhilight(ais, False)
        self._hover_hilighted.clear()
        self._clear_hover_subshape_overlay()
        self._clear_hover_vertex_overlay()
        self._hover_applied_key = None

    def set_hover_highlight(self, result: PickResult | None) -> None:
        if self._ais_drives_hover:
            return
        ctx = self._viewport.context
        incoming = None if result is None else topology_pick_key(result)
        if incoming == self._hover_applied_key:
            if result is not None and self._topology_hover_redundant_with_selection(result):
                self._clear_detected_dynamic_highlight()
            return

        self._clear_hover_hilight()

        if result is None:
            self._clear_detected_dynamic_highlight()
            ctx.UpdateCurrentViewer()
            return

        if self._focused_uid is not None and result.instance_id == self._focused_uid:
            if self._topology_hover_redundant_with_selection(result):
                self._hover_applied_key = incoming
                self._clear_detected_dynamic_highlight()
                return
            if result.mode == PickMode.VERTEX:
                sub_shape = self._get_subshape_from_result(result)
                ais_obj = self._uuid_to_ais.get(result.instance_id)
                if sub_shape is not None and ais_obj is not None:
                    loc = ctx.Location(ais_obj)
                    p = BRep_Tool.Pnt(topods.Vertex(sub_shape))
                    h = self._highlight
                    color = rgba_to_quantity_color(h.hover_line)
                    w = max(1.5, float(h.vertex_marker_arm_width_px) * 0.85)
                    arm_px = float(h.vertex_marker_radius_hover_px)
                    half = self._vertex_half_arm_mm(p.Transformed(loc.Transformation()), arm_px)
                    overlay = make_vertex_cross_ais(p, color, w, half_arm_mm=half)
                    ctx.SetColor(overlay, color, False)
                    ctx.SetLocation(overlay, loc)
                    ctx.Display(overlay, False)
                    apply_marker_presentation(ctx, overlay)
                    self._hover_vertex_tune = (p, loc, arm_px)
                    try:
                        ctx.Deactivate(overlay)
                    except (TypeError, RuntimeError):
                        pass
                    self._hover_vertex_overlay = overlay
                    self._hover_applied_key = incoming
                ctx.UpdateCurrentViewer()
                return
            if result.mode in (PickMode.FACE, PickMode.EDGE):
                sub_shape = self._get_subshape_from_result(result)
                ais_obj = self._uuid_to_ais.get(result.instance_id)
                if sub_shape is not None and ais_obj is not None:
                    h = self._highlight
                    loc = ctx.Location(ais_obj)
                    overlay = AIS_Shape(sub_shape)
                    overlay.SetColor(rgba_to_quantity_color(h.hover_line))
                    overlay.SetWidth(self._topology_hover_overlay_line_width())
                    try:
                        overlay.SetDisplayMode(AIS_WireFrame)
                    except (TypeError, RuntimeError):
                        pass
                    ctx.SetLocation(overlay, loc)
                    ctx.Display(overlay, False)
                    try:
                        ctx.SetDisplayMode(overlay, AIS_WireFrame, False)
                    except (TypeError, RuntimeError, AttributeError):
                        pass
                    try:
                        ctx.Deactivate(overlay)
                    except (TypeError, RuntimeError):
                        pass
                    self._hover_subshape_overlay = overlay
                    self._hover_applied_key = incoming
                ctx.UpdateCurrentViewer()
                return
            ctx.UpdateCurrentViewer()
            return

        if result.instance_id is not None:
            ais = self._uuid_to_ais.get(result.instance_id)
            if ais is not None:
                ctx.Hilight(ais, False)
                self._hover_hilighted.append(ais)
        self._hover_applied_key = incoming
        ctx.UpdateCurrentViewer()

    def set_selection_highlight(self, result: PickResult | None) -> None:
        ctx = self._viewport.context
        self._hover_applied_key = None
        focused = self._focused_uid is not None
        if focused:
            if result is None:
                self._clear_hover_subshape_overlay()
                self._clear_hover_vertex_overlay()
            elif (
                result.instance_id == self._focused_uid
                and result.mode in (PickMode.FACE, PickMode.EDGE, PickMode.VERTEX)
            ):
                self._clear_hover_subshape_overlay()
                self._clear_hover_vertex_overlay()
        self._clear_selection_overlay()
        try:
            if result is None or self._focused_uid is None:
                return
            if result.instance_id != self._focused_uid:
                return

            sub_shape = self._get_subshape_from_result(result)
            if sub_shape is None:
                return

            ais_obj = self._uuid_to_ais.get(self._focused_uid)
            if ais_obj is None:
                return

            loc = ctx.Location(ais_obj)
            self._selection_vertex_tune = None
            if result.mode == PickMode.VERTEX:
                h = self._highlight
                color = rgba_to_quantity_color(h.selection_line)
                w = max(2.0, float(h.vertex_marker_arm_width_px))
                p = BRep_Tool.Pnt(topods.Vertex(sub_shape))
                arm_px = float(h.vertex_marker_radius_px)
                half = self._vertex_half_arm_mm(p.Transformed(loc.Transformation()), arm_px)
                overlay = make_vertex_cross_ais(p, color, w, half_arm_mm=half)
                ctx.SetColor(overlay, color, False)
                ctx.SetLocation(overlay, loc)
                self._selection_vertex_tune = (p, loc, arm_px)
            else:
                overlay = AIS_Shape(sub_shape)
                overlay.SetColor(SELECT_GREEN)
                overlay.SetWidth(self._topology_overlay_line_width())
                ctx.SetLocation(overlay, loc)

            ctx.Display(overlay, False)
            if result.mode == PickMode.VERTEX:
                apply_marker_presentation(ctx, overlay)
            ctx.Deactivate(overlay)
            self._selection_overlay = overlay
            self._selection_topology_key = topology_pick_key(result)
            self._selection_topology_pick = result
        finally:
            if focused:
                self._clear_detected_dynamic_highlight()
            ctx.UpdateCurrentViewer()

    def set_assembly_hover_instances(self, instance_ids: set[UUID] | None) -> None:
        if self._ais_drives_hover:
            return
        ctx = self._viewport.context
        self._clear_hover_hilight()
        if instance_ids is not None:
            for uid in instance_ids:
                ais = self._uuid_to_ais.get(uid)
                if ais is not None:
                    ctx.Hilight(ais, False)
                    self._hover_hilighted.append(ais)
        ctx.UpdateCurrentViewer()
