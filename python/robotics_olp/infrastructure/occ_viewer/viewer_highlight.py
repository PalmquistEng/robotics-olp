"""Hover and selection highlights (instance and focused topology)."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from OCC.Core.AIS import AIS_Shaded, AIS_Shape, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_SOLID
from OCC.Core.BRep import BRep_Tool
from OCC.Core.Prs3d import Prs3d_LineAspect
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods
from OCC.Core.gp import gp_Pnt

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.infrastructure.occ_viewer.shape_display import (
    build_face_boundary_wires_compound,
    rgba_to_quantity_color,
)
from robotics_olp.infrastructure.occ_viewer.vertex_marker import (
    apply_marker_presentation,
    make_vertex_cross_ais,
)
from robotics_olp.infrastructure.occ_viewer.viewer_constants import topology_pick_key


class OccViewerHighlightMixin:
    """Hover overlays: face hover is orange edge wire only; edge/vertex wires; focused face selection is shaded fill + green boundary wire."""

    def _apply_hover_overlay_z_layer(self, ctx: Any, ais: Any) -> None:
        """Raise overlay to the top Z-layer without changing display mode."""
        try:
            from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Top

            ctx.SetZLayer(ais, Graphic3d_ZLayerId_Top, False)
        except (ImportError, TypeError, RuntimeError, AttributeError):
            try:
                from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Topmost

                ctx.SetZLayer(ais, Graphic3d_ZLayerId_Topmost, False)
            except (ImportError, TypeError, RuntimeError, AttributeError):
                pass
        try:
            ctx.Redisplay(ais, False)
        except (TypeError, RuntimeError):
            pass

    def _apply_topology_hover_wire_depth_bias(self, ctx: Any, overlay: AIS_Shape) -> None:
        """Bias wire depth so BRep edges on a face are not lost to the shaded face behind them.

        Face-hover wires lie in the surface; without polygon offset, much of the loop loses the
        depth test to tessellated triangles. Uses ``ViewerHighlightConfig.depth_offset``.
        """
        try:
            off = int(self._highlight.depth_offset)
        except (TypeError, ValueError):
            off = 4
        if off <= 0:
            return
        mode = None
        try:
            from OCC.Core.Aspect import Aspect_POM_Line

            mode = Aspect_POM_Line
        except ImportError:
            mode = 2  # Aspect_POM_Line (line primitives)
        try:
            # OCCT: positive offset pushes away from viewer; negative pulls toward (wins over body).
            overlay.SetPolygonOffsets(mode, -float(off), float(off))
        except (TypeError, RuntimeError, AttributeError):
            return
        try:
            ctx.Redisplay(overlay, False)
        except (TypeError, RuntimeError):
            pass

    def _apply_shaded_selection_face_presentation(
        self, ctx: Any, fill: AIS_Shape, face_rgba: tuple[float, ...],
    ) -> None:
        """Semi-transparent shaded face on the top Z-layer (not wireframe — preserves fill)."""
        try:
            fill.SetTransformPersistence(None)
        except (TypeError, RuntimeError):
            pass
        fill.SetColor(rgba_to_quantity_color(face_rgba))
        try:
            fill.SetDisplayMode(AIS_Shaded)
        except (TypeError, RuntimeError):
            pass
        try:
            ctx.SetDisplayMode(fill, AIS_Shaded, False)
        except (TypeError, RuntimeError, AttributeError):
            pass
        opacity = float(face_rgba[3]) if len(face_rgba) > 3 else 1.0
        transp = max(0.0, min(1.0, 1.0 - opacity))
        try:
            ctx.SetTransparency(fill, transp, False)
        except (TypeError, RuntimeError):
            pass
        self._apply_hover_overlay_z_layer(ctx, fill)

    def _apply_topology_wire_drawer(self, overlay: AIS_Shape, color: Any, line_px: float) -> None:
        """Explicit line/wire aspects so WF-only hover shapes draw reliably across OCCT builds."""
        drawer = overlay.Attributes()
        line = Prs3d_LineAspect(color, Aspect_TOL_SOLID, float(line_px))
        try:
            drawer.SetWireAspect(line)
            drawer.SetLineAspect(line)
        except (TypeError, RuntimeError, AttributeError):
            return
        try:
            drawer.SetWireDraw(True)
        except (TypeError, RuntimeError, AttributeError):
            pass

    def _display_face_topology_green_overlays(
        self, ctx: Any, face_shape: Any, loc: Any, *, unpickable: bool = True,
    ) -> tuple[AIS_Shape, AIS_Shape | None]:
        """Shaded ``selection_face`` fill plus ``selection_topology_wire`` boundary (if wires build).

        Shared by focused-instance face selection and measurement-mode face anchors (no ``_focused_uid``).
        """
        h = self._highlight
        fill = AIS_Shape(face_shape)
        ctx.SetLocation(fill, loc)
        ctx.Display(fill, False)
        self._apply_shaded_selection_face_presentation(ctx, fill, tuple(h.selection_face))
        if unpickable:
            try:
                fill.SetSelectable(False)
            except (AttributeError, TypeError, RuntimeError):
                pass
        ctx.Deactivate(fill)

        wire_ais: AIS_Shape | None = None
        try:
            wire_comp = build_face_boundary_wires_compound(face_shape)
        except (TypeError, RuntimeError, AttributeError):
            wire_comp = None
        if wire_comp is not None:
            line_px = float(self._topology_overlay_line_width())
            qc = rgba_to_quantity_color(h.selection_topology_wire)
            wov = AIS_Shape(wire_comp)
            wov.SetColor(qc)
            wov.SetWidth(line_px)
            self._apply_topology_wire_drawer(wov, qc, line_px)
            try:
                wov.SetDisplayMode(AIS_WireFrame)
            except (TypeError, RuntimeError):
                pass
            ctx.SetLocation(wov, loc)
            ctx.Display(wov, False)
            try:
                ctx.SetDisplayMode(wov, AIS_WireFrame, False)
            except (TypeError, RuntimeError, AttributeError):
                pass
            if unpickable:
                try:
                    wov.SetSelectable(False)
                except (AttributeError, TypeError, RuntimeError):
                    pass
            apply_marker_presentation(ctx, wov)
            self._apply_topology_hover_wire_depth_bias(ctx, wov)
            ctx.Deactivate(wov)
            wire_ais = wov
        return fill, wire_ais

    def _display_face_hover_all_edges_wire(self, face_shape: Any, loc: Any) -> AIS_Shape | None:
        """All BRep edges of the hovered face (outer loop, holes, seams) in ``hover_boundary_line``."""
        ctx = self._viewport.context
        h = self._highlight
        line_px = self._topology_hover_boundary_line_width()
        try:
            wire = build_face_boundary_wires_compound(face_shape)
        except (TypeError, RuntimeError, AttributeError):
            return None
        if wire is None:
            return None
        qc = rgba_to_quantity_color(h.hover_boundary_line)
        overlay = AIS_Shape(wire)
        overlay.SetColor(qc)
        overlay.SetWidth(line_px)
        self._apply_topology_wire_drawer(overlay, qc, line_px)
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
        apply_marker_presentation(ctx, overlay)
        try:
            overlay.SetSelectable(False)
        except (AttributeError, TypeError, RuntimeError):
            pass
        self._apply_hover_overlay_z_layer(ctx, overlay)
        self._apply_topology_hover_wire_depth_bias(ctx, overlay)
        return overlay

    def _set_face_hover_overlays(self, face_shape: Any, loc: Any, _instance_id: UUID) -> None:
        """Face hover: part face unchanged; all face edges in ``hover_boundary_line`` (orange wire)."""
        self._hover_subshape_overlay = None
        self._hover_face_boundary_overlay = self._display_face_hover_all_edges_wire(face_shape, loc)

    def _display_wire_hover_overlay(self, shape: Any, loc: Any) -> AIS_Shape:
        """Shared wireframe hover presentation (honors ``SetWidth`` / topology hover config)."""
        ctx = self._viewport.context
        h = self._highlight
        overlay = AIS_Shape(shape)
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
        apply_marker_presentation(ctx, overlay)
        try:
            overlay.SetSelectable(False)
        except (AttributeError, TypeError, RuntimeError):
            pass
        self._apply_hover_overlay_z_layer(ctx, overlay)
        return overlay

    def _display_measurement_anchor_edge_wire(self, shape: Any, loc: Any) -> AIS_Shape:
        """Committed measurement anchor edge: same wire treatment as focused topology selection."""
        ctx = self._viewport.context
        h = self._highlight
        line_px = float(self._topology_overlay_line_width())
        qc = rgba_to_quantity_color(h.selection_topology_wire)
        overlay = AIS_Shape(shape)
        overlay.SetColor(qc)
        overlay.SetWidth(line_px)
        self._apply_topology_wire_drawer(overlay, qc, line_px)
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
        apply_marker_presentation(ctx, overlay)
        try:
            overlay.SetSelectable(False)
        except (AttributeError, TypeError, RuntimeError):
            pass
        self._apply_hover_overlay_z_layer(ctx, overlay)
        self._apply_topology_hover_wire_depth_bias(ctx, overlay)
        return overlay

    def _add_instance_hover_wire_overlay(self, uid: UUID) -> None:
        """Whole-instance hover: wire copy of the part at the same AIS location."""
        ais_main = self._uuid_to_ais.get(uid)
        ci = self._uuid_to_instance.get(uid)
        if ais_main is None or ci is None or ci.part.occ_shape is None:
            return
        ctx = self._viewport.context
        loc = ctx.Location(ais_main)
        overlay = self._display_wire_hover_overlay(ci.part.occ_shape, loc)
        self._hover_instance_wire_overlays.append(overlay)

    def _clear_hover_instance_wire_overlays(self) -> None:
        ctx = self._viewport.context
        for overlay in self._hover_instance_wire_overlays:
            try:
                ctx.Remove(overlay, False)
            except (TypeError, RuntimeError):
                pass
        self._hover_instance_wire_overlays.clear()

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

    def _display_topology_vertex_hover(self, ctx: Any, sub_shape: Any, loc: Any) -> None:
        """Orange cross at vertex (shared unfocused / focused topology hover)."""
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

    def _clear_hover_subshape_overlay(self) -> None:
        """Remove transient face/edge hover overlay (focused-instance topology hover)."""
        ctx = self._viewport.context
        for name in ("_hover_face_boundary_overlay", "_hover_subshape_overlay"):
            ais = getattr(self, name, None)
            if ais is None:
                continue
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
            setattr(self, name, None)

    def _clear_detected_dynamic_highlight(self) -> None:
        """Clear AIS MoveTo detection state without forcing a full viewer redraw."""
        ctx = self._viewport.context
        try:
            ctx.ClearDetected(False)
        except (AttributeError, TypeError, RuntimeError):
            pass

    def _clear_hover_hilight(self) -> None:
        """Remove all programmatic hover highlights."""
        self._clear_hover_instance_wire_overlays()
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

        if self._focused_uid is None and result.mode in (PickMode.FACE, PickMode.EDGE, PickMode.VERTEX):
            sub_shape = self._subshape_from_pick_result_unfocused(result)
            ais_obj = self._uuid_to_ais.get(result.instance_id)
            if sub_shape is not None and ais_obj is not None:
                loc = ctx.Location(ais_obj)
                if result.mode == PickMode.VERTEX:
                    self._display_topology_vertex_hover(ctx, sub_shape, loc)
                elif result.mode == PickMode.FACE:
                    self._set_face_hover_overlays(sub_shape, loc, result.instance_id)
                else:
                    self._hover_subshape_overlay = self._display_wire_hover_overlay(sub_shape, loc)
                self._hover_applied_key = incoming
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
                    self._display_topology_vertex_hover(ctx, sub_shape, loc)
                    self._hover_applied_key = incoming
                ctx.UpdateCurrentViewer()
                return
            if result.mode in (PickMode.FACE, PickMode.EDGE):
                sub_shape = self._get_subshape_from_result(result)
                ais_obj = self._uuid_to_ais.get(result.instance_id)
                if sub_shape is not None and ais_obj is not None:
                    loc = ctx.Location(ais_obj)
                    if result.mode == PickMode.FACE:
                        self._set_face_hover_overlays(sub_shape, loc, result.instance_id)
                    else:
                        self._hover_subshape_overlay = self._display_wire_hover_overlay(sub_shape, loc)
                    self._hover_applied_key = incoming
                ctx.UpdateCurrentViewer()
                return
            ctx.UpdateCurrentViewer()
            return

        if result.instance_id is not None and result.mode == PickMode.INSTANCE:
            self._add_instance_hover_wire_overlay(result.instance_id)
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
            h = self._highlight
            if result.mode == PickMode.VERTEX:
                color = rgba_to_quantity_color(h.selection_topology_wire)
                w = max(2.0, float(h.vertex_marker_arm_width_px))
                p = BRep_Tool.Pnt(topods.Vertex(sub_shape))
                arm_px = float(h.vertex_marker_radius_px)
                half = self._vertex_half_arm_mm(p.Transformed(loc.Transformation()), arm_px)
                overlay = make_vertex_cross_ais(p, color, w, half_arm_mm=half)
                ctx.SetColor(overlay, color, False)
                ctx.SetLocation(overlay, loc)
                self._selection_vertex_tune = (p, loc, arm_px)
                ctx.Display(overlay, False)
                apply_marker_presentation(ctx, overlay)
                ctx.Deactivate(overlay)
                self._selection_overlay = overlay
                self._selection_face_boundary_overlay = None
            elif result.mode == PickMode.FACE:
                fill, wov = self._display_face_topology_green_overlays(ctx, sub_shape, loc)
                self._selection_overlay = fill
                self._selection_face_boundary_overlay = wov
            else:
                self._selection_face_boundary_overlay = None
                overlay = AIS_Shape(sub_shape)
                line_px = float(self._topology_overlay_line_width())
                qc = rgba_to_quantity_color(h.selection_topology_wire)
                overlay.SetColor(qc)
                overlay.SetWidth(line_px)
                self._apply_topology_wire_drawer(overlay, qc, line_px)
                ctx.SetLocation(overlay, loc)
                ctx.Display(overlay, False)
                apply_marker_presentation(ctx, overlay)
                self._apply_hover_overlay_z_layer(ctx, overlay)
                self._apply_topology_hover_wire_depth_bias(ctx, overlay)
                ctx.Deactivate(overlay)
                self._selection_overlay = overlay
            self._selection_topology_key = topology_pick_key(result)
            self._selection_topology_pick = result
        finally:
            if focused:
                self._clear_detected_dynamic_highlight()
            ctx.UpdateCurrentViewer()

    def clear_measurement_anchor_highlights(self) -> None:
        """Remove measurement anchor overlays (crosses and topology wires)."""
        ctx = self._viewport.context
        for ais in getattr(self, "_measurement_anchor_overlays", []) or []:
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
        self._measurement_anchor_overlays = []
        self._measurement_anchor_tunes = []
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def set_measurement_anchor_highlights(
        self,
        anchors: list[tuple[PickResult, Point3 | None]],
    ) -> None:
        """Draw committed anchors: face = shaded green + boundary wire; edge = green wire; vertex/POI = cross."""
        self.clear_measurement_anchor_highlights()
        if not anchors:
            return
        ctx = self._viewport.context
        h = self._highlight
        color = rgba_to_quantity_color(h.selection_topology_wire)
        w = max(2.0, float(h.vertex_marker_arm_width_px))
        self._measurement_anchor_overlays = []
        self._measurement_anchor_tunes = []
        identity_loc = TopLoc_Location()
        arm_px = float(h.measurement_selected_arm_px)
        for pick, world in anchors:
            if pick.mode == PickMode.EDGE and pick.edge_index is not None:
                sub = self._subshape_from_pick_result_unfocused(pick)
                ais_obj = self._uuid_to_ais.get(pick.instance_id)
                if sub is not None and ais_obj is not None:
                    loc = ctx.Location(ais_obj)
                    ow = self._display_measurement_anchor_edge_wire(sub, loc)
                    self._measurement_anchor_overlays.append(ow)
                continue
            if pick.mode == PickMode.FACE and pick.face_index is not None:
                sub = self._subshape_from_pick_result_unfocused(pick)
                ais_obj = self._uuid_to_ais.get(pick.instance_id)
                if sub is not None and ais_obj is not None:
                    loc = ctx.Location(ais_obj)
                    fill, wov = self._display_face_topology_green_overlays(ctx, sub, loc)
                    self._measurement_anchor_overlays.append(fill)
                    if wov is not None:
                        self._measurement_anchor_overlays.append(wov)
                continue
            if world is None:
                continue
            p = gp_Pnt(float(world[0]), float(world[1]), float(world[2]))
            arm = self._vertex_half_arm_mm(p, arm_px)
            ais = make_vertex_cross_ais(p, color, w, half_arm_mm=arm)
            ctx.Display(ais, False)
            apply_marker_presentation(ctx, ais)
            try:
                ais.SetSelectable(False)
            except (AttributeError, TypeError, RuntimeError):
                pass
            try:
                ctx.Deactivate(ais)
            except (TypeError, RuntimeError):
                pass
            self._measurement_anchor_overlays.append(ais)
            self._measurement_anchor_tunes.append((ais, p, identity_loc, arm_px))
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def set_assembly_hover_instances(self, instance_ids: set[UUID] | None) -> None:
        if self._ais_drives_hover:
            return
        ctx = self._viewport.context
        self._clear_hover_hilight()
        if instance_ids is not None:
            for uid in instance_ids:
                self._add_instance_hover_wire_overlay(uid)
        ctx.UpdateCurrentViewer()
