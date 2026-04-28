"""Hover and selection highlights (instance and focused topology)."""

from __future__ import annotations

from dataclasses import dataclass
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
    resolve_instance_face_display_rgba,
    rgba_lift_value_soft_desaturate,
    rgba_to_quantity_color,
    suppress_isolines_on_drawer,
)
from robotics_olp.infrastructure.occ_viewer.vertex_marker import (
    apply_marker_presentation,
    apply_shaded_topology_overlay_presentation,
    make_vertex_screen_plane_cross_ais,
)
from robotics_olp.infrastructure.occ_viewer.viewer_constants import topology_pick_key


def _restyle_ais_shape(ctx: Any, ais: Any, color: Any, line_px: float) -> None:
    """Post-tint an already-displayed AIS so the final color/width match a later style override.

    Used for committed-measurement edge/face anchor overlays, whose creation helpers bake
    in the active-pick green palette. We re-set color and (for wireframe) line width, then
    ``Redisplay`` so the change reaches the scene without re-computing the shape.
    """
    if ais is None:
        return
    try:
        ais.SetColor(color)
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        ais.SetWidth(float(line_px))
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        ctx.Redisplay(ais, False)
    except (TypeError, RuntimeError, AttributeError):
        pass


@dataclass(frozen=True)
class AnchorOverlayStyle:
    """Visual override for persistent measurement-anchor overlays.

    When ``None`` the builder uses the active-pick green topology style (selection
    color, active arm/line widths). When set, the builder applies *color_rgba* to
    POI crosses and post-tints edge/face overlays, plus uses *arm_px* / *line_px*
    for sizing. Used by committed measurements to render muted black reference
    markers instead of the "currently selected" green.
    """

    color_rgba: tuple[float, float, float, float]
    arm_px: float
    line_px: float


class OccViewerHighlightMixin:
    """Hover overlays: brightened face fill + grey edges; edge halo+core; vertex dots; instance outline."""

    # ------------------------------------------------------------------
    # Section-aware AIS lookup + clip-plane forwarding
    # ------------------------------------------------------------------

    def _pickable_ais_for_uid(self, uid: UUID | None) -> Any | None:
        """Look up an AIS by uid across the regular and section-cap registries.

        Synthetic cap instances live in ``_section_cap_uuid_to_ais``,
        not ``_uuid_to_ais``; without this fall-through the hover and
        selection paths can't find the AIS for a picked cap and the
        overlay never gets created.
        """
        if uid is None:
            return None
        ais = self._uuid_to_ais.get(uid)
        if ais is not None:
            return ais
        cap_map = getattr(self, "_section_cap_uuid_to_ais", None)
        if cap_map is None:
            return None
        return cap_map.get(uid)

    def _is_section_cap_uid(self, uid: UUID | None) -> bool:
        """Return True iff *uid* points at a synthetic section-cap instance."""
        if uid is None:
            return False
        cap_map = getattr(self, "_section_cap_uuid_to_ais", None)
        if cap_map is None:
            return False
        return uid in cap_map

    def _forward_section_clipping_to_active_hover_overlays(
        self, instance_id: UUID | None,
    ) -> None:
        """Apply :meth:`_apply_section_clip_to_overlay` to every live hover overlay.

        Single-call helper run at the end of each hover dispatch
        branch — keeps the dispatcher itself unaware of which exact
        overlay slots got populated. For cap-owned overlays this
        also promotes them onto a depth-tested Z-layer so any
        un-clipped geometry sitting in front of the cap (e.g. a
        cylinder rising through the cut plane) properly occludes
        the highlight, rather than the highlight bleeding through.
        """
        for name in (
            "_hover_subshape_overlay",
            "_hover_subshape_halo_overlay",
            "_hover_face_shaded_overlay",
            "_hover_face_boundary_overlay",
            "_hover_vertex_overlay",
        ):
            self._apply_section_clip_to_overlay(
                getattr(self, name, None), instance_id,
            )
        if self._is_section_cap_uid(instance_id):
            self._make_active_hover_overlays_depth_aware_for_cap()

    def _apply_section_clip_to_overlay(
        self, overlay: Any | None, instance_id: UUID | None,
    ) -> None:
        """Mirror body clipping onto a hover/selection overlay AIS.

        Section clipping is per-object (``_attach_clip_plane_to_view``
        attaches the ``Graphic3d_ClipPlane`` to each model AIS, not to
        the view), so a freshly-displayed overlay AIS will render
        un-cut by default. We forward every active section's plane
        onto the overlay so a hovered body edge stops at the section
        boundary — matching the body that owns it.

        Cap overlays are deliberately **not** clipped at all: the
        cap's BRep is already trimmed against every other section
        (see ``_clip_cap_by_other_planes_local``) so its faces,
        edges, and vertices live entirely inside the kept volume.
        Forwarding clip planes onto cap overlays additionally tends
        to discard the very intersection edges / vertices the user
        wants to highlight — those lie exactly on another section's
        cut plane and get culled by floating-point edge effects, so
        hover/selection visuals appear to vanish on the cut line.
        Skipping clip-plane attachment lets the trimmed BRep alone
        decide what's visible.
        """
        if overlay is None:
            return
        if self._is_section_cap_uid(instance_id):
            return
        attach = getattr(self, "attach_active_section_clips_to_ais", None)
        if not callable(attach):
            return
        attach(overlay)

    def _make_overlay_depth_aware_for_cap(self, overlay: Any | None) -> None:
        """Promote a cap-hover/selection overlay AIS to a depth-tested layer.

        Ordinary topology hover/selection overlays sit on the custom
        topology overlay Z-layer (depth-test **off**) so the highlight
        always paints on top of the underlying body — useful for
        regular geometry where the user wants to see exactly which
        face they hovered, even if it's slightly behind something.

        Section caps are different: a cap face lives on the cut
        plane, and **un-clipped** geometry (e.g. a cylinder rising
        through the cut plane from above) genuinely sits *in front
        of* the cap. With depth-test off, the cap overlay paints
        across the cylinder too, making it look like the highlight
        bleeds into clipped material. We move the overlay to the
        ``Default`` Z-layer (depth-test on) and bias its polygon
        offset toward the camera so it still wins the depth fight
        with the cap face it sits on, while losing cleanly to any
        body in front.
        """
        if overlay is None:
            return
        ctx = self._viewport.context
        try:
            from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Default
        except ImportError:
            return
        moved = False
        for args in ((overlay, Graphic3d_ZLayerId_Default),
                     (overlay, int(Graphic3d_ZLayerId_Default))):
            try:
                ctx.SetZLayer(*args)
                moved = True
                break
            except (TypeError, RuntimeError, AttributeError):
                continue
        if not moved:
            return
        try:
            from OCC.Core.Aspect import Aspect_POM_All

            mode = Aspect_POM_All
        except ImportError:
            mode = 3  # Aspect_POM_All (lines + fills)
        try:
            overlay.SetPolygonOffsets(mode, -1.0, -1.0)
        except (TypeError, RuntimeError, AttributeError):
            pass
        try:
            ctx.Redisplay(overlay, False)
        except (TypeError, RuntimeError):
            pass

    def _make_active_hover_overlays_depth_aware_for_cap(self) -> None:
        """Apply :meth:`_make_overlay_depth_aware_for_cap` to every live hover overlay slot."""
        for name in (
            "_hover_subshape_overlay",
            "_hover_subshape_halo_overlay",
            "_hover_face_shaded_overlay",
            "_hover_face_boundary_overlay",
            "_hover_vertex_overlay",
        ):
            self._make_overlay_depth_aware_for_cap(getattr(self, name, None))

    def _apply_topology_hover_wire_depth_bias(
        self, ctx: Any, overlay: AIS_Shape, *, offset_scale: float = 1.0,
    ) -> None:
        """Bias wire depth so BRep edges on a face are not lost to the shaded face behind them.

        Face-hover wires lie in the surface; without polygon offset, much of the loop loses the
        depth test to tessellated triangles. Uses ``ViewerHighlightConfig.depth_offset``.
        """
        try:
            off = int(round(float(self._highlight.depth_offset) * float(offset_scale)))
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
        apply_shaded_topology_overlay_presentation(ctx, fill)
        try:
            ctx.SetTransparency(fill, transp, False)
        except (TypeError, RuntimeError):
            pass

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
        self._apply_shaded_selection_face_presentation(ctx, fill, tuple(h.selection_face))
        ctx.Display(fill, False)
        apply_shaded_topology_overlay_presentation(ctx, fill)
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
            ctx.Display(wov, False)
            ctx.Deactivate(wov)
            wire_ais = wov
        return fill, wire_ais

    def _display_face_hover_all_edges_wire(
        self,
        face_shape: Any,
        loc: Any,
        boundary_rgba: tuple[float, ...] | None = None,
        *,
        line_width_px: float | None = None,
    ) -> AIS_Shape | None:
        """All BRep edges of the hovered face; color from *boundary_rgba* or ``hover_face_boundary_line``."""
        ctx = self._viewport.context
        h = self._highlight
        line_px = (
            float(line_width_px)
            if line_width_px is not None
            else self._topology_hover_boundary_line_width()
        )
        try:
            wire = build_face_boundary_wires_compound(face_shape)
        except (TypeError, RuntimeError, AttributeError):
            return None
        if wire is None:
            return None
        if boundary_rgba is not None:
            br = boundary_rgba
            qc = rgba_to_quantity_color(
                (float(br[0]), float(br[1]), float(br[2]), float(br[3]) if len(br) > 3 else 1.0),
            )
        else:
            qc = rgba_to_quantity_color(h.hover_face_boundary_line)
        overlay = AIS_Shape(wire)
        overlay.SetColor(qc)
        overlay.SetWidth(line_px)
        self._apply_topology_wire_drawer(overlay, qc, line_px)
        try:
            overlay.SetDisplayMode(AIS_WireFrame)
        except (TypeError, RuntimeError):
            pass
        ctx.SetLocation(overlay, loc)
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
        self._apply_topology_hover_wire_depth_bias(ctx, overlay)
        ctx.Display(overlay, False)
        return overlay

    def _display_topology_poi_owner_hint_wire(self, shape: Any, loc: Any) -> AIS_Shape:
        """Single wire (edge or compound) for SHIFT+POI owner hint — subtle white, measurement config."""
        ctx = self._viewport.context
        h = self._highlight
        rgba = tuple(h.measurement_shift_poi_owner_line)
        line_px = max(1.0, float(h.measurement_shift_poi_owner_line_px))
        qc = rgba_to_quantity_color(
            (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]) if len(rgba) > 3 else 1.0),
        )
        overlay = AIS_Shape(shape)
        overlay.SetColor(qc)
        overlay.SetWidth(line_px)
        self._apply_topology_wire_drawer(overlay, qc, line_px)
        try:
            overlay.SetDisplayMode(AIS_WireFrame)
        except (TypeError, RuntimeError):
            pass
        ctx.SetLocation(overlay, loc)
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
        self._apply_topology_hover_wire_depth_bias(ctx, overlay)
        ctx.Display(overlay, False)
        return overlay

    def _set_face_hover_overlays(self, face_shape: Any, loc: Any, instance_id: UUID) -> None:
        """Face hover: lightly lifted fill (surface just gets brighter) + orange boundary wire.

        The fill keeps the "lift value, don't recolour" behaviour so the user
        still sees the material under the hover. The boundary uses
        :attr:`hover_face_boundary_line` (orange) so every hover cue —
        instance outline, edge halo, vertex cross, face boundary — shares
        the same hue and reads as a single interaction layer.
        """
        ctx = self._viewport.context
        self._hover_subshape_overlay = None
        self._hover_subshape_halo_overlay = None
        h = self._highlight
        ci = self._uuid_to_instance.get(instance_id)
        if ci is not None and getattr(ci.part, "occ_shape", None) is not None:
            base = resolve_instance_face_display_rgba(ci, face_shape)
        else:
            base = (0.55, 0.56, 0.58, 1.0)
        lifted = rgba_lift_value_soft_desaturate(
            base,
            value_lift=float(h.hover_face_value_lift),
            saturation_scale=float(h.hover_face_saturation_scale),
        )
        alpha = max(0.05, min(1.0, float(h.hover_face_overlay_alpha)))
        rgba_overlay = (lifted[0], lifted[1], lifted[2], alpha)
        fill = AIS_Shape(face_shape)
        ctx.SetLocation(fill, loc)
        self._apply_shaded_selection_face_presentation(ctx, fill, rgba_overlay)
        ctx.Display(fill, False)
        apply_shaded_topology_overlay_presentation(ctx, fill)
        try:
            fill.SetSelectable(False)
        except (AttributeError, TypeError, RuntimeError):
            pass
        ctx.Deactivate(fill)
        self._hover_face_shaded_overlay = fill
        self._hover_face_boundary_overlay = self._display_face_hover_all_edges_wire(
            face_shape, loc,
        )

    def _display_instance_hover_outline(self, shape: Any, loc: Any) -> AIS_Shape:
        """Whole-part instance hover: orange BRep-edge outline (wire copy of the body).

        OCC's ``AIS_WireFrame`` would also draw U/V iso-parametric curves on
        every face in the drawer's default (grey) iso aspect, which show up
        as stray grey lines mixed with the orange hover wire. We zero out
        the iso aspects on this overlay's own drawer so only the real BRep
        edges (and face boundaries) render.
        """
        ctx = self._viewport.context
        h = self._highlight
        overlay = AIS_Shape(shape)
        overlay.SetColor(rgba_to_quantity_color(h.instance_hover_outline_line))
        overlay.SetWidth(max(1.0, float(h.instance_hover_outline_thickness_px)))
        try:
            suppress_isolines_on_drawer(overlay.Attributes())
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            overlay.SetDisplayMode(AIS_WireFrame)
        except (TypeError, RuntimeError):
            pass
        ctx.SetLocation(overlay, loc)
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
        ctx.Display(overlay, False)
        return overlay

    def _display_topology_edge_hover_halo_core(self, shape: Any, loc: Any) -> tuple[AIS_Shape, AIS_Shape]:
        """Edge hover: wide light-grey halo then narrow dark core (two AIS shapes)."""
        ctx = self._viewport.context
        h = self._highlight
        halo_px = max(1.0, float(h.hover_edge_halo_thickness_px))
        core_px = max(1.0, float(h.hover_edge_core_thickness_px))
        halo_q = rgba_to_quantity_color(h.hover_edge_halo_line)
        core_q = rgba_to_quantity_color(h.hover_edge_core_line)

        def _wire(color: Any, wpx: float) -> AIS_Shape:
            o = AIS_Shape(shape)
            o.SetColor(color)
            o.SetWidth(wpx)
            self._apply_topology_wire_drawer(o, color, wpx)
            try:
                o.SetDisplayMode(AIS_WireFrame)
            except (TypeError, RuntimeError):
                pass
            ctx.SetLocation(o, loc)
            try:
                ctx.SetDisplayMode(o, AIS_WireFrame, False)
            except (TypeError, RuntimeError, AttributeError):
                pass
            try:
                ctx.Deactivate(o)
            except (TypeError, RuntimeError):
                pass
            apply_marker_presentation(ctx, o)
            try:
                o.SetSelectable(False)
            except (AttributeError, TypeError, RuntimeError):
                pass
            return o

        halo = _wire(halo_q, halo_px)
        core = _wire(core_q, core_px)
        self._apply_topology_hover_wire_depth_bias(ctx, halo, offset_scale=0.45)
        self._apply_topology_hover_wire_depth_bias(ctx, core, offset_scale=1.0)
        ctx.Display(halo, False)
        ctx.Display(core, False)
        return halo, core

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
        self._apply_topology_hover_wire_depth_bias(ctx, overlay)
        ctx.Display(overlay, False)
        return overlay

    def _add_instance_hover_wire_overlay(self, uid: UUID) -> None:
        """Whole-instance hover: wire copy of the part at the same AIS location."""
        ais_main = self._uuid_to_ais.get(uid)
        ci = self._uuid_to_instance.get(uid)
        if ais_main is None or ci is None or ci.part.occ_shape is None:
            return
        ctx = self._viewport.context
        loc = ctx.Location(ais_main)
        overlay = self._display_instance_hover_outline(ci.part.occ_shape, loc)
        self._apply_section_clip_to_overlay(overlay, uid)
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
        """Remove the transient vertex hover marker."""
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
        """View-aligned 2D + cross at vertex (topology hover)."""
        p = BRep_Tool.Pnt(topods.Vertex(sub_shape))
        h = self._highlight
        color = rgba_to_quantity_color(h.hover_vertex_dot_fill)
        arm_px = float(h.hover_vertex_dot_radius_px)
        w = max(2.25, float(h.vertex_marker_arm_width_px))
        world = p.Transformed(loc.Transformation())
        half = self._vertex_half_arm_mm(world, arm_px)
        view = self._viewport.view
        overlay = make_vertex_screen_plane_cross_ais(p, color, w, loc, view, half_arm_mm=half)
        ctx.SetColor(overlay, color, False)
        ctx.SetLocation(overlay, loc)
        apply_marker_presentation(ctx, overlay)
        ctx.Display(overlay, False)
        self._hover_vertex_tune = (p, loc, arm_px)
        try:
            ctx.Deactivate(overlay)
        except (TypeError, RuntimeError):
            pass
        self._hover_vertex_overlay = overlay

    def _clear_hover_subshape_overlay(self) -> None:
        """Remove transient face/edge hover overlay (focused-instance topology hover)."""
        ctx = self._viewport.context
        for name in (
            "_hover_subshape_halo_overlay",
            "_hover_subshape_overlay",
            "_hover_face_shaded_overlay",
            "_hover_face_boundary_overlay",
        ):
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
            ais_obj = self._pickable_ais_for_uid(result.instance_id)
            if sub_shape is not None and ais_obj is not None:
                loc = ctx.Location(ais_obj)
                if result.mode == PickMode.VERTEX:
                    self._display_topology_vertex_hover(ctx, sub_shape, loc)
                elif result.mode == PickMode.FACE:
                    if (
                        getattr(result, "measurement_poi_owner_hint", False)
                        and getattr(result, "measurement_face_boundary_only", False)
                    ):
                        h = self._highlight
                        rgba = tuple(h.measurement_shift_poi_owner_line)
                        lw = max(1.0, float(h.measurement_shift_poi_owner_line_px))
                        self._hover_face_boundary_overlay = self._display_face_hover_all_edges_wire(
                            sub_shape, loc, rgba, line_width_px=lw,
                        )
                    else:
                        self._set_face_hover_overlays(sub_shape, loc, result.instance_id)
                elif getattr(result, "measurement_poi_owner_hint", False):
                    self._hover_subshape_overlay = self._display_topology_poi_owner_hint_wire(
                        sub_shape, loc,
                    )
                else:
                    halo, core = self._display_topology_edge_hover_halo_core(sub_shape, loc)
                    self._hover_subshape_halo_overlay = halo
                    self._hover_subshape_overlay = core
                self._forward_section_clipping_to_active_hover_overlays(
                    result.instance_id,
                )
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
                ais_obj = self._pickable_ais_for_uid(result.instance_id)
                if sub_shape is not None and ais_obj is not None:
                    loc = ctx.Location(ais_obj)
                    self._display_topology_vertex_hover(ctx, sub_shape, loc)
                    self._forward_section_clipping_to_active_hover_overlays(
                        result.instance_id,
                    )
                    self._hover_applied_key = incoming
                ctx.UpdateCurrentViewer()
                return
            if result.mode in (PickMode.FACE, PickMode.EDGE):
                sub_shape = self._get_subshape_from_result(result)
                ais_obj = self._pickable_ais_for_uid(result.instance_id)
                if sub_shape is not None and ais_obj is not None:
                    loc = ctx.Location(ais_obj)
                    if result.mode == PickMode.FACE:
                        self._set_face_hover_overlays(sub_shape, loc, result.instance_id)
                    else:
                        halo, core = self._display_topology_edge_hover_halo_core(sub_shape, loc)
                        self._hover_subshape_halo_overlay = halo
                        self._hover_subshape_overlay = core
                    self._forward_section_clipping_to_active_hover_overlays(
                        result.instance_id,
                    )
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

            ais_obj = self._pickable_ais_for_uid(self._focused_uid)
            if ais_obj is None:
                return

            loc = ctx.Location(ais_obj)
            self._selection_vertex_tune = None
            h = self._highlight
            if result.mode == PickMode.VERTEX:
                p = BRep_Tool.Pnt(topods.Vertex(sub_shape))
                world = p.Transformed(loc.Transformation())
                arm_px = float(h.selection_vertex_dot_radius_px)
                w = max(2.5, float(h.vertex_marker_arm_width_px))
                half = self._vertex_half_arm_mm(world, arm_px)
                qc = rgba_to_quantity_color(h.selection_topology_wire)
                view = self._viewport.view
                overlay = make_vertex_screen_plane_cross_ais(p, qc, w, loc, view, half_arm_mm=half)
                ctx.SetLocation(overlay, loc)
                ctx.SetColor(overlay, qc, False)
                apply_marker_presentation(ctx, overlay)
                ctx.Display(overlay, False)
                try:
                    overlay.SetSelectable(False)
                except (AttributeError, TypeError, RuntimeError):
                    pass
                try:
                    ctx.Deactivate(overlay)
                except (TypeError, RuntimeError):
                    pass
                self._selection_vertex_tune = (p, loc, arm_px)
                self._selection_overlay = overlay
                self._selection_vertex_ring_overlay = None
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
                try:
                    overlay.SetDisplayMode(AIS_WireFrame)
                except (TypeError, RuntimeError):
                    pass
                try:
                    ctx.SetDisplayMode(overlay, AIS_WireFrame, False)
                except (TypeError, RuntimeError, AttributeError):
                    pass
                ctx.SetLocation(overlay, loc)
                apply_marker_presentation(ctx, overlay)
                self._apply_topology_hover_wire_depth_bias(ctx, overlay)
                ctx.Display(overlay, False)
                ctx.Deactivate(overlay)
                self._selection_overlay = overlay
            self._selection_topology_key = topology_pick_key(result)
            self._selection_topology_pick = result
            is_cap_owner = self._is_section_cap_uid(result.instance_id)
            for ais in (
                self._selection_overlay,
                self._selection_face_boundary_overlay,
                getattr(self, "_selection_vertex_ring_overlay", None),
            ):
                self._apply_section_clip_to_overlay(ais, result.instance_id)
                if is_cap_owner:
                    self._make_overlay_depth_aware_for_cap(ais)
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

    def build_measurement_anchor_overlays(
        self,
        anchors: list[tuple[PickResult, Point3 | None]],
        *,
        style: AnchorOverlayStyle | None = None,
    ) -> tuple[list[Any], list[tuple[Any, gp_Pnt, TopLoc_Location, float]]]:
        """Create anchor overlays (face fill/boundary, edge wire, or POI cross) and return them.

        Pure builder: no instance-attribute mutation. The caller stores the overlays into
        whichever pool it needs (transient-pick highlights vs persistent committed
        measurement anchors) and is responsible for calling ``ctx.Remove`` on them when
        no longer needed. *tunes* entries drive camera-aware rescale of POI crosses.

        When *style* is provided, the active-pick green/arm/line defaults are replaced
        with *style.color* / *style.arm_px* / *style.line_px* (edge & face overlays are
        post-tinted and re-widened; POI crosses are built at the overridden size).
        """
        ctx = self._viewport.context
        h = self._highlight
        if style is None:
            color = rgba_to_quantity_color(h.selection_topology_wire)
            line_w = max(2.0, float(h.vertex_marker_arm_width_px))
            arm_px = float(h.measurement_selected_arm_px)
        else:
            color = rgba_to_quantity_color(style.color_rgba)
            line_w = max(1.0, float(style.line_px))
            arm_px = float(style.arm_px)
        identity_loc = TopLoc_Location()
        overlays: list[Any] = []
        tunes: list[tuple[Any, gp_Pnt, TopLoc_Location, float]] = []
        for pick, world in anchors:
            # Subshape-tinted overlays (edge wire / face fill + border) are
            # only used as visual feedback when we *don't* yet have an
            # explicit anchor world point — i.e. during the picking phase
            # for edges whose anchor is a nearest-point computation that
            # depends on the next pick. As soon as a ``world`` is known
            # (committed dim or FACE click-point) we render only a marker
            # at the anchor so the underlying topology keeps its native
            # shading instead of getting re-tinted (black for committed /
            # green for active) across an entire face or edge.
            if pick.mode == PickMode.EDGE and pick.edge_index is not None and world is None:
                sub = self._subshape_from_pick_result_unfocused(pick)
                ais_obj = self._pickable_ais_for_uid(pick.instance_id)
                if sub is not None and ais_obj is not None:
                    loc = ctx.Location(ais_obj)
                    ow = self._display_measurement_anchor_edge_wire(sub, loc)
                    if style is not None:
                        _restyle_ais_shape(ctx, ow, color, line_w)
                    self._apply_section_clip_to_overlay(ow, pick.instance_id)
                    if self._is_section_cap_uid(pick.instance_id):
                        self._make_overlay_depth_aware_for_cap(ow)
                    overlays.append(ow)
                continue
            if pick.mode == PickMode.FACE and pick.face_index is not None and world is None:
                sub = self._subshape_from_pick_result_unfocused(pick)
                ais_obj = self._pickable_ais_for_uid(pick.instance_id)
                if sub is not None and ais_obj is not None:
                    loc = ctx.Location(ais_obj)
                    fill, wov = self._display_face_topology_green_overlays(ctx, sub, loc)
                    if style is not None:
                        _restyle_ais_shape(ctx, fill, color, line_w)
                        if wov is not None:
                            _restyle_ais_shape(ctx, wov, color, line_w)
                    self._apply_section_clip_to_overlay(fill, pick.instance_id)
                    self._apply_section_clip_to_overlay(wov, pick.instance_id)
                    if self._is_section_cap_uid(pick.instance_id):
                        self._make_overlay_depth_aware_for_cap(fill)
                        self._make_overlay_depth_aware_for_cap(wov)
                    overlays.append(fill)
                    if wov is not None:
                        overlays.append(wov)
                continue
            if world is None:
                continue
            p = gp_Pnt(float(world[0]), float(world[1]), float(world[2]))
            arm = self._vertex_half_arm_mm(p, arm_px)
            view = self._viewport.view
            ais = make_vertex_screen_plane_cross_ais(
                p, color, line_w, identity_loc, view, half_arm_mm=arm,
            )
            apply_marker_presentation(ctx, ais)
            ctx.Display(ais, False)
            try:
                ais.SetSelectable(False)
            except (AttributeError, TypeError, RuntimeError):
                pass
            try:
                ctx.Deactivate(ais)
            except (TypeError, RuntimeError):
                pass
            # POI cross markers stay un-clipped: they're a single
            # screen-anchored point, and clipping the cross arms
            # against a section plane the user picked *on* would
            # often hide the marker exactly where they need to see it.
            overlays.append(ais)
            tunes.append((ais, p, identity_loc, arm_px))
        return overlays, tunes

    def set_measurement_anchor_highlights(
        self,
        anchors: list[tuple[PickResult, Point3 | None]],
    ) -> None:
        """Draw transient-pick anchor highlights (single shared pool; replaces any previous set)."""
        self.clear_measurement_anchor_highlights()
        if not anchors:
            return
        overlays, tunes = self.build_measurement_anchor_overlays(anchors)
        self._measurement_anchor_overlays = overlays
        self._measurement_anchor_tunes = tunes
        ctx = self._viewport.context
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
