"""Committed measurement dimensions (distance = line + arrows + 3D text).

* Dimension line + arrow V's are **3D world-space** ``AIS_Shape`` objects. Arrows are
  *camera-aware*: their width axis lies in the current screen plane, so they do not
  look squashed when the view rotates.

* Label text is a ``Graphic3d_Structure`` drawn with ``Prs3d_Text.Draw`` — the same
  low-level text path pythonocc's own ``Viewer3d.DisplayMessage`` uses. It sidesteps
  the ``AIS_TextLabel`` crash (``Standard_NullObject`` in its text aspect) while still
  giving us a camera-facing 3D billboard string that we size from a pixel target via
  :meth:`OccViewer._world_mm_per_pixel_at`, so text appears roughly constant on screen.

* Short segments (screen length < ``measurement_dim_short_threshold_px``) flip both
  arrows outward (tips still anchored at the endpoints, bodies extending away from
  the segment) and the label snaps beside one endpoint instead of sitting on the
  midpoint.

Everything is rebuilt when the camera changes via
:meth:`OccViewerMeasurementDisplayMixin.refresh_measurement_displays_scale`, called
from :meth:`OccViewer.refresh_vertex_marker_scale`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import UUID

from OCC.Core.Addons import Font_FontAspect_Bold
from OCC.Core.AIS import AIS_Shaded, AIS_Shape, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_SOLID
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
)
from OCC.Core.Graphic3d import (
    Graphic3d_HTA_CENTER,
    Graphic3d_HTA_LEFT,
    Graphic3d_Structure,
    Graphic3d_VTA_BOTTOM,
    Graphic3d_VTA_CENTER,
    Graphic3d_ZLayerId_Topmost,
)
from OCC.Core.Prs3d import Prs3d_LineAspect, Prs3d_Text, Prs3d_TextAspect
from OCC.Core.Quantity import Quantity_Color
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.gp import gp_Pnt, gp_Vec

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.selection import PickResult
from robotics_olp.infrastructure.occ_viewer.shape_display import rgba_to_quantity_color

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerHighlightConfig

log = logging.getLogger(__name__)


@dataclass
class _DimensionDisplay:
    """Per-measurement AIS bundle + anchors for camera-aware rebuilds."""

    p1: Point3
    p2: Point3
    text: str
    line_ais: AIS_Shape
    arrow_ais: AIS_Shape
    short_on_screen: bool = False
    text_struct: Graphic3d_Structure | None = None
    text_aspect_ref: Prs3d_TextAspect | None = None  # keep aspect alive (SWIG ownership)
    extra_ais: list[Any] = field(default_factory=list)
    # Anchor overlays (face fills, edge wires, POI crosses) pinned to this measurement so
    # the user keeps seeing "what was picked" after commit. *anchor_tunes* feeds the
    # camera-aware cross rescale in ``OccViewer.refresh_vertex_marker_scale``.
    anchor_overlays: list[Any] = field(default_factory=list)
    anchor_tunes: list[tuple[Any, gp_Pnt, TopLoc_Location, float]] = field(default_factory=list)


def _vec_len(v: gp_Vec) -> float:
    return float(v.Magnitude())


def _scaled(v: gp_Vec, factor: float) -> gp_Vec:
    """Return a new ``gp_Vec`` = ``v * factor`` (``gp_Vec`` has no copy-ctor overload in pythonocc)."""
    return gp_Vec(v.X() * float(factor), v.Y() * float(factor), v.Z() * float(factor))


def _screen_perp_world(dim_dir: gp_Vec, view_dir: gp_Vec) -> gp_Vec:
    """Unit vector perpendicular to *dim_dir* and lying in the screen plane.

    Fallback to world-up / world-X if the dim line is parallel to the view ray.
    """
    perp = dim_dir.Crossed(view_dir)
    if perp.SquareMagnitude() < 1e-18:
        perp = dim_dir.Crossed(gp_Vec(0.0, 0.0, 1.0))
    if perp.SquareMagnitude() < 1e-18:
        perp = dim_dir.Crossed(gp_Vec(1.0, 0.0, 0.0))
    perp.Normalize()
    return perp


def _build_line_compound(p1: gp_Pnt, p2: gp_Pnt) -> TopoDS_Compound:
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    builder.Add(comp, BRepBuilderAPI_MakeEdge(p1, p2).Edge())
    return comp


def _build_arrow_compound(
    p1: gp_Pnt,
    p2: gp_Pnt,
    view_dir: gp_Vec,
    arrow_length_mm: float,
    arrow_half_width_mm: float,
    *,
    flipped: bool,
) -> TopoDS_Compound:
    """Solid filled triangle arrow heads at each endpoint, width axis in the screen plane.

    *flipped* is ``True`` when the two arrows should point **outward** (short-segment mode).
    Each arrow is a planar triangle (tip at the endpoint, two base corners offset along
    the screen-perp) built as a ``TopoDS_Face`` so it renders solid-filled when displayed
    in shaded mode.
    """
    d = gp_Vec(p1, p2)
    if _vec_len(d) < 1e-9:
        comp = TopoDS_Compound()
        BRep_Builder().MakeCompound(comp)
        return comp
    d.Normalize()
    perp = _screen_perp_world(d, view_dir)
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)

    def _triangle_face(tip: gp_Pnt, base_center: gp_Pnt, half_perp: gp_Vec) -> object | None:
        base_l = base_center.Translated(_scaled(half_perp, -1.0))
        base_r = base_center.Translated(half_perp)
        try:
            poly = BRepBuilderAPI_MakePolygon(tip, base_l, base_r, True)
            wire = poly.Wire()
            face_mk = BRepBuilderAPI_MakeFace(wire, True)
            if not face_mk.IsDone():
                return None
            return face_mk.Face()
        except (TypeError, RuntimeError, AttributeError):
            return None

    half_perp = _scaled(perp, arrow_half_width_mm)

    body1 = _scaled(d, arrow_length_mm if not flipped else -arrow_length_mm)
    base1 = p1.Translated(body1)
    face1 = _triangle_face(p1, base1, half_perp)
    if face1 is not None:
        builder.Add(comp, face1)

    body2 = _scaled(d, -arrow_length_mm if not flipped else arrow_length_mm)
    base2 = p2.Translated(body2)
    face2 = _triangle_face(p2, base2, half_perp)
    if face2 is not None:
        builder.Add(comp, face2)

    return comp


def _make_wire_ais(
    shape: TopoDS_Compound, color: Quantity_Color, width_px: float,
) -> AIS_Shape:
    ais = AIS_Shape(shape)
    try:
        ais.SetDisplayMode(AIS_WireFrame)
    except (TypeError, RuntimeError):
        pass
    try:
        ais.SetWidth(float(width_px))
    except (TypeError, RuntimeError):
        pass
    drawer = ais.Attributes()
    la = Prs3d_LineAspect(color, Aspect_TOL_SOLID, float(width_px))
    drawer.SetWireAspect(la)
    drawer.SetLineAspect(la)
    try:
        drawer.SetWireDraw(True)
    except (TypeError, RuntimeError):
        pass
    try:
        drawer.SetFaceBoundaryDraw(False)
    except (TypeError, RuntimeError):
        pass
    ais.SetColor(color)
    return ais


def _make_shaded_ais(shape: TopoDS_Compound, color: Quantity_Color) -> AIS_Shape:
    """AIS shape rendered as flat-shaded solid (for filled arrow triangles).

    Face boundary is suppressed so we see only the uniformly coloured triangle, and the
    drawer uses the same color as the fill to avoid shading gradients on small arrows.
    """
    ais = AIS_Shape(shape)
    try:
        ais.SetDisplayMode(AIS_Shaded)
    except (TypeError, RuntimeError):
        pass
    try:
        ais.SetColor(color)
    except (TypeError, RuntimeError):
        pass
    drawer = ais.Attributes()
    try:
        drawer.SetFaceBoundaryDraw(False)
    except (TypeError, RuntimeError):
        pass
    return ais


def _push_to_topmost(ctx: Any, ais: Any) -> None:
    """Move *ais* to ``Graphic3d_ZLayerId_Topmost`` so it draws on top of the model."""
    if ais is None:
        return
    try:
        ctx.SetZLayer(ais, Graphic3d_ZLayerId_Topmost)
    except (TypeError, RuntimeError, AttributeError):
        pass


def _make_text_structure(
    struc_mgr: Any,
    pos: gp_Pnt,
    text: str,
    color: Quantity_Color,
    height_px: float,
    halign: int,
    valign: int,
) -> tuple[Graphic3d_Structure | None, Prs3d_TextAspect | None]:
    """Create a ``Graphic3d_Structure`` displaying *text* anchored at *pos*.

    Mirrors the working pattern in pythonocc's ``Viewer3d.DisplayMessage``. ``SetHeight``
    on this pipeline uses **pixels** (Graphic3d's text aspect renders at a fixed screen
    size by default), so *height_px* is passed through directly. Returning the aspect
    handle lets the caller pin it into their Python-side state to avoid SWIG
    garbage-collecting a live C++ reference.
    """
    try:
        struct = Graphic3d_Structure(struc_mgr)
        aspect = Prs3d_TextAspect()
        aspect.SetColor(color)
        aspect.SetHeight(float(height_px))
        try:
            aspect.SetFontAspect(Font_FontAspect_Bold)
        except (TypeError, RuntimeError, AttributeError):
            pass
        try:
            aspect.SetHorizontalJustification(halign)
        except (TypeError, RuntimeError, AttributeError):
            pass
        try:
            aspect.SetVerticalJustification(valign)
        except (TypeError, RuntimeError, AttributeError):
            pass
        Prs3d_Text.Draw(struct.CurrentGroup(), aspect, text, pos)
        try:
            struct.SetZLayer(Graphic3d_ZLayerId_Topmost)
        except (TypeError, RuntimeError, AttributeError):
            pass
        struct.Display()
        return struct, aspect
    except (TypeError, RuntimeError, AttributeError):
        log.debug("dim text struct create failed", exc_info=True)
        return None, None


def _erase_text_structure(struct: Graphic3d_Structure | None) -> None:
    if struct is None:
        return
    try:
        struct.Erase()
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        struct.Clear()
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        struct.Remove()
    except (TypeError, RuntimeError, AttributeError):
        pass


class OccViewerMeasurementDisplayMixin:
    """Committed DISTANCE measurement dimensions (line + arrows + 3D text)."""

    _measurement_displays: dict[UUID, _DimensionDisplay]

    def _ensure_measurement_displays(self) -> dict[UUID, _DimensionDisplay]:
        d = getattr(self, "_measurement_displays", None)
        if d is None:
            d = {}
            self._measurement_displays = d
        return d

    def _struc_mgr(self) -> Any | None:
        try:
            return self._viewport.display.struc_mgr
        except (AttributeError, TypeError, RuntimeError):
            return None

    def _tear_down_entry(self, entry: _DimensionDisplay) -> None:
        ctx = self._viewport.context
        for ais in (
            entry.line_ais,
            entry.arrow_ais,
            *entry.extra_ais,
            *entry.anchor_overlays,
        ):
            if ais is None:
                continue
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
        _erase_text_structure(entry.text_struct)
        entry.text_struct = None
        entry.text_aspect_ref = None
        entry.anchor_overlays = []
        entry.anchor_tunes = []

    def clear_measurements(self) -> None:
        """Remove every committed measurement dimension (line, arrows, text, anchors)."""
        ctx = self._viewport.context
        for entry in list(self._ensure_measurement_displays().values()):
            self._tear_down_entry(entry)
        self._measurement_displays = {}
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def remove_measurement(self, measurement_id: UUID) -> None:
        """Remove the dimension for *measurement_id* if present."""
        displays = self._ensure_measurement_displays()
        entry = displays.pop(measurement_id, None)
        if entry is None:
            return
        self._tear_down_entry(entry)
        ctx = self._viewport.context
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def add_distance_measurement(
        self,
        measurement_id: UUID,
        p1_world: Point3,
        p2_world: Point3,
        label_text: str,
        anchors: list[tuple[PickResult, Point3 | None]] | None = None,
    ) -> None:
        """Display a distance dimension (black line + arrows + 3D text + persistent anchors).

        *anchors* — optional list of ``(PickResult, world_point)`` pairs that will be drawn
        as persistent overlays (POI crosses / edge wires / face fills) tied to this
        measurement id, so the user keeps seeing which picks produced this dimension.
        """
        displays = self._ensure_measurement_displays()
        if measurement_id in displays:
            self.remove_measurement(measurement_id)

        h: ViewerHighlightConfig = self._highlight
        ctx = self._viewport.context
        line_q = rgba_to_quantity_color(h.measurement_dim_line_color)
        text_q = rgba_to_quantity_color(h.measurement_dim_text_color)

        dx = float(p2_world[0]) - float(p1_world[0])
        dy = float(p2_world[1]) - float(p1_world[1])
        dz = float(p2_world[2]) - float(p1_world[2])
        if (dx * dx + dy * dy + dz * dz) < 1e-12:
            log.info("skip dimension: coincident anchors (d≈0)")
            return

        p1 = gp_Pnt(float(p1_world[0]), float(p1_world[1]), float(p1_world[2]))
        p2 = gp_Pnt(float(p2_world[0]), float(p2_world[1]), float(p2_world[2]))

        line_shape = _build_line_compound(p1, p2)
        line_ais = _make_wire_ais(line_shape, line_q, float(h.measurement_dim_line_px))
        try:
            ctx.Display(line_ais, False)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("dim line Display failed", exc_info=True)
            return
        try:
            ctx.Deactivate(line_ais)
        except (TypeError, RuntimeError, AttributeError):
            pass
        _push_to_topmost(ctx, line_ais)

        arrow_shape, short = self._build_arrow_compound_for(p1, p2)
        arrow_ais = _make_shaded_ais(arrow_shape, line_q)
        try:
            ctx.Display(arrow_ais, False)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("dim arrows Display failed", exc_info=True)
        try:
            ctx.Deactivate(arrow_ais)
        except (TypeError, RuntimeError, AttributeError):
            pass
        _push_to_topmost(ctx, arrow_ais)

        entry = _DimensionDisplay(
            p1=p1_world,
            p2=p2_world,
            text=label_text,
            line_ais=line_ais,
            arrow_ais=arrow_ais,
            short_on_screen=short,
        )
        displays[measurement_id] = entry
        self._rebuild_text(entry, text_q)
        if anchors and hasattr(self, "build_measurement_anchor_overlays"):
            try:
                from robotics_olp.infrastructure.occ_viewer.viewer_highlight import (
                    AnchorOverlayStyle,
                )

                style = AnchorOverlayStyle(
                    color_rgba=tuple(h.measurement_committed_anchor_color),
                    arm_px=float(h.measurement_committed_anchor_arm_px),
                    line_px=float(h.measurement_committed_anchor_line_px),
                )
                overlays, tunes = self.build_measurement_anchor_overlays(
                    anchors, style=style,
                )
                entry.anchor_overlays = overlays
                entry.anchor_tunes = tunes
            except (TypeError, RuntimeError, AttributeError):
                log.debug("persistent anchor overlay build failed", exc_info=True)
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def refresh_measurement_displays_scale(self) -> None:
        """Rebuild arrow / text geometry for the current camera (called on camera change)."""
        displays = self._ensure_measurement_displays()
        if not displays:
            return
        ctx = self._viewport.context
        h: ViewerHighlightConfig = self._highlight
        line_q = rgba_to_quantity_color(h.measurement_dim_line_color)
        text_q = rgba_to_quantity_color(h.measurement_dim_text_color)
        for entry in displays.values():
            p1 = gp_Pnt(float(entry.p1[0]), float(entry.p1[1]), float(entry.p1[2]))
            p2 = gp_Pnt(float(entry.p2[0]), float(entry.p2[1]), float(entry.p2[2]))
            arrow_shape, short = self._build_arrow_compound_for(p1, p2)
            try:
                entry.arrow_ais.SetShape(arrow_shape)
                entry.arrow_ais.SetColor(line_q)
                ctx.Redisplay(entry.arrow_ais, False)
                _push_to_topmost(ctx, entry.arrow_ais)
            except (TypeError, RuntimeError, AttributeError):
                log.debug("arrow rebuild failed", exc_info=True)
            entry.short_on_screen = short
            self._rebuild_text(entry, text_q)
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def _rebuild_text(
        self, entry: _DimensionDisplay, text_color: Quantity_Color,
    ) -> None:
        """Destroy any previous text structure, then draw a fresh one at the current anchor."""
        _erase_text_structure(entry.text_struct)
        entry.text_struct = None
        entry.text_aspect_ref = None
        struc_mgr = self._struc_mgr()
        if struc_mgr is None:
            return
        anchor, height_px, halign, valign = self._dim_label_layout(entry)
        if anchor is None:
            return
        struct, aspect = _make_text_structure(
            struc_mgr, anchor, entry.text, text_color, height_px, halign, valign,
        )
        entry.text_struct = struct
        entry.text_aspect_ref = aspect

    # ---- builders ---------------------------------------------------------

    def _dim_screen_length_px(self, p1: gp_Pnt, p2: gp_Pnt) -> float | None:
        pw1 = (float(p1.X()), float(p1.Y()), float(p1.Z()))
        pw2 = (float(p2.X()), float(p2.Y()), float(p2.Z()))
        s1 = self.project_world_to_screen(pw1) if hasattr(self, "project_world_to_screen") else None
        s2 = self.project_world_to_screen(pw2) if hasattr(self, "project_world_to_screen") else None
        if s1 is None or s2 is None:
            return None
        dx = float(s1[0]) - float(s2[0])
        dy = float(s1[1]) - float(s2[1])
        return (dx * dx + dy * dy) ** 0.5

    def _build_arrow_compound_for(
        self, p1: gp_Pnt, p2: gp_Pnt,
    ) -> tuple[TopoDS_Compound, bool]:
        h: ViewerHighlightConfig = self._highlight
        view = self._viewport.view
        cam = view.Camera()
        view_dir = gp_Vec(cam.Direction())

        mid_w = gp_Pnt(
            0.5 * (p1.X() + p2.X()),
            0.5 * (p1.Y() + p2.Y()),
            0.5 * (p1.Z() + p2.Z()),
        )
        mm_per_px = self._world_mm_per_pixel_at(mid_w)
        arrow_len_mm = max(0.05, float(h.measurement_dim_arrow_length_px) * mm_per_px)
        arrow_hw_mm = max(0.025, float(h.measurement_dim_arrow_half_width_px) * mm_per_px)

        screen_len = self._dim_screen_length_px(p1, p2)
        threshold = float(h.measurement_dim_short_threshold_px)
        short = screen_len is not None and screen_len < threshold
        comp = _build_arrow_compound(
            p1, p2, view_dir, arrow_len_mm, arrow_hw_mm, flipped=short,
        )
        return comp, short

    def _dim_label_layout(
        self, entry: _DimensionDisplay,
    ) -> tuple[gp_Pnt | None, float, int, int]:
        """Return (world anchor, pixel text height, HTA, VTA) for the dimension label.

        Because ``Prs3d_TextAspect.SetHeight`` on ``Graphic3d_Structure`` uses *pixels*
        (the text is not scaled with zoom), the anchor is a plain world point and only
        the offset from it is converted from pixels to mm via ``_world_mm_per_pixel_at``.

        * Long segment → centred above midpoint (``HTA_CENTER`` / ``VTA_BOTTOM``),
          shifted along the screen-space perpendicular by ``measurement_dim_text_offset_px``.
        * Short segment → left-justified, vertically centred next to the flipped arrow
          past p2, offset by one arrow length plus the text offset.
        """
        h: ViewerHighlightConfig = self._highlight
        view = self._viewport.view
        cam = view.Camera()
        view_dir = gp_Vec(cam.Direction())

        p1 = gp_Pnt(float(entry.p1[0]), float(entry.p1[1]), float(entry.p1[2]))
        p2 = gp_Pnt(float(entry.p2[0]), float(entry.p2[1]), float(entry.p2[2]))
        mid_w = gp_Pnt(
            0.5 * (p1.X() + p2.X()),
            0.5 * (p1.Y() + p2.Y()),
            0.5 * (p1.Z() + p2.Z()),
        )
        mm_per_px = self._world_mm_per_pixel_at(mid_w)
        height_px = float(h.measurement_dim_text_height_px)
        offset_mm = float(h.measurement_dim_text_offset_px) * mm_per_px

        d = gp_Vec(p1, p2)
        if _vec_len(d) < 1e-9:
            return mid_w, height_px, Graphic3d_HTA_CENTER, Graphic3d_VTA_CENTER
        d.Normalize()
        perp = _screen_perp_world(d, view_dir)

        if entry.short_on_screen:
            along = float(h.measurement_dim_arrow_length_px) * mm_per_px + offset_mm
            anchor = p2.Translated(_scaled(d, along))
            return anchor, height_px, Graphic3d_HTA_LEFT, Graphic3d_VTA_CENTER

        anchor = mid_w.Translated(_scaled(perp, offset_mm))
        return anchor, height_px, Graphic3d_HTA_CENTER, Graphic3d_VTA_BOTTOM
