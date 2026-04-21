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
from robotics_olp.domain.model.measurement import MeasurementMethod
from robotics_olp.domain.model.selection import PickResult
from robotics_olp.infrastructure.occ_viewer.shape_display import rgba_to_quantity_color

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerHighlightConfig

log = logging.getLogger(__name__)


@dataclass
class _DimensionDisplay:
    """Per-measurement AIS bundle + anchors for camera-aware rebuilds.

    ``p1`` / ``p2`` are the **original** world anchors (the user picks). For projected
    methods (``PROJECTED_X/Y/Z``) the dim line / arrows / text render between the
    *projected* endpoints ``e1`` / ``e2``; ``extension_ais`` then contains dotted
    connectors from each original anchor to its projected endpoint. For ``FREE`` the
    line renders directly between ``p1`` and ``p2`` and ``extension_ais`` stays empty.
    """

    p1: Point3
    p2: Point3
    text: str
    line_ais: AIS_Shape
    arrow_ais: AIS_Shape
    method: MeasurementMethod = MeasurementMethod.FREE
    short_on_screen: bool = False
    text_struct: Graphic3d_Structure | None = None
    text_aspect_ref: Prs3d_TextAspect | None = None  # keep aspect alive (SWIG ownership)
    extension_ais: list[Any] = field(default_factory=list)
    extra_ais: list[Any] = field(default_factory=list)
    # Anchor overlays (face fills, edge wires, POI crosses) pinned to this measurement so
    # the user keeps seeing "what was picked" after commit. *anchor_tunes* feeds the
    # camera-aware cross rescale in ``OccViewer.refresh_vertex_marker_scale``.
    anchor_overlays: list[Any] = field(default_factory=list)
    anchor_tunes: list[tuple[Any, gp_Pnt, TopLoc_Location, float]] = field(default_factory=list)
    # Original anchors list passed to ``add_distance_measurement`` — kept so the
    # overlays can be rebuilt in a different style when the user activates or
    # deactivates this measurement (green vs. black cross / wire).
    anchors: list[tuple[PickResult, Point3 | None]] = field(default_factory=list)

    def effective_endpoints(self) -> tuple[Point3, Point3]:
        """Return the two world points the dim line / arrows render between."""
        return _dim_endpoints(self.p1, self.p2, self.method)


def _vec_len(v: gp_Vec) -> float:
    return float(v.Magnitude())


def _point_segment_distance_px(
    px: float, py: float, ax: float, ay: float, bx: float, by: float,
) -> float:
    """Euclidean distance from point (px,py) to segment AB in screen px."""
    dx = float(bx) - float(ax)
    dy = float(by) - float(ay)
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-9:
        ex = float(px) - float(ax)
        ey = float(py) - float(ay)
        return (ex * ex + ey * ey) ** 0.5
    t = ((float(px) - float(ax)) * dx + (float(py) - float(ay)) * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    cx = float(ax) + t * dx
    cy = float(ay) + t * dy
    ex = float(px) - cx
    ey = float(py) - cy
    return (ex * ex + ey * ey) ** 0.5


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


_AXIS_BY_METHOD: dict[MeasurementMethod, int] = {
    MeasurementMethod.PROJECTED_X: 0,
    MeasurementMethod.PROJECTED_Y: 1,
    MeasurementMethod.PROJECTED_Z: 2,
}


def _dim_endpoints(
    p1: Point3, p2: Point3, method: MeasurementMethod,
) -> tuple[Point3, Point3]:
    """Return the two world points the dimension line renders between for *method*.

    * ``FREE`` → the original picks (``p1``, ``p2``).
    * ``PROJECTED_X/Y/Z`` → a segment **parallel to that axis** passing through the
      midpoint of ``p1`` and ``p2`` on the two *other* coordinates. The segment's
      length equals ``|p2.axis - p1.axis|`` which is exactly the projected distance.
      Using the midpoint for the other two coords keeps the dim line centred on the
      original picks so the extension lines stay short and symmetric.
    """
    axis = _AXIS_BY_METHOD.get(method)
    if axis is None:
        return p1, p2
    mid = (
        0.5 * (float(p1[0]) + float(p2[0])),
        0.5 * (float(p1[1]) + float(p2[1])),
        0.5 * (float(p1[2]) + float(p2[2])),
    )
    e1 = tuple(float(p1[i]) if i == axis else mid[i] for i in range(3))
    e2 = tuple(float(p2[i]) if i == axis else mid[i] for i in range(3))
    return e1, e2  # type: ignore[return-value]


def _projected_distance_mm(
    p1: Point3, p2: Point3, method: MeasurementMethod,
) -> float:
    axis = _AXIS_BY_METHOD.get(method)
    if axis is None:
        dx = float(p2[0]) - float(p1[0])
        dy = float(p2[1]) - float(p1[1])
        dz = float(p2[2]) - float(p1[2])
        return (dx * dx + dy * dy + dz * dz) ** 0.5
    return abs(float(p2[axis]) - float(p1[axis]))


def _axis_direction(method: MeasurementMethod) -> gp_Vec | None:
    """Unit world-space direction for the projection axis, or ``None`` for ``FREE``.

    Used to orient arrows + label when a projected dimension collapses to zero length
    (e.g. two picks with the same X coordinate in ``PROJECTED_X``).
    """
    axis = _AXIS_BY_METHOD.get(method)
    if axis is None:
        return None
    components = [0.0, 0.0, 0.0]
    components[axis] = 1.0
    return gp_Vec(components[0], components[1], components[2])




def _build_arrow_compound(
    p1: gp_Pnt,
    p2: gp_Pnt,
    view_dir: gp_Vec,
    arrow_length_mm: float,
    arrow_half_width_mm: float,
    *,
    flipped: bool,
    direction_override: gp_Vec | None = None,
) -> TopoDS_Compound:
    """Solid filled triangle arrow heads at each endpoint, width axis in the screen plane.

    *flipped* is ``True`` when the two arrows should point **outward** (short-segment mode).
    Each arrow is a planar triangle (tip at the endpoint, two base corners offset along
    the screen-perp) built as a ``TopoDS_Face`` so it renders solid-filled when displayed
    in shaded mode.

    *direction_override* — optional unit vector used when ``p1 ≈ p2`` (e.g. a projected
    dimension collapsed to zero length). Without this, a zero-length segment has no
    direction and we'd render nothing; with it the two arrows can still be placed
    tip-to-tip along the projected axis so the user sees a "0 mm" dim with arrowheads.
    """
    d = gp_Vec(p1, p2)
    if _vec_len(d) < 1e-9:
        if direction_override is None or _vec_len(direction_override) < 1e-9:
            comp = TopoDS_Compound()
            BRep_Builder().MakeCompound(comp)
            return comp
        d = gp_Vec(
            direction_override.X(), direction_override.Y(), direction_override.Z(),
        )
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
    # Id of the "active" committed measurement — its anchor overlays are drawn in
    # the selection green, all others in the committed black. ``None`` while the
    # user is mid-pick (so the *to-be-replaced* old active gets demoted to black
    # the moment a new pick sequence starts) or when no committed dim exists.
    _active_measurement_id: UUID | None

    def _ensure_measurement_displays(self) -> dict[UUID, _DimensionDisplay]:
        d = getattr(self, "_measurement_displays", None)
        if d is None:
            d = {}
            self._measurement_displays = d
        if not hasattr(self, "_active_measurement_id"):
            self._active_measurement_id = None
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
            *entry.extension_ais,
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
        entry.extension_ais = []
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
        method: MeasurementMethod = MeasurementMethod.FREE,
    ) -> None:
        """Display a distance dimension (black line + arrows + 3D text + persistent anchors).

        *anchors* — optional list of ``(PickResult, world_point)`` pairs that will be drawn
        as persistent overlays (POI crosses / edge wires / face fills) tied to this
        measurement id, so the user keeps seeing which picks produced this dimension.

        *method* — initial projection. ``FREE`` draws between the original picks;
        ``PROJECTED_X/Y/Z`` draws an axis-aligned dim line through the midpoint of the
        picks with dotted extension lines back to each pick. Use
        :meth:`set_measurement_projection` (or cycle via
        :meth:`cycle_measurement_projection`) to change it later.
        """
        displays = self._ensure_measurement_displays()
        if measurement_id in displays:
            self.remove_measurement(measurement_id)

        h: ViewerHighlightConfig = self._highlight
        ctx = self._viewport.context
        line_q = rgba_to_quantity_color(h.measurement_dim_line_color)

        dx = float(p2_world[0]) - float(p1_world[0])
        dy = float(p2_world[1]) - float(p1_world[1])
        dz = float(p2_world[2]) - float(p1_world[2])
        if (dx * dx + dy * dy + dz * dz) < 1e-12:
            log.info("skip dimension: coincident anchors (d≈0)")
            return

        # The dim line + arrows are drawn between the *effective* endpoints of the chosen
        # method (same as p1/p2 for FREE, axis-aligned through the midpoint for projected
        # modes). We allocate placeholder AIS_Shape objects here and let the shared rebuild
        # path fill in geometry — this keeps FREE and projected modes in one code path
        # and makes `cycle_measurement_projection` a pure in-place rebuild.
        line_ais = _make_wire_ais(
            _build_line_compound(gp_Pnt(0, 0, 0), gp_Pnt(1, 0, 0)),
            line_q,
            float(h.measurement_dim_line_px),
        )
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

        arrow_ais = _make_shaded_ais(
            _build_line_compound(gp_Pnt(0, 0, 0), gp_Pnt(1, 0, 0)), line_q,
        )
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
            method=method,
            anchors=list(anchors) if anchors else [],
        )
        displays[measurement_id] = entry
        self._rebuild_dimension_geometry(entry)
        # Build anchor overlays up-front in the committed (inactive) style. The
        # controller's ``_on_measurement_committed`` hook immediately follows this
        # call with ``set_measurement_active(new_id)`` which re-styles them green
        # — so the momentary black flash is invisible in practice. Doing it in
        # two phases keeps this method free of "am I the active one" logic.
        if entry.anchors:
            self._rebuild_anchor_overlays_for(entry, active=False)
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def set_measurement_active(self, active_id: UUID | None) -> None:
        """Mark *active_id* as the active committed measurement (others → inactive).

        Restyles anchor overlays only — the dim line / arrows / text stay the same
        black drafting style regardless of active state so a scene with several
        dims still reads as one consistent annotation set. Pass ``None`` to
        demote everything to the inactive (black) style (used while the user is
        mid-pick on a new measurement).

        No-op if *active_id* is already active, so this is safe to call from
        every panel refresh without extra state tracking in the controller.
        """
        displays = self._ensure_measurement_displays()
        if self._active_measurement_id == active_id and displays:
            # Also bail when the set matches the existing styling — we only
            # skip in the common case where activation hasn't changed.
            return
        self._active_measurement_id = active_id
        if not displays:
            return
        for mid, entry in displays.items():
            if not entry.anchors:
                continue
            self._rebuild_anchor_overlays_for(entry, active=(mid == active_id))
        try:
            self._viewport.context.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def _rebuild_anchor_overlays_for(
        self, entry: _DimensionDisplay, *, active: bool,
    ) -> None:
        """Tear down *entry*'s anchor overlays and rebuild in the active/inactive style.

        Uses :class:`AnchorOverlayStyle` both cases so line width + arm size stay
        identical — only the color differs. That keeps the two states visually
        comparable ("same shape, different colour") rather than having the
        active one jump in size.
        """
        builder = getattr(self, "build_measurement_anchor_overlays", None)
        if builder is None or not entry.anchors:
            return
        ctx = self._viewport.context
        for ais in entry.anchor_overlays:
            if ais is None:
                continue
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
        entry.anchor_overlays = []
        entry.anchor_tunes = []

        h: ViewerHighlightConfig = self._highlight
        try:
            from robotics_olp.infrastructure.occ_viewer.viewer_highlight import (
                AnchorOverlayStyle,
            )
            color_rgba = (
                tuple(h.selection_topology_wire) if active
                else tuple(h.measurement_committed_anchor_color)
            )
            style = AnchorOverlayStyle(
                color_rgba=color_rgba,
                arm_px=float(h.measurement_committed_anchor_arm_px),
                line_px=float(h.measurement_committed_anchor_line_px),
            )
            overlays, tunes = builder(entry.anchors, style=style)
            entry.anchor_overlays = overlays
            entry.anchor_tunes = tunes
        except (TypeError, RuntimeError, AttributeError):
            log.debug("anchor overlay rebuild failed", exc_info=True)

    def refresh_measurement_displays_scale(self) -> None:
        """Rebuild arrow / text geometry for the current camera (called on camera change).

        The dim line itself does not resize with the camera (it runs between fixed world
        endpoints), but the **arrow heads** are sized in pixels so they must be rebuilt,
        and the short-segment flip threshold is a screen-space check so the layout flag
        can flip between frames.
        """
        displays = self._ensure_measurement_displays()
        if not displays:
            return
        ctx = self._viewport.context
        h: ViewerHighlightConfig = self._highlight
        line_q = rgba_to_quantity_color(h.measurement_dim_line_color)
        text_q = rgba_to_quantity_color(h.measurement_dim_text_color)
        for entry in displays.values():
            e1, e2 = entry.effective_endpoints()
            dx = float(e2[0]) - float(e1[0])
            dy = float(e2[1]) - float(e1[1])
            dz = float(e2[2]) - float(e1[2])
            if (dx * dx + dy * dy + dz * dz) < 1e-12:
                # Degenerate projection — rebuild the collapsed-dim arrows along the
                # projection axis so they stay tip-to-tip at the midpoint as the camera
                # changes. Line AIS is hidden (zero-length edge); extensions + text
                # still rebuild normally.
                axis_dir = _axis_direction(entry.method)
                pe1 = gp_Pnt(float(e1[0]), float(e1[1]), float(e1[2]))
                pe2 = gp_Pnt(float(e2[0]), float(e2[1]), float(e2[2]))
                if axis_dir is not None and entry.arrow_ais is not None:
                    arrow_shape, _ = self._build_arrow_compound_for(
                        pe1, pe2, direction_override=axis_dir,
                    )
                    try:
                        entry.arrow_ais.SetShape(arrow_shape)
                        entry.arrow_ais.SetColor(line_q)
                        ctx.Redisplay(entry.arrow_ais, False)
                        _push_to_topmost(ctx, entry.arrow_ais)
                    except (TypeError, RuntimeError, AttributeError):
                        log.debug("degenerate arrow refresh failed", exc_info=True)
                    entry.short_on_screen = True
                else:
                    entry.short_on_screen = False
                self._rebuild_extensions(entry)
                self._rebuild_text(entry, text_q)
                continue
            pe1 = gp_Pnt(float(e1[0]), float(e1[1]), float(e1[2]))
            pe2 = gp_Pnt(float(e2[0]), float(e2[1]), float(e2[2]))
            arrow_shape, short = self._build_arrow_compound_for(pe1, pe2)
            try:
                entry.arrow_ais.SetShape(arrow_shape)
                entry.arrow_ais.SetColor(line_q)
                ctx.Redisplay(entry.arrow_ais, False)
                _push_to_topmost(ctx, entry.arrow_ais)
            except (TypeError, RuntimeError, AttributeError):
                log.debug("arrow rebuild failed", exc_info=True)
            entry.short_on_screen = short
            # Extension line gap/overshoot scale with zoom, so rebuild them on every
            # camera change to keep the drawing-style offsets roughly screen-constant.
            self._rebuild_extensions(entry)
            self._rebuild_text(entry, text_q)
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def _rebuild_dimension_geometry(self, entry: _DimensionDisplay) -> None:
        """Rebuild line + arrows + extensions + text for *entry* in place.

        Uses ``entry.effective_endpoints()`` (which respects ``entry.method``) so this
        works for both FREE and projected modes. Called on initial commit and whenever
        the projection method changes.
        """
        ctx = self._viewport.context
        h: ViewerHighlightConfig = self._highlight
        line_q = rgba_to_quantity_color(h.measurement_dim_line_color)
        text_q = rgba_to_quantity_color(h.measurement_dim_text_color)

        e1, e2 = entry.effective_endpoints()
        dx = float(e2[0]) - float(e1[0])
        dy = float(e2[1]) - float(e1[1])
        dz = float(e2[2]) - float(e1[2])
        degenerate = (dx * dx + dy * dy + dz * dz) < 1e-12
        pe1 = gp_Pnt(float(e1[0]), float(e1[1]), float(e1[2]))
        pe2 = gp_Pnt(float(e2[0]), float(e2[1]), float(e2[2]))

        # A projected dimension can legitimately collapse to zero length when the two
        # picks share the projected-axis coordinate (e.g. PROJECTED_X on two points that
        # only differ in Y). BRepBuilderAPI_MakeEdge raises StdFail_NotDone on a
        # zero-length edge, so we hide the dim line — but we **still** render arrows at
        # the shared midpoint along the projection axis (tip-to-tip), mirroring a
        # drawing's "0 mm" dim, and force the short-segment label layout so the value
        # sits beside the arrows instead of sandwiched between them.
        if degenerate:
            if entry.line_ais is not None:
                try:
                    ctx.Erase(entry.line_ais, False)
                except (TypeError, RuntimeError, AttributeError):
                    pass
            axis_dir = _axis_direction(entry.method)
            if axis_dir is not None and entry.arrow_ais is not None:
                arrow_shape, _ = self._build_arrow_compound_for(
                    pe1, pe2, direction_override=axis_dir,
                )
                try:
                    entry.arrow_ais.SetShape(arrow_shape)
                    entry.arrow_ais.SetColor(line_q)
                    try:
                        ctx.Display(entry.arrow_ais, False)
                    except (TypeError, RuntimeError, AttributeError):
                        pass
                    ctx.Redisplay(entry.arrow_ais, False)
                    _push_to_topmost(ctx, entry.arrow_ais)
                except (TypeError, RuntimeError, AttributeError):
                    log.debug("degenerate arrow rebuild failed", exc_info=True)
                # Force the short-segment label layout so the "0 mm" value sits next
                # to the arrows rather than centered where the tips meet.
                entry.short_on_screen = True
            else:
                if entry.arrow_ais is not None:
                    try:
                        ctx.Erase(entry.arrow_ais, False)
                    except (TypeError, RuntimeError, AttributeError):
                        pass
                entry.short_on_screen = False
        else:
            line_shape = _build_line_compound(pe1, pe2)
            try:
                entry.line_ais.SetShape(line_shape)
                entry.line_ais.SetColor(line_q)
                # Display() is a no-op when already shown but re-shows an AIS that was
                # Erased in a previous degenerate-projection pass.
                try:
                    ctx.Display(entry.line_ais, False)
                except (TypeError, RuntimeError, AttributeError):
                    pass
                ctx.Redisplay(entry.line_ais, False)
                _push_to_topmost(ctx, entry.line_ais)
            except (TypeError, RuntimeError, AttributeError):
                log.debug("dim line rebuild failed", exc_info=True)

            arrow_shape, short = self._build_arrow_compound_for(pe1, pe2)
            try:
                entry.arrow_ais.SetShape(arrow_shape)
                entry.arrow_ais.SetColor(line_q)
                try:
                    ctx.Display(entry.arrow_ais, False)
                except (TypeError, RuntimeError, AttributeError):
                    pass
                ctx.Redisplay(entry.arrow_ais, False)
                _push_to_topmost(ctx, entry.arrow_ais)
            except (TypeError, RuntimeError, AttributeError):
                log.debug("arrow rebuild failed", exc_info=True)
            entry.short_on_screen = short

        self._rebuild_extensions(entry)
        self._rebuild_text(entry, text_q)

    def _rebuild_extensions(self, entry: _DimensionDisplay) -> None:
        """Remove any existing extension lines and, for projected modes, draw fresh ones.

        Extension lines connect each original pick to its projected endpoint on the
        axis-aligned dim line, drawn in classic mechanical-drawing style:

        * **solid** thin black (not dotted) so they read as structural annotation,
        * starting a small ``gap`` past the pick cross (the line doesn't touch the
          feature, leaving a visual breather), and
        * **overshooting** the dim line by a small amount so the extension extends
          slightly past the arrow tip.

        ``gap`` and ``overshoot`` are configured in pixels and converted to mm at the
        anchor's depth so they stay roughly screen-constant across zoom levels.
        """
        ctx = self._viewport.context
        for ais in entry.extension_ais:
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
        entry.extension_ais = []

        if entry.method == MeasurementMethod.FREE:
            return

        h: ViewerHighlightConfig = self._highlight
        ext_q = rgba_to_quantity_color(h.measurement_dim_extension_line_color)
        ext_width = float(h.measurement_dim_extension_line_px)
        # Gap is measured from the **edge** of the anchor cross — if we only offset
        # by ``gap_px`` from the anchor's centre the line starts inside the cross and
        # looks like it's touching the feature. Adding the cross arm length gives the
        # configured value its intuitive meaning ("visible space between cross and
        # line start").
        gap_px = float(h.measurement_dim_extension_gap_px) + float(
            h.measurement_committed_anchor_arm_px,
        )
        overshoot_px = float(h.measurement_dim_extension_overshoot_px)

        e1, e2 = entry.effective_endpoints()
        for anchor_w, endpoint_w in ((entry.p1, e1), (entry.p2, e2)):
            dx = float(endpoint_w[0]) - float(anchor_w[0])
            dy = float(endpoint_w[1]) - float(anchor_w[1])
            dz = float(endpoint_w[2]) - float(anchor_w[2])
            seg_len = (dx * dx + dy * dy + dz * dz) ** 0.5
            if seg_len < 1e-9:
                continue  # anchor already lies on the dim line (projection is identity here)

            # Convert screen-space gap / overshoot to world mm at this anchor's depth.
            # The extension runs along the anchor → endpoint direction, and the overshoot
            # continues past the endpoint along that same direction so it sits on the
            # "outside" of the dim line (past the arrow tip).
            pa_world = gp_Pnt(float(anchor_w[0]), float(anchor_w[1]), float(anchor_w[2]))
            mm_per_px = self._world_mm_per_pixel_at(pa_world)
            gap_mm = gap_px * mm_per_px
            overshoot_mm = overshoot_px * mm_per_px
            # Guard: if the feature ↔ dim-line gap is narrower than the drawing gap,
            # skip this extension rather than draw a zero-or-negative-length segment.
            if seg_len <= gap_mm:
                continue

            nx = dx / seg_len
            ny = dy / seg_len
            nz = dz / seg_len
            start = (
                float(anchor_w[0]) + nx * gap_mm,
                float(anchor_w[1]) + ny * gap_mm,
                float(anchor_w[2]) + nz * gap_mm,
            )
            end = (
                float(endpoint_w[0]) + nx * overshoot_mm,
                float(endpoint_w[1]) + ny * overshoot_mm,
                float(endpoint_w[2]) + nz * overshoot_mm,
            )

            pa = gp_Pnt(*start)
            pb = gp_Pnt(*end)
            shape = _build_line_compound(pa, pb)
            ais = _make_wire_ais(shape, ext_q, ext_width)
            try:
                ctx.Display(ais, False)
            except (TypeError, RuntimeError, AttributeError):
                log.debug("extension line display failed", exc_info=True)
                continue
            try:
                ctx.Deactivate(ais)
            except (TypeError, RuntimeError, AttributeError):
                pass
            _push_to_topmost(ctx, ais)
            entry.extension_ais.append(ais)

    def set_measurement_projection(
        self,
        measurement_id: UUID,
        method: MeasurementMethod,
        label_text: str,
    ) -> None:
        """Switch an existing committed dimension to a new projection method.

        The caller is responsible for computing *label_text* from the new projected
        distance (the viewer does not format labels). No-op if *measurement_id* is not
        currently displayed.
        """
        displays = self._ensure_measurement_displays()
        entry = displays.get(measurement_id)
        if entry is None:
            return
        entry.method = method
        entry.text = label_text
        self._rebuild_dimension_geometry(entry)
        try:
            self._viewport.context.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def hit_test_committed_measurement(
        self, px: float, py: float, tol_px: float | None = None,
    ) -> UUID | None:
        """Return the id of the committed measurement under screen point ``(px, py)``.

        Hit region = the dim line segment (between the effective endpoints) **plus** a
        small circle around the text anchor. Uses a point-to-segment distance test in
        2D screen space with an L∞ bounding-box reject first. Returns the *topmost*
        (most recently committed) hit if several overlap.
        """
        displays = self._ensure_measurement_displays()
        if not displays:
            return None
        h: ViewerHighlightConfig = self._highlight
        tol = float(tol_px if tol_px is not None else h.measurement_dim_hit_tolerance_px)

        hit_id: UUID | None = None
        # Dict preserves insertion order; iterate in reverse so the most recent
        # measurement wins on overlap. In practice there's at most one displayed
        # measurement (see one-at-a-time policy), but the loop stays correct either way.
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
        e1, e2 = entry.effective_endpoints()
        s1 = project(e1)
        s2 = project(e2)
        if s1 is None or s2 is None:
            return False
        if _point_segment_distance_px(px, py, s1[0], s1[1], s2[0], s2[1]) <= tol:
            return True
        # Text anchor: use the midpoint of the dim line as a rough proxy — close enough
        # for click dispatch given the tolerance is already a few pixels.
        mx = 0.5 * (float(s1[0]) + float(s2[0]))
        my = 0.5 * (float(s1[1]) + float(s2[1]))
        dxm = float(px) - mx
        dym = float(py) - my
        text_tol = max(tol, 0.5 * float(
            self._highlight.measurement_dim_text_height_px,
        ))
        return (dxm * dxm + dym * dym) ** 0.5 <= text_tol

    def cycle_measurement_projection(self, measurement_id: UUID) -> MeasurementMethod | None:
        """Advance *measurement_id* through FREE → X → Y → Z → FREE and redisplay.

        Returns the **new** method (or ``None`` if the id is unknown) so the caller can
        recompute the label and call :meth:`set_measurement_projection` with the formatted
        text. Kept as a pure state-advance helper — actual geometry update is deferred to
        ``set_measurement_projection`` so label + method stay in sync.
        """
        displays = self._ensure_measurement_displays()
        entry = displays.get(measurement_id)
        if entry is None:
            return None
        cycle = (
            MeasurementMethod.FREE,
            MeasurementMethod.PROJECTED_X,
            MeasurementMethod.PROJECTED_Y,
            MeasurementMethod.PROJECTED_Z,
        )
        try:
            idx = cycle.index(entry.method)
        except ValueError:
            idx = -1
        return cycle[(idx + 1) % len(cycle)]

    def measurement_method(self, measurement_id: UUID) -> MeasurementMethod | None:
        entry = self._ensure_measurement_displays().get(measurement_id)
        return entry.method if entry is not None else None

    def measurement_endpoints(
        self, measurement_id: UUID,
    ) -> tuple[Point3, Point3] | None:
        """Return the **original** picks (``p1``, ``p2``) for *measurement_id*."""
        entry = self._ensure_measurement_displays().get(measurement_id)
        if entry is None:
            return None
        return entry.p1, entry.p2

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
        self,
        p1: gp_Pnt,
        p2: gp_Pnt,
        direction_override: gp_Vec | None = None,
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
        # When the endpoints coincide (``direction_override`` supplies the axis for a
        # collapsed projected dim), never flip: we want the two arrows pointing **at**
        # the shared midpoint tip-to-tip, not fanning outward.
        if direction_override is not None and (
            screen_len is None or screen_len < 1e-6
        ):
            short = False
        comp = _build_arrow_compound(
            p1,
            p2,
            view_dir,
            arrow_len_mm,
            arrow_hw_mm,
            flipped=short,
            direction_override=direction_override,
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

        e1, e2 = entry.effective_endpoints()
        p1 = gp_Pnt(float(e1[0]), float(e1[1]), float(e1[2]))
        p2 = gp_Pnt(float(e2[0]), float(e2[1]), float(e2[2]))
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
            # Zero-length dim — use the projection axis direction (if any) so the label
            # still lands beside the collapsed arrows instead of dead-centre between them.
            axis_dir = _axis_direction(entry.method)
            if axis_dir is None:
                return mid_w, height_px, Graphic3d_HTA_CENTER, Graphic3d_VTA_CENTER
            d = gp_Vec(axis_dir.X(), axis_dir.Y(), axis_dir.Z())
        d.Normalize()
        perp = _screen_perp_world(d, view_dir)

        if entry.short_on_screen:
            along = float(h.measurement_dim_arrow_length_px) * mm_per_px + offset_mm
            anchor = p2.Translated(_scaled(d, along))
            return anchor, height_px, Graphic3d_HTA_LEFT, Graphic3d_VTA_CENTER

        anchor = mid_w.Translated(_scaled(perp, offset_mm))
        return anchor, height_px, Graphic3d_HTA_CENTER, Graphic3d_VTA_BOTTOM
