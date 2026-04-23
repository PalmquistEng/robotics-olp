"""Shared types + pure helpers for the measurement display mixin family.

Holds:

* :class:`_DimensionDisplay` — per-measurement AIS + anchor bundle that the
  controller-side mixins (distance / radial / angle) read + mutate in place.
* Small pure-Python / OCC helpers for vector math, arrow / line compound
  assembly, and ``Graphic3d_Structure`` text display. They're module-level
  so any of the sibling mixins can import them without a circular trip
  through :mod:`viewer_measurement_display`.

Everything intentionally lives in one file so the helpers ship as a
self-contained layer below the mixin split; :mod:`viewer_measurement_display`
keeps the public facade, and the concern-mixins import from here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from OCC.Core.Addons import Font_FontAspect_Bold
from OCC.Core.AIS import AIS_Shaded, AIS_Shape, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_DOTDASH, Aspect_TOL_SOLID
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
)
from OCC.Core.Graphic3d import (
    Graphic3d_Structure,
    Graphic3d_ZLayerId_Topmost,
)
from OCC.Core.Prs3d import Prs3d_LineAspect, Prs3d_Text, Prs3d_TextAspect
from OCC.Core.Quantity import Quantity_Color
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.gp import gp_Pnt, gp_Vec

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.measurement import MeasurementMethod, MeasurementType
from robotics_olp.domain.model.selection import PickResult

log = logging.getLogger(__name__)


@dataclass
class _DimensionDisplay:
    """Per-measurement AIS bundle + anchors for camera-aware rebuilds.

    ``p1`` / ``p2`` are the **original** world anchors (the user picks).
    For projected methods (``PROJECTED_X/Y/Z``) the dim line / arrows /
    text render between the *projected* endpoints ``e1`` / ``e2``;
    ``extension_ais`` then contains dotted connectors from each original
    anchor to its projected endpoint. For ``FREE`` the line renders
    directly between ``p1`` and ``p2`` and ``extension_ais`` stays empty.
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
    anchor_overlays: list[Any] = field(default_factory=list)
    anchor_tunes: list[tuple[Any, gp_Pnt, TopLoc_Location, float]] = field(
        default_factory=list,
    )
    anchors: list[tuple[PickResult, Point3 | None]] = field(default_factory=list)
    # DISTANCE / LENGTH render the linear arrow-line-label; RADIUS /
    # DIAMETER render the radial "arrow pointing in at the curve"; ANGLE
    # renders an arc + tangent arrows. LENGTH is visually identical to
    # DISTANCE — the tag is purely so controllers can distinguish "edge
    # length" from "two-anchor distance".
    kind: MeasurementType = MeasurementType.DISTANCE
    # Radial-only (RADIUS / DIAMETER).
    radial_center: Point3 | None = None
    radial_mid: Point3 | None = None
    radial_normal: Point3 | None = None
    radial_radius_mm: float | None = None
    # Angle-only (ANGLE).
    angle_apex: Point3 | None = None
    angle_dir1: Point3 | None = None
    angle_dir2: Point3 | None = None
    angle_normal: Point3 | None = None
    angle_hint1: Point3 | None = None
    angle_hint2: Point3 | None = None
    angle_min_rad: float | None = None
    angle_max_rad: float | None = None
    angle_foot1: Point3 | None = None
    angle_foot2: Point3 | None = None
    # 3-point angle marker: draw full support legs from each outer
    # vertex to the apex, rather than stopping at the arc endpoint.
    angle_is_three_point: bool = False
    # Distance-only MIN / MAX extent selector. Affects which pair of
    # anchors the controller passes into ``set_measurement_projection``;
    # from the viewer's perspective we just persist the choice so the
    # panel can read it back on the next state rebuild.
    distance_extreme: MeasurementMethod = MeasurementMethod.MIN
    # Optional explicit world-space direction for the projection axis.
    # When set (e.g. a local coordinate system's X in world coords) the
    # dim line / arrows / arrow direction use this vector directly and
    # ignore the world-axis fallback derived from ``method``. ``None``
    # preserves the legacy world-axis behaviour for PROJECTED_X/Y/Z.
    axis_world_dir: Point3 | None = None

    def effective_endpoints(self) -> tuple[Point3, Point3]:
        """Return the two world points the dim line / arrows render between."""
        return _dim_endpoints(self.p1, self.p2, self.method, self.axis_world_dir)


_AXIS_BY_METHOD: dict[MeasurementMethod, int] = {
    MeasurementMethod.PROJECTED_X: 0,
    MeasurementMethod.PROJECTED_Y: 1,
    MeasurementMethod.PROJECTED_Z: 2,
}


def _vec_len(v: gp_Vec) -> float:
    return float(v.Magnitude())


def _unit_vec3(p: Point3 | None) -> tuple[float, float, float] | None:
    """Unit-length tuple from *p*, or ``None`` if (near-)zero.

    Used by the angle dim rebuild to defensively re-normalise direction
    / normal vectors that have drifted across domain → viewer calls.
    """
    if p is None:
        return None
    x = float(p[0])
    y = float(p[1])
    z = float(p[2])
    length = (x * x + y * y + z * z) ** 0.5
    if length < 1e-12:
        return None
    return (x / length, y / length, z / length)


def _point_segment_distance_px(
    px: float, py: float, ax: float, ay: float, bx: float, by: float,
) -> float:
    """Euclidean distance from ``(px,py)`` to segment AB in screen px."""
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
    """Return ``v * factor`` (``gp_Vec`` has no copy-ctor overload)."""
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


def _dim_endpoints(
    p1: Point3,
    p2: Point3,
    method: MeasurementMethod,
    axis_world_dir: Point3 | None = None,
) -> tuple[Point3, Point3]:
    """Two world points the dimension line renders between.

    * ``FREE`` → the original picks (``p1``, ``p2``).
    * ``PROJECTED_X/Y/Z`` with no *axis_world_dir* → axis-aligned segment
      through the midpoint on the two *other* world coords.
    * *axis_world_dir* provided → segment along that direction through
      the midpoint (used for non-world CS axes like a part's local X).
    """
    if axis_world_dir is not None:
        nx = float(axis_world_dir[0])
        ny = float(axis_world_dir[1])
        nz = float(axis_world_dir[2])
        length = (nx * nx + ny * ny + nz * nz) ** 0.5
        if length > 1e-12:
            nx, ny, nz = nx / length, ny / length, nz / length
            mx = 0.5 * (float(p1[0]) + float(p2[0]))
            my = 0.5 * (float(p1[1]) + float(p2[1]))
            mz = 0.5 * (float(p1[2]) + float(p2[2]))
            d1 = (float(p1[0]) - mx) * nx + (float(p1[1]) - my) * ny \
                + (float(p1[2]) - mz) * nz
            d2 = (float(p2[0]) - mx) * nx + (float(p2[1]) - my) * ny \
                + (float(p2[2]) - mz) * nz
            return (
                (mx + d1 * nx, my + d1 * ny, mz + d1 * nz),
                (mx + d2 * nx, my + d2 * ny, mz + d2 * nz),
            )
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


def _axis_direction(
    method: MeasurementMethod,
    axis_world_dir: Point3 | None = None,
) -> gp_Vec | None:
    """Unit world-space direction for the projection axis (``None`` for FREE).

    Used to orient arrows + label when a projected dimension collapses
    to zero length. When *axis_world_dir* is provided it overrides the
    method-derived world axis (for non-world CS like a part's local X).
    """
    if axis_world_dir is not None:
        vx = float(axis_world_dir[0])
        vy = float(axis_world_dir[1])
        vz = float(axis_world_dir[2])
        length = (vx * vx + vy * vy + vz * vz) ** 0.5
        if length > 1e-12:
            return gp_Vec(vx / length, vy / length, vz / length)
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
    """Solid filled triangle arrow heads at each endpoint; width axis in screen plane.

    *flipped* is ``True`` for short-segment mode where arrows point
    outward. *direction_override* lets a zero-length segment (collapsed
    projected dim) still render a tip-to-tip "0 mm" arrow pair.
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

    def _triangle_face(
        tip: gp_Pnt, base_center: gp_Pnt, half_perp: gp_Vec,
    ) -> object | None:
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


def _build_single_arrow_compound(
    tip: gp_Pnt,
    tail_dir: gp_Vec,
    view_dir: gp_Vec,
    arrow_length_mm: float,
    arrow_half_width_mm: float,
) -> TopoDS_Compound:
    """One solid triangular arrow, tip at *tip*, body along ``-tail_dir``.

    *tail_dir* points from *tip* toward the arrow's tail (i.e. the
    direction the arrow "came from"). Used by the radial + angle dim
    visuals for single inward-pointing arrows.
    """
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    if _vec_len(tail_dir) < 1e-9:
        return comp
    d = gp_Vec(tail_dir.X(), tail_dir.Y(), tail_dir.Z())
    d.Normalize()
    perp = _screen_perp_world(d, view_dir)
    half_perp = _scaled(perp, arrow_half_width_mm)
    base_center = tip.Translated(_scaled(d, arrow_length_mm))
    base_l = base_center.Translated(_scaled(half_perp, -1.0))
    base_r = base_center.Translated(half_perp)
    try:
        poly = BRepBuilderAPI_MakePolygon(tip, base_l, base_r, True)
        wire = poly.Wire()
        face_mk = BRepBuilderAPI_MakeFace(wire, True)
        if face_mk.IsDone():
            builder.Add(comp, face_mk.Face())
    except (TypeError, RuntimeError, AttributeError):
        log.debug("single-arrow face build failed", exc_info=True)
    return comp


def _styled_wire_ais(
    shape: TopoDS_Compound,
    color: Quantity_Color,
    width_px: float,
    line_type: int,
) -> AIS_Shape:
    """Wire-mode AIS with a specific ``Aspect_TOL_*`` line pattern."""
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
    la = Prs3d_LineAspect(color, line_type, float(width_px))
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


def _make_wire_ais(
    shape: TopoDS_Compound, color: Quantity_Color, width_px: float,
) -> AIS_Shape:
    return _styled_wire_ais(shape, color, width_px, Aspect_TOL_SOLID)


def _make_dotdash_wire_ais(
    shape: TopoDS_Compound, color: Quantity_Color, width_px: float,
) -> AIS_Shape:
    """Dot-dash wire AIS (drafting-style center lines for axis-to-axis dims)."""
    return _styled_wire_ais(shape, color, width_px, Aspect_TOL_DOTDASH)


def _make_shaded_ais(shape: TopoDS_Compound, color: Quantity_Color) -> AIS_Shape:
    """AIS shape rendered as flat-shaded solid (for filled arrow triangles)."""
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
    """Move *ais* to ``Graphic3d_ZLayerId_Topmost`` so it draws on top."""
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

    Mirrors ``Viewer3d.DisplayMessage``'s pattern. ``SetHeight`` on this
    pipeline uses pixels; returning the aspect handle lets the caller
    pin it to avoid SWIG garbage-collecting a live C++ reference.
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


def _replace_ais_passive(ctx: Any, old_ais: Any | None, new_ais: Any) -> Any:
    """Remove *old_ais* and display *new_ais* as a passive topmost object.

    Angle rebuilds use this over ``SetShape + Redisplay`` so the
    presentation always recomputes from the fresh geometry — SetShape
    alone can leave a stale render when the world size changes on zoom.
    """
    if old_ais is not None:
        try:
            ctx.Remove(old_ais, False)
        except (TypeError, RuntimeError, AttributeError):
            pass
    try:
        ctx.Display(new_ais, False)
    except (TypeError, RuntimeError, AttributeError):
        log.debug("passive AIS Display failed", exc_info=True)
    try:
        ctx.Deactivate(new_ais)
    except (TypeError, RuntimeError, AttributeError):
        pass
    _push_to_topmost(ctx, new_ais)
    return new_ais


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
