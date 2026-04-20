"""Vertex / POI markers (view-plane + or axis cross) + topology overlay Z-layer.

Screen-plane crosses are rebuilt in ``OccViewer.refresh_vertex_marker_scale`` when the camera moves.

Topology overlays use a **custom Z-layer** inserted after Topmost when supported, with depth
test/write off and ``SetDepthOffsetNegative`` on the layer. ``SetZLayer`` is invoked with the
**two-argument** form first (many pythonocc builds reject a third ``Standard_Boolean`` argument).
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)

from OCC.Core.AIS import AIS_Shaded, AIS_Shape, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_SOLID
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere
from OCC.Core.Prs3d import Prs3d_LineAspect
from OCC.Core.Quantity import Quantity_Color
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.gce import gce_MakeCirc
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

# Fallback when view/camera is not ready (mm).
_DEFAULT_CROSS_HALF_ARM_MM = 25.0


def _screen_uv_dirs_part_local(view: Any, loc: Any) -> tuple[gp_Dir, gp_Dir]:
    """Unit directions in part-local space spanning the plane perpendicular to the view axis."""
    cam = view.Camera()
    d_w = gp_Vec(cam.Direction())
    up_w = gp_Vec(cam.Up())
    u_w = d_w.Crossed(up_w)
    if u_w.SquareMagnitude() < 1e-24:
        u_w = d_w.Crossed(gp_Vec(1.0, 0.0, 0.0))
    if u_w.SquareMagnitude() < 1e-24:
        u_w = d_w.Crossed(gp_Vec(0.0, 1.0, 0.0))
    u_w.Normalize()
    v_w = d_w.Crossed(u_w)
    v_w.Normalize()
    du = gp_Dir(u_w)
    dv = gp_Dir(v_w)
    trsf_inv = loc.Transformation().Inverted()
    return du.Transformed(trsf_inv), dv.Transformed(trsf_inv)


def _compound_planar_screen_cross_at(
    center: gp_Pnt, u_dir: gp_Dir, v_dir: gp_Dir, half_arm: float,
) -> TopoDS_Compound:
    """Two perpendicular edges in the (u,v) plane — reads as a 2D + facing the viewer."""
    uu = gp_Vec(u_dir).Multiplied(float(half_arm))
    vv = gp_Vec(v_dir).Multiplied(float(half_arm))
    e1 = BRepBuilderAPI_MakeEdge(center.Translated(uu.Reversed()), center.Translated(uu)).Edge()
    e2 = BRepBuilderAPI_MakeEdge(center.Translated(vv.Reversed()), center.Translated(vv)).Edge()
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    builder.Add(comp, e1)
    builder.Add(comp, e2)
    return comp


def _compound_axis_cross_at(center: gp_Pnt, half_arm: float) -> TopoDS_Compound:
    """Three axis-aligned segments through *center* in the shape's local frame."""
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    arms = (
        gp_Vec(half_arm, 0.0, 0.0),
        gp_Vec(0.0, half_arm, 0.0),
        gp_Vec(0.0, 0.0, half_arm),
    )
    for vec in arms:
        neg = gp_Vec(-vec.X(), -vec.Y(), -vec.Z())
        e = BRepBuilderAPI_MakeEdge(
            center.Translated(neg),
            center.Translated(vec),
        ).Edge()
        builder.Add(comp, e)
    return comp


def make_vertex_cross_ais(
    part_local_center: gp_Pnt,
    color: Quantity_Color,
    line_width: float,
    *,
    half_arm_mm: float = _DEFAULT_CROSS_HALF_ARM_MM,
) -> AIS_Shape:
    """Wire ``AIS_Shape`` cross in part-local space; use ``ctx.SetLocation`` with the body AIS."""
    shape = _compound_axis_cross_at(part_local_center, half_arm_mm)
    ais = AIS_Shape(shape)
    try:
        ais.SetDisplayMode(AIS_WireFrame)
    except (TypeError, RuntimeError):
        pass
    try:
        ais.SetWidth(float(line_width))
    except (TypeError, RuntimeError):
        pass
    drawer = ais.Attributes()
    line = Prs3d_LineAspect(color, Aspect_TOL_SOLID, float(line_width))
    drawer.SetWireAspect(line)
    drawer.SetLineAspect(line)
    try:
        drawer.SetWireDraw(True)
    except (TypeError, RuntimeError):
        pass
    try:
        drawer.SetFaceBoundaryDraw(False)
    except (TypeError, RuntimeError):
        pass
    setattr(ais, "_robotics_screen_plane_cross", False)
    return ais


def replace_vertex_cross_shape(ais: AIS_Shape, part_local_center: gp_Pnt, half_arm_mm: float) -> None:
    """Update geometry in-place for camera-driven arm length (same part-local center)."""
    shape = _compound_axis_cross_at(part_local_center, half_arm_mm)
    try:
        ais.SetShape(shape)
    except (TypeError, RuntimeError, AttributeError):
        log.debug("AIS_Shape.SetShape unavailable; vertex cross scale not updated")


def make_vertex_screen_plane_cross_ais(
    part_local_center: gp_Pnt,
    color: Quantity_Color,
    line_width: float,
    loc: Any,
    view: Any,
    *,
    half_arm_mm: float = _DEFAULT_CROSS_HALF_ARM_MM,
) -> AIS_Shape:
    """Wire cross in the plane facing the camera (part-local center + instance ``loc``)."""
    u, v = _screen_uv_dirs_part_local(view, loc)
    shape = _compound_planar_screen_cross_at(part_local_center, u, v, half_arm_mm)
    ais = AIS_Shape(shape)
    try:
        ais.SetDisplayMode(AIS_WireFrame)
    except (TypeError, RuntimeError):
        pass
    try:
        ais.SetWidth(float(line_width))
    except (TypeError, RuntimeError):
        pass
    drawer = ais.Attributes()
    line = Prs3d_LineAspect(color, Aspect_TOL_SOLID, float(line_width))
    drawer.SetWireAspect(line)
    drawer.SetLineAspect(line)
    try:
        drawer.SetWireDraw(True)
    except (TypeError, RuntimeError):
        pass
    try:
        drawer.SetFaceBoundaryDraw(False)
    except (TypeError, RuntimeError):
        pass
    setattr(ais, "_robotics_screen_plane_cross", True)
    return ais


def replace_vertex_screen_plane_cross_shape(
    ais: AIS_Shape, part_local_center: gp_Pnt, half_arm_mm: float, loc: Any, view: Any,
) -> None:
    """Update view-aligned cross geometry in-place (camera orbit / zoom)."""
    u, v = _screen_uv_dirs_part_local(view, loc)
    shape = _compound_planar_screen_cross_at(part_local_center, u, v, half_arm_mm)
    try:
        ais.SetShape(shape)
    except (TypeError, RuntimeError, AttributeError):
        log.debug("AIS_Shape.SetShape unavailable; screen-plane cross not updated")


def make_vertex_sphere_marker_ais(
    part_local_center: gp_Pnt,
    color: Quantity_Color,
    *,
    radius_mm: float,
) -> AIS_Shape:
    """Small shaded sphere in part-local space (vertex / POI hover dot)."""
    shape = BRepPrimAPI_MakeSphere(part_local_center, float(radius_mm)).Shape()
    ais = AIS_Shape(shape)
    ais.SetColor(color)
    try:
        ais.SetDisplayMode(AIS_Shaded)
    except (TypeError, RuntimeError):
        pass
    return ais


def replace_vertex_sphere_marker_shape(ais: AIS_Shape, part_local_center: gp_Pnt, radius_mm: float) -> None:
    """Update sphere radius in-place for camera-driven screen size."""
    shape = BRepPrimAPI_MakeSphere(part_local_center, float(radius_mm)).Shape()
    try:
        ais.SetShape(shape)
    except (TypeError, RuntimeError, AttributeError):
        log.debug("AIS_Shape.SetShape unavailable; sphere marker scale not updated")


def make_vertex_ring_wire_ais(
    part_local_center: gp_Pnt,
    color: Quantity_Color,
    line_width: float,
    *,
    radius_mm: float,
    normal: gp_Dir | None = None,
) -> AIS_Shape:
    """Horizontal circle in part-local space (selection ring around vertex dot)."""
    n = normal if normal is not None else gp_Dir(0.0, 0.0, 1.0)
    ax = gp_Ax2(part_local_center, n)
    circ = gce_MakeCirc(ax, float(radius_mm)).Value()
    edge = BRepBuilderAPI_MakeEdge(circ).Edge()
    ais = AIS_Shape(edge)
    try:
        ais.SetDisplayMode(AIS_WireFrame)
    except (TypeError, RuntimeError):
        pass
    try:
        ais.SetWidth(float(line_width))
    except (TypeError, RuntimeError):
        pass
    drawer = ais.Attributes()
    line = Prs3d_LineAspect(color, Aspect_TOL_SOLID, float(line_width))
    drawer.SetWireAspect(line)
    drawer.SetLineAspect(line)
    try:
        drawer.SetWireDraw(True)
    except (TypeError, RuntimeError):
        pass
    return ais


def replace_vertex_ring_wire_shape(
    ais: AIS_Shape,
    part_local_center: gp_Pnt,
    radius_mm: float,
    *,
    normal: gp_Dir | None = None,
) -> None:
    n = normal if normal is not None else gp_Dir(0.0, 0.0, 1.0)
    ax = gp_Ax2(part_local_center, n)
    circ = gce_MakeCirc(ax, float(radius_mm)).Value()
    edge = BRepBuilderAPI_MakeEdge(circ).Edge()
    try:
        ais.SetShape(edge)
    except (TypeError, RuntimeError, AttributeError):
        log.debug("AIS_Shape.SetShape unavailable; ring marker scale not updated")


def _mutate_overlay_zlayer_settings(zs: Any) -> None:
    zs.SetEnableDepthTest(False)
    zs.SetEnableDepthWrite(False)
    try:
        zs.SetRenderInDepthPrepass(False)
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        zs.SetClearDepth(True)
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        zs.SetImmediate(True)
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        zs.SetDepthOffsetNegative()
    except (TypeError, RuntimeError, AttributeError):
        pass


def _new_overlay_zlayer_settings() -> Any:
    from OCC.Core.Graphic3d import Graphic3d_ZLayerSettings

    zs = Graphic3d_ZLayerSettings()
    _mutate_overlay_zlayer_settings(zs)
    return zs


def topology_overlay_zlayer_id(ctx: Any) -> Any | None:
    """Return a custom Z-layer id after Topmost, or ``None`` (use built-in Topmost only).

    Cached on ``ctx`` as ``_robotics_olp_topology_overlay_zlid`` (id or ``\"unavailable\"``).
    """
    cached = getattr(ctx, "_robotics_olp_topology_overlay_zlid", None)
    if cached == "unavailable":
        return None
    if cached is not None:
        return cached
    viewer = ctx.CurrentViewer()
    insert = getattr(viewer, "InsertLayerAfter", None)
    if not callable(insert):
        setattr(ctx, "_robotics_olp_topology_overlay_zlid", "unavailable")
        return None
    try:
        from OCC.Core.Graphic3d import Graphic3d_ZLayerId, Graphic3d_ZLayerId_Topmost

        new_id = Graphic3d_ZLayerId()
        zs = _new_overlay_zlayer_settings()
        try:
            res = insert(new_id, zs, Graphic3d_ZLayerId_Topmost)
            if isinstance(res, tuple) and len(res) >= 1:
                ok = bool(res[0])
                if len(res) >= 2:
                    new_id = res[1]
            else:
                ok = res if isinstance(res, bool) else bool(res)
        except TypeError:
            try:
                res = insert(Graphic3d_ZLayerId_Topmost, new_id, zs)
                if isinstance(res, tuple) and len(res) >= 1:
                    ok = bool(res[0])
                    if len(res) >= 2:
                        new_id = res[1]
                else:
                    ok = res if isinstance(res, bool) else bool(res)
            except TypeError as exc:
                log.debug("InsertLayerAfter topology overlay: no matching overload", exc_info=exc)
                setattr(ctx, "_robotics_olp_topology_overlay_zlid", "unavailable")
                return None
        except (RuntimeError, AttributeError) as exc:
            log.debug("InsertLayerAfter topology overlay failed", exc_info=exc)
            setattr(ctx, "_robotics_olp_topology_overlay_zlid", "unavailable")
            return None
        if not ok:
            setattr(ctx, "_robotics_olp_topology_overlay_zlid", "unavailable")
            return None
        setattr(ctx, "_robotics_olp_topology_overlay_zlid", new_id)
        return new_id
    except (ImportError, TypeError, RuntimeError, AttributeError, ValueError):
        log.debug("topology custom Z-layer creation failed", exc_info=True)
        setattr(ctx, "_robotics_olp_topology_overlay_zlid", "unavailable")
        return None


def sync_topology_overlay_zlayer_depth(ctx: Any) -> None:
    """Re-apply depth-off settings on the custom overlay layer, or Topmost if no custom layer."""
    try:
        viewer = ctx.CurrentViewer()
        if not (hasattr(viewer, "ZLayerSettings") and hasattr(viewer, "SetZLayerSettings")):
            return
        lid_custom = topology_overlay_zlayer_id(ctx)
        if lid_custom is not None:
            zs = viewer.ZLayerSettings(lid_custom)
            _mutate_overlay_zlayer_settings(zs)
            viewer.SetZLayerSettings(lid_custom, zs)
            return
        from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Topmost

        lid = Graphic3d_ZLayerId_Topmost
        zs = viewer.ZLayerSettings(lid)
        _mutate_overlay_zlayer_settings(zs)
        viewer.SetZLayerSettings(lid, zs)
    except (ImportError, TypeError, RuntimeError, AttributeError, ValueError):
        log.debug("topology overlay Z-layer depth sync skipped", exc_info=True)


def _zlayer_set_candidates(zid: Any) -> list[Any]:
    """``SetZLayer`` may need ``int`` (layer index) on some pythonocc builds."""
    if zid is None:
        return []
    out: list[Any] = [zid]
    try:
        iv = int(zid)
    except (TypeError, ValueError):
        return out
    if iv != zid:
        out.append(iv)
    return out


def _set_zlayer_topology_overlay(ctx: Any, ais: AIS_Shape) -> None:
    """Assign *ais* to the overlay stack (custom above Topmost, else Topmost / Top)."""
    from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Top, Graphic3d_ZLayerId_Topmost

    to_try: list[Any] = []
    custom = topology_overlay_zlayer_id(ctx)
    if custom is not None:
        to_try.extend(_zlayer_set_candidates(custom))
    to_try.extend([Graphic3d_ZLayerId_Topmost, Graphic3d_ZLayerId_Top])
    for lid in to_try:
        try:
            ctx.SetZLayer(ais, lid)
            return
        except TypeError:
            for force in (True, False):
                try:
                    ctx.SetZLayer(ais, lid, force)
                    return
                except TypeError:
                    break
                except (RuntimeError, AttributeError):
                    continue
        except (RuntimeError, AttributeError):
            continue
    log.debug("topology overlay SetZLayer failed for all candidate layer ids")


def apply_point_marker_presentation(ctx: Any, ais: AIS_Shape) -> None:
    """Shaded point marker (sphere dot): overlay Z-layer without forcing wireframe."""
    sync_topology_overlay_zlayer_depth(ctx)
    try:
        ais.SetTransformPersistence(None)
    except (TypeError, RuntimeError):
        pass
    try:
        ctx.SetDisplayMode(ais, AIS_Shaded, False)
    except (TypeError, RuntimeError, AttributeError):
        try:
            ais.SetDisplayMode(AIS_Shaded)
        except (TypeError, RuntimeError):
            pass
    _set_zlayer_topology_overlay(ctx, ais)
    try:
        if hasattr(ctx, "SetTransparency"):
            ctx.SetTransparency(ais, 0.06, False)
        else:
            ais.SetTransparency(0.06)
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        ctx.SetDisplayPriority(ais, 108, False)
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        ctx.Redisplay(ais, False)
    except (TypeError, RuntimeError):
        pass


def apply_marker_presentation(ctx: Any, ais: AIS_Shape) -> None:
    """Wireframe topology overlays: overlay Z-layer, own line aspects, slight transparency."""
    sync_topology_overlay_zlayer_depth(ctx)
    try:
        ais.SetTransformPersistence(None)
    except (TypeError, RuntimeError):
        pass
    drawer = ais.Attributes()
    for setup in ("SetupOwnWireAspect", "SetupOwnLineAspect"):
        fn = getattr(drawer, setup, None)
        if callable(fn):
            try:
                fn()
            except (TypeError, RuntimeError, AttributeError):
                pass
    try:
        ctx.SetDisplayMode(ais, AIS_WireFrame, False)
    except (TypeError, RuntimeError, AttributeError):
        try:
            ais.SetDisplayMode(AIS_WireFrame)
        except (TypeError, RuntimeError):
            pass
    _set_zlayer_topology_overlay(ctx, ais)
    try:
        if hasattr(ctx, "SetTransparency"):
            ctx.SetTransparency(ais, 0.1, False)
        else:
            ais.SetTransparency(0.1)
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        la = drawer.LineAspect()
        asp = getattr(la, "Aspect", None)
        if callable(asp):
            a = asp()
            if a is not None:
                try:
                    from OCC.Core.Graphic3d import Graphic3d_AlphaMode_BlendUnordered

                    a.SetAlphaMode(Graphic3d_AlphaMode_BlendUnordered, 0.0)
                except (ImportError, TypeError, RuntimeError, AttributeError):
                    pass
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        ctx.SetDisplayPriority(ais, 110, False)
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        ctx.Redisplay(ais, False)
    except (TypeError, RuntimeError):
        pass


def apply_shaded_topology_overlay_presentation(ctx: Any, ais: AIS_Shape) -> None:
    """Shaded selection-face fill: overlay Z-layer, flat PBR tint, unlit + unordered alpha."""
    sync_topology_overlay_zlayer_depth(ctx)
    try:
        ais.SetTransformPersistence(None)
    except (TypeError, RuntimeError):
        pass
    try:
        from robotics_olp.infrastructure.occ_viewer.shape_display import OVERLAY_FLAT_PBR_MATERIAL

        if hasattr(ctx, "SetMaterial"):
            ctx.SetMaterial(ais, OVERLAY_FLAT_PBR_MATERIAL, False)
        else:
            ais.SetMaterial(OVERLAY_FLAT_PBR_MATERIAL)
    except (ImportError, TypeError, RuntimeError, AttributeError):
        pass
    drawer = ais.Attributes()
    for setup in ("SetupOwnShadingAspect", "SetupOwnFaceShadingAspect"):
        fn = getattr(drawer, setup, None)
        if callable(fn):
            try:
                fn()
            except (TypeError, RuntimeError, AttributeError):
                pass
    try:
        ctx.SetDisplayMode(ais, AIS_Shaded, False)
    except (TypeError, RuntimeError, AttributeError):
        try:
            ais.SetDisplayMode(AIS_Shaded)
        except (TypeError, RuntimeError, AttributeError):
            pass
    _set_zlayer_topology_overlay(ctx, ais)
    try:
        sa = drawer.ShadingAspect()
        get_asp = getattr(sa, "Aspect", None)
        if callable(get_asp):
            asp = get_asp()
            if asp is not None:
                try:
                    from OCC.Core.Graphic3d import Graphic3d_AlphaMode_BlendUnordered

                    asp.SetAlphaMode(Graphic3d_AlphaMode_BlendUnordered, 0.0)
                except (ImportError, TypeError, RuntimeError, AttributeError):
                    pass
                try:
                    from OCC.Core.Graphic3d import Graphic3d_TOSM_UNLIT

                    asp.SetShadingModel(Graphic3d_TOSM_UNLIT)
                except (ImportError, TypeError, RuntimeError, AttributeError):
                    try:
                        from OCC.Core.Graphic3d import Graphic3d_TypeOfShadingModel as SM

                        ul = getattr(SM, "Graphic3d_TOSM_UNLIT", None) or getattr(SM, "TOSM_UNLIT", None)
                        if ul is not None:
                            asp.SetShadingModel(ul)
                    except (ImportError, TypeError, RuntimeError, AttributeError):
                        pass
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        ctx.SetDisplayPriority(ais, 105, False)
    except (TypeError, RuntimeError, AttributeError):
        pass
    try:
        ctx.Redisplay(ais, False)
    except (TypeError, RuntimeError):
        pass
