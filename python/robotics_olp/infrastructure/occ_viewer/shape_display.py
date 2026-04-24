"""BRep / AIS display helpers: materials, per-face setup, seam-filtered wireframe compounds."""

from __future__ import annotations

import colorsys
import math
from typing import Any

import numpy as np
from OCC.Core.AIS import AIS_ColoredShape, AIS_Shape
from OCC.Core.Aspect import Aspect_TOL_SOLID
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepTools import breptools
from OCC.Core.GeomAbs import GeomAbs_Shape
from OCC.Core.Graphic3d import Graphic3d_MaterialAspect, Graphic3d_PBRMaterial
from OCC.Core.Prs3d import Prs3d_IsoAspect, Prs3d_LineAspect
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_sRGB
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX, TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopTools import (
    TopTools_IndexedDataMapOfShapeListOfShape,
    TopTools_IndexedMapOfShape,
    TopTools_ListIteratorOfListOfShape,
)
from OCC.Core.TopoDS import TopoDS_Compound, topods
from OCC.Core.gp import gp_Pnt, gp_Trsf, gp_Vec

from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.infrastructure.occ_viewer.viewer_constants import BLACK


def rgba_to_quantity_color(rgba: tuple[float, ...]) -> Quantity_Color:
    """Convert an sRGB RGBA tuple (0-1) to OCC Quantity_Color (sRGB)."""
    return Quantity_Color(rgba[0], rgba[1], rgba[2], Quantity_TOC_sRGB)


def rgba_almost_equal(a: tuple[float, ...], b: tuple[float, ...], *, eps: float = 1e-5) -> bool:
    """Float-safe RGBA equality (STEP / OCC may differ in the last bits)."""
    if len(a) < 4 or len(b) < 4:
        return False
    return all(abs(float(a[i]) - float(b[i])) <= eps for i in range(4))


def rgba_lift_value_soft_desaturate(
    rgba: tuple[float, ...],
    *,
    value_lift: float,
    saturation_scale: float,
) -> tuple[float, float, float, float]:
    """Brighten face tint for hover: raise HSV value, scale saturation down (not uniform RGB scale)."""
    r = max(0.0, min(1.0, float(rgba[0])))
    g = max(0.0, min(1.0, float(rgba[1])))
    b = max(0.0, min(1.0, float(rgba[2])))
    a = max(0.0, min(1.0, float(rgba[3]) if len(rgba) > 3 else 1.0))
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    v = max(0.0, min(1.0, v + float(value_lift)))
    s = max(0.0, min(1.0, s * float(saturation_scale)))
    r2, g2, b2 = colorsys.hsv_to_rgb(h, s, v)
    return (r2, g2, b2, a)


def face_index_on_shape(root_shape: Any, target_face: Any) -> int | None:
    """0-based index of ``target_face`` in ``TopExp_Explorer(root, TopAbs_FACE)`` order."""
    t = topods.Face(target_face)
    idx = 0
    exp = TopExp_Explorer(root_shape, TopAbs_FACE)
    while exp.More():
        f = topods.Face(exp.Current())
        if f.IsSame(t) or f.IsEqual(t):
            return idx
        idx += 1
        exp.Next()
    return None


def resolve_instance_face_display_rgba(
    instance: ComponentInstance,
    face_shape: Any,
) -> tuple[float, float, float, float]:
    """RGBA used on-screen for *face_shape* (matches ``viewer_load`` / ``configure_colored_shape_faces`` indexing)."""
    vis = instance.effective_visual()
    vc = vis.color
    default = (
        float(vc[0]),
        float(vc[1]),
        float(vc[2]),
        float(vc[3]) if len(vc) > 3 else 1.0,
    )

    uniform = face_color_palette_degenerate(instance)
    if uniform is not None:
        return (
            float(uniform[0]),
            float(uniform[1]),
            float(uniform[2]),
            float(uniform[3]) if len(uniform) > 3 else 1.0,
        )

    fc_list = instance.part.face_colors
    root = instance.part.occ_shape
    if fc_list and instance.color_override is None and root is not None:
        fi = face_index_on_shape(root, face_shape)
        if fi is not None and fi < len(fc_list):
            fc = fc_list[fi]
            if fc is not None:
                return (
                    float(fc[0]),
                    float(fc[1]),
                    float(fc[2]),
                    float(fc[3]) if len(fc) > 3 else 1.0,
                )
    return default


def face_color_palette_degenerate(
    node: ComponentInstance,
) -> tuple[float, float, float, float] | None:
    """If ``face_colors`` exists and every face resolves to one RGBA, return it; else ``None``."""
    fc_list = node.part.face_colors
    if fc_list is None or len(fc_list) == 0:
        return None
    base = node.effective_visual().color
    ref: tuple[float, ...] | None = None
    for fc in fc_list:
        resolved: tuple[float, ...] = fc if fc is not None else base
        if ref is None:
            ref = resolved
        elif not rgba_almost_equal(resolved, ref):
            return None
    return ref


def np_4x4_to_gp_trsf(mat: np.ndarray) -> gp_Trsf:
    """Convert a column-vector 4x4 numpy matrix to gp_Trsf."""
    trsf = gp_Trsf()
    trsf.SetValues(
        mat[0, 0], mat[0, 1], mat[0, 2], mat[0, 3],
        mat[1, 0], mat[1, 1], mat[1, 2], mat[1, 3],
        mat[2, 0], mat[2, 1], mat[2, 2], mat[2, 3],
    )
    return trsf


def edge_geometry_for_pick(part: Any, edge_index: int) -> tuple[str | None, float | None]:
    """Curve type label and length (mm) from part B-Rep for an edge index (MapShapes order)."""
    brep = getattr(part, "brep", None)
    if brep is None:
        return None, None
    edges = getattr(brep, "edges", None) or []
    if edge_index < 0 or edge_index >= len(edges):
        return None, None
    e = edges[edge_index]
    if getattr(e, "occ_index", edge_index) != edge_index:
        for ed in edges:
            if getattr(ed, "occ_index", -1) == edge_index:
                ct = getattr(ed.curve_type, "value", str(ed.curve_type))
                return (str(ct), ed.length)
        return None, None
    ct = getattr(e.curve_type, "value", str(e.curve_type))
    return (str(ct), e.length)


def build_shape_index_map(shape: Any, shape_type: int) -> TopTools_IndexedMapOfShape:
    """Build a 1-based indexed map of sub-shapes for face/edge/vertex index lookup."""
    map_ = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, shape_type, map_)
    return map_


def build_face_boundary_wires_compound(face_shape: Any) -> Any | None:
    """Compound of the face's wires (outer + holes). Better WF presentation than a bag of edges."""
    fk = topods.Face(face_shape)
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    n = 0
    exp = TopExp_Explorer(fk, TopAbs_WIRE)
    while exp.More():
        builder.Add(compound, topods.Wire(exp.Current()))
        n += 1
        exp.Next()
    if n == 0:
        return None
    return compound


def _edge_face_ancestor_map(shape: Any) -> TopTools_IndexedDataMapOfShapeListOfShape:
    """Map each ``TopoDS_Edge`` in *shape* to incident ``TopoDS_Face`` shapes."""
    dm = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, dm)
    return dm


def _edge_is_periodic_seam_on_face(edge: Any, face: Any) -> bool:
    """True if *edge* is a closing seam on the periodic UV space of *face*."""
    try:
        return bool(BRep_Tool.IsClosed(edge, face))
    except (TypeError, RuntimeError):
        return False


def _edge_is_topo_seam(dm: TopTools_IndexedDataMapOfShapeListOfShape, edge: Any) -> bool:
    """True if the edge is a periodic-surface seam for at least one incident face."""
    idx = dm.FindIndex(edge)
    if idx < 1:
        return False
    lst = dm.FindFromIndex(idx)
    it = TopTools_ListIteratorOfListOfShape(lst)
    while it.More():
        face = topods.Face(it.Value())
        if _edge_is_periodic_seam_on_face(edge, face):
            return True
        it.Next()
    return False


_WIREFRAME_SMOOTH_EDGE_MAX_ANGLE_RAD = math.radians(28.0)


def _unique_incident_faces(dm: TopTools_IndexedDataMapOfShapeListOfShape, edge: Any) -> list[Any]:
    """Deduped incident faces for *edge* from ``MapShapesAndAncestors`` (order undefined)."""
    idx = dm.FindIndex(edge)
    if idx < 1:
        return []
    lst = dm.FindFromIndex(idx)
    faces: list[Any] = []
    it = TopTools_ListIteratorOfListOfShape(lst)
    while it.More():
        f = topods.Face(it.Value())
        if not any(f.IsSame(g) for g in faces):
            faces.append(f)
        it.Next()
    return faces


def _face_outward_normal_at_mid_uv(face: Any) -> tuple[float, float, float]:
    """Unit outward normal at face UV midpoint (same idea as AAG face normals)."""
    try:
        f = topods.Face(face)
        umin, umax, vmin, vmax = breptools.UVBounds(f)
        u = (umin + umax) / 2
        v = (vmin + vmax) / 2
        surf = BRepAdaptor_Surface(f)
        p = gp_Pnt()
        du = gp_Vec()
        dv = gp_Vec()
        surf.D1(u, v, p, du, dv)
        normal = du.Crossed(dv)
        if normal.Magnitude() < 1e-10:
            return (0.0, 0.0, 1.0)
        normal.Normalize()
        nx, ny, nz = normal.X(), normal.Y(), normal.Z()
        if f.Orientation() == TopAbs_REVERSED:
            return (-nx, -ny, -nz)
        return (nx, ny, nz)
    except RuntimeError:
        return (0.0, 0.0, 1.0)


def _edge_hidden_for_custom_wireframe(dm: TopTools_IndexedDataMapOfShapeListOfShape, edge: Any) -> bool:
    """True if this edge should not appear in the seam-filtered wireframe overlay."""
    if _edge_is_topo_seam(dm, edge):
        return True
    faces = _unique_incident_faces(dm, edge)
    if len(faces) != 2:
        return False
    n1 = _face_outward_normal_at_mid_uv(faces[0])
    n2 = _face_outward_normal_at_mid_uv(faces[1])
    dot = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
    theta = math.acos(max(-1.0, min(1.0, dot)))
    return theta < _WIREFRAME_SMOOTH_EDGE_MAX_ANGLE_RAD


def seam_filtered_edge_compound(shape: Any) -> Any | None:
    """Compound of edges for CAD-style wireframe: drop periodic seams and smooth internal joins."""
    dm = _edge_face_ancestor_map(shape)
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    n = 0
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        edge = topods.Edge(exp.Current())
        if not _edge_hidden_for_custom_wireframe(dm, edge):
            builder.Add(compound, edge)
            n += 1
        exp.Next()
    if n == 0:
        return None
    return compound


def default_material() -> Graphic3d_MaterialAspect:
    """CAD-viewer PBR material: smooth plastic with visible specular highlights."""
    mat = Graphic3d_MaterialAspect()
    pbr = Graphic3d_PBRMaterial()
    pbr.SetMetallic(0.0)
    pbr.SetRoughness(0.30)
    pbr.SetIOR(1.5)
    mat.SetPBRMaterial(pbr)
    mat.SetShininess(0.4)
    return mat


DEFAULT_MATERIAL = default_material()


def overlay_flat_pbr_material() -> Graphic3d_MaterialAspect:
    """Fully diffuse PBR: hover face tint reads close to ``SetColor`` (satin bodies look darker)."""
    mat = Graphic3d_MaterialAspect()
    pbr = Graphic3d_PBRMaterial()
    pbr.SetMetallic(0.0)
    pbr.SetRoughness(1.0)
    pbr.SetIOR(1.5)
    mat.SetPBRMaterial(pbr)
    mat.SetShininess(0.0)
    return mat


OVERLAY_FLAT_PBR_MATERIAL = overlay_flat_pbr_material()

# Translucent measurement anchor face: same plastic PBR as assembly bodies (visible specular).
OVERLAY_SATIN_PBR_MATERIAL = DEFAULT_MATERIAL


# Iso-suppression aspects don't carry per-AIS state — the U / V suppression
# pair is the same recipe for every drawer. Allocating two fresh
# ``Prs3d_IsoAspect`` objects per instance was an easy-to-miss per-part cost
# (~15 ms for every 5 000 instances in isolation; more in context because it
# keeps the allocator busy during the hot walk). OCC stores these via
# smart-pointer handles, so a single shared pair is fine across every AIS.
_SHARED_NO_ISO_U = Prs3d_IsoAspect(BLACK, Aspect_TOL_SOLID, 1.0, 0)
_SHARED_NO_ISO_V = Prs3d_IsoAspect(BLACK, Aspect_TOL_SOLID, 1.0, 0)


def suppress_isolines_on_drawer(drawer: Any) -> None:
    """Disable iso-parametric U/V grid lines on *drawer* without touching boundaries.

    Used by overlays (e.g. instance hover outline) that render a shape in
    ``AIS_WireFrame``: OCC would otherwise draw the face's parametric iso
    curves in the drawer's default (grey) iso color alongside the BRep
    edges, so the user sees stray grey lines mixed with the orange hover
    wire. Applying the shared zero-iso aspects strips those without
    reallocating Prs3d objects per overlay.
    """
    drawer.SetUIsoAspect(_SHARED_NO_ISO_U)
    drawer.SetVIsoAspect(_SHARED_NO_ISO_V)
    try:
        drawer.SetIsoOnPlane(False)
    except (AttributeError, TypeError, RuntimeError):
        pass
    try:
        drawer.SetIsoOnTriangulation(False)
    except (AttributeError, TypeError, RuntimeError):
        pass


def setup_root_face_boundary_and_iso(drawer: Any) -> tuple[Any, Any]:
    """Black BRep boundaries, G1 suppression, zero isolines on a ``Prs3d_Drawer`` (root or custom)."""
    drawer.SetFaceBoundaryDraw(True)
    drawer.SetupOwnFaceBoundaryAspect()
    drawer.FaceBoundaryAspect().SetColor(BLACK)
    drawer.FaceBoundaryAspect().SetWidth(2.0)
    drawer.SetFaceBoundaryUpperContinuity(GeomAbs_Shape.GeomAbs_G1)
    drawer.SetUIsoAspect(_SHARED_NO_ISO_U)
    drawer.SetVIsoAspect(_SHARED_NO_ISO_V)
    drawer.SetIsoOnPlane(False)
    drawer.SetIsoOnTriangulation(False)
    return _SHARED_NO_ISO_U, _SHARED_NO_ISO_V


def configure_single_face_overlay_black_boundaries(ais: AIS_ColoredShape, face_shape: Any) -> None:
    """Root + ``CustomAspects(face)`` black BRep boundaries (``AIS_ColoredShape`` only; not on ``AIS_Shape``)."""
    drawer = ais.Attributes()
    no_iso, no_iso_v = setup_root_face_boundary_and_iso(drawer)
    face = topods.Face(face_shape)
    ca = ais.CustomAspects(face)
    ca.SetFaceBoundaryDraw(True)
    ca.SetupOwnFaceBoundaryAspect()
    ca.FaceBoundaryAspect().SetColor(BLACK)
    ca.FaceBoundaryAspect().SetWidth(2.0)
    ca.SetFaceBoundaryUpperContinuity(GeomAbs_Shape.GeomAbs_G1)
    ca.SetUIsoAspect(no_iso)
    ca.SetVIsoAspect(no_iso_v)
    ca.SetIsoOnPlane(False)
    ca.SetIsoOnTriangulation(False)


def configure_uniform_ais_shape(ais: AIS_Shape) -> None:
    """Bodies without per-face XCAF colors: root drawer only (no O(faces) ``CustomAspects`` loop)."""
    setup_root_face_boundary_and_iso(ais.Attributes())


def configure_colored_shape_faces(
    ais: AIS_ColoredShape,
    shape: Any,
    instance: ComponentInstance,
) -> None:
    """Per-face colors + iso/boundary on each face (required for ``AIS_ColoredShape`` seam behaviour).

    Note: we deliberately materialise ``CustomAspects`` up-front for **every**
    face even though OCC would auto-link them to the root drawer. The downstream
    :meth:`_apply_face_boundary_on_instances` pass in ``viewer_view.set_view_mode``
    iterates every face and calls ``ais.CustomAspects(face)``; if those drawers
    don't exist yet, each call creates one AND forces the context to mark the
    whole AIS for ``Redisplay`` (presentation regrouping). On a 1 600-instance
    STEP with a few hundred XCAF-coloured faces per part that regroup-and-recompute
    pass effectively hangs the UI after "Finalizing 3D view". Pre-creating them
    here means ``_apply_face_boundary_on_instances`` only flips an existing bool
    on each drawer — no structural change, no Redisplay thrash.
    """
    drawer = ais.Attributes()
    no_iso, no_iso_v = setup_root_face_boundary_and_iso(drawer)

    face_colors = instance.part.face_colors

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    idx = 0
    while exp.More():
        face = topods.Face(exp.Current())
        if instance.color_override is None and idx < len(face_colors):
            fc = face_colors[idx]
            if fc is not None:
                ais.SetCustomColor(face, rgba_to_quantity_color(fc))
        ca = ais.CustomAspects(face)
        ca.SetFaceBoundaryDraw(True)
        ca.SetupOwnFaceBoundaryAspect()
        ca.FaceBoundaryAspect().SetColor(BLACK)
        ca.FaceBoundaryAspect().SetWidth(2.0)
        ca.SetFaceBoundaryUpperContinuity(GeomAbs_Shape.GeomAbs_G1)
        ca.SetUIsoAspect(no_iso)
        ca.SetVIsoAspect(no_iso_v)
        ca.SetIsoOnPlane(False)
        ca.SetIsoOnTriangulation(False)
        exp.Next()
        idx += 1
