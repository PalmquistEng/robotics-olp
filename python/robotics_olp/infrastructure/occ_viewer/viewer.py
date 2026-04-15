"""AIS-backed viewer: displays OCC shapes via AIS_Shape or AIS_ColoredShape (per-face colors).

Provides the public API that MainController and its mixins expect.
"""

from __future__ import annotations

import logging
import math
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator
from uuid import UUID

import numpy as np
from OCC.Core.AIS import AIS_ColoredShape, AIS_Point, AIS_Shape, AIS_Shaded, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_SOLID, Aspect_TOM_PLUS
from OCC.Core.Graphic3d import (
    Graphic3d_Camera,
    Graphic3d_MaterialAspect,
    Graphic3d_PBRMaterial,
    Graphic3d_TOSM_PBR,
    Graphic3d_TransformPersScaledAbove,
)
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import Geom_CartesianPoint
from OCC.Core.GeomAbs import GeomAbs_Shape
from OCC.Core.Prs3d import Prs3d_IsoAspect, Prs3d_LineAspect, Prs3d_PointAspect
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_sRGB
from OCC.Core.StdSelect import StdSelect_BRepOwner
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopTools import (
    TopTools_IndexedDataMapOfShapeListOfShape,
    TopTools_IndexedMapOfShape,
    TopTools_ListIteratorOfListOfShape,
)
from OCC.Core.TopoDS import TopoDS_Compound, topods
from OCC.Core.V3d import (
    V3d_Xneg,
    V3d_Xpos,
    V3d_XposYnegZpos,
    V3d_Yneg,
    V3d_Ypos,
    V3d_Zneg,
    V3d_Zpos,
)
from OCC.Core.gp import gp_Pnt, gp_Trsf, gp_Vec

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.poi import POIEntry, POIGeometryCache
from robotics_olp.domain.model.selection import (
    InspectionMode,
    PickMode,
    PickResult,
    ViewMode,
    ViewPreset,
)
from robotics_olp.infrastructure.occ_viewer.scene_controller import OccSceneController

if TYPE_CHECKING:
    from robotics_olp.core_types import Point3
    from robotics_olp.domain.model.material import Material
    from robotics_olp.domain.model.part import PartDefinition
    from robotics_olp.infrastructure.occ_viewer.viewport_widget import OccViewport

log = logging.getLogger(__name__)


def _rgba_to_quantity_color(rgba: tuple[float, ...]) -> Quantity_Color:
    """Convert an sRGB RGBA tuple (0-1) to OCC Quantity_Color (sRGB)."""
    return Quantity_Color(rgba[0], rgba[1], rgba[2], Quantity_TOC_sRGB)


def _rgba_almost_equal(a: tuple[float, ...], b: tuple[float, ...], *, eps: float = 1e-5) -> bool:
    """Float-safe RGBA equality (STEP / OCC may differ in the last bits)."""
    if len(a) < 4 or len(b) < 4:
        return False
    return all(abs(float(a[i]) - float(b[i])) <= eps for i in range(4))


def _face_color_palette_degenerate(
    node: ComponentInstance,
) -> tuple[float, float, float, float] | None:
    """If ``face_colors`` exists and every face resolves to one RGBA, return it; else ``None``.

    ``None`` in ``face_colors`` uses ``effective_visual().color`` (same rule as ``AIS_ColoredShape``
    unset faces). When all faces share one resolved color, ``AIS_Shape`` + ``SetColor`` matches
    ``AIS_ColoredShape`` without an O(faces) loop — including the case where that color differs
    from ``part.visual.color`` (shape default wins in ``_resolve_part_color`` but every face is
    explicitly the same XCAF color).
    """
    fc_list = node.part.face_colors
    if fc_list is None or len(fc_list) == 0:
        return None
    base = node.effective_visual().color
    ref: tuple[float, ...] | None = None
    for fc in fc_list:
        resolved: tuple[float, ...] = fc if fc is not None else base
        if ref is None:
            ref = resolved
        elif not _rgba_almost_equal(resolved, ref):
            return None
    return ref


def _np_4x4_to_gp_trsf(mat: np.ndarray) -> gp_Trsf:
    """Convert a column-vector 4x4 numpy matrix to gp_Trsf."""
    trsf = gp_Trsf()
    trsf.SetValues(
        mat[0, 0], mat[0, 1], mat[0, 2], mat[0, 3],
        mat[1, 0], mat[1, 1], mat[1, 2], mat[1, 3],
        mat[2, 0], mat[2, 1], mat[2, 2], mat[2, 3],
    )
    return trsf


_BLACK = Quantity_Color(0.0, 0.0, 0.0, Quantity_TOC_sRGB)
_SELECT_GREEN = Quantity_Color(0.0, 0.85, 0.3, Quantity_TOC_sRGB)
# Prs3d_PointAspect constructor scale alone often has no visible effect on AIS_Point; use
# Graphic3d_TransformPersScaledAbove so the cross scales in the view (ratio vs default size).
_SELECTION_VERTEX_MARKER_BASE = 15.0
_SELECTION_VERTEX_VIEW_SCALE = 3.0

_AIS_SEL_SHAPE = 0
_AIS_SEL_VERTEX = 1
_AIS_SEL_EDGE = 2
_AIS_SEL_FACE = 4

_PICK_MODE_TO_AIS = {
    PickMode.VERTEX: _AIS_SEL_VERTEX,
    PickMode.EDGE: _AIS_SEL_EDGE,
    PickMode.FACE: _AIS_SEL_FACE,
}

_TOPABS_TO_PICK_MODE = {
    TopAbs_FACE: PickMode.FACE,
    TopAbs_EDGE: PickMode.EDGE,
    TopAbs_VERTEX: PickMode.VERTEX,
}


def _edge_geometry_for_pick(part: Any, edge_index: int) -> tuple[str | None, float | None]:
    """Curve type label and length (mm) from part B-Rep for a pick edge index (MapShapes order)."""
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


def _build_shape_index_map(shape: Any, shape_type: int) -> TopTools_IndexedMapOfShape:
    """Build a 1-based indexed map of sub-shapes for face/edge/vertex index lookup."""
    map_ = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, shape_type, map_)
    return map_


def _edge_face_ancestor_map(shape: Any) -> TopTools_IndexedDataMapOfShapeListOfShape:
    """Map each ``TopoDS_Edge`` in *shape* to incident ``TopoDS_Face`` shapes."""
    dm = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, dm)
    return dm


def _edge_is_periodic_seam_on_face(edge: Any, face: Any) -> bool:
    """True if *edge* is a closing seam on the periodic UV space of *face* (``BRep_Tool::IsClosed``)."""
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


# Hide smooth joins in custom wireframe (STEP split faces, shallow creases). Edges with a
# larger angle between outward face normals (at UV mid) are kept as sharp / feature edges.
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


def _seam_filtered_edge_compound(shape: Any) -> Any | None:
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


def _default_material() -> Graphic3d_MaterialAspect:
    """CAD-viewer PBR material: smooth plastic with visible specular highlights."""
    mat = Graphic3d_MaterialAspect()
    pbr = Graphic3d_PBRMaterial()
    pbr.SetMetallic(0.0)
    pbr.SetRoughness(0.30)
    pbr.SetIOR(1.5)
    mat.SetPBRMaterial(pbr)
    mat.SetShininess(0.4)
    return mat


_DEFAULT_MATERIAL = _default_material()


def _setup_root_face_boundary_and_iso(drawer: Any) -> tuple[Any, Any]:
    """Black BRep boundaries, G1 suppression, zero isolines on a ``Prs3d_Drawer`` (root or custom)."""
    drawer.SetFaceBoundaryDraw(True)
    drawer.SetupOwnFaceBoundaryAspect()
    drawer.FaceBoundaryAspect().SetColor(_BLACK)
    drawer.FaceBoundaryAspect().SetWidth(2.0)
    drawer.SetFaceBoundaryUpperContinuity(GeomAbs_Shape.GeomAbs_G1)
    no_iso = Prs3d_IsoAspect(_BLACK, Aspect_TOL_SOLID, 1.0, 0)
    no_iso_v = Prs3d_IsoAspect(_BLACK, Aspect_TOL_SOLID, 1.0, 0)
    drawer.SetUIsoAspect(no_iso)
    drawer.SetVIsoAspect(no_iso_v)
    drawer.SetIsoOnPlane(False)
    drawer.SetIsoOnTriangulation(False)
    return no_iso, no_iso_v


def _configure_uniform_ais_shape(ais: AIS_Shape) -> None:
    """Bodies without per-face XCAF colors: root drawer only (no O(faces) ``CustomAspects`` loop)."""
    _setup_root_face_boundary_and_iso(ais.Attributes())


def _configure_colored_shape_faces(ais: AIS_ColoredShape, shape: Any, instance: ComponentInstance) -> None:
    """Per-face colors + iso/boundary on each face (required for ``AIS_ColoredShape`` seam behaviour).

    ``SetIsoOnTriangulation(False)`` on the root drawer is not enough for ``AIS_ColoredShape``:
    per-face ``CustomAspects`` inherit their own presentation settings; without the same flags,
    periodic surfaces (e.g. cylinders) often still show seam lines as triangulation isos.
    """
    drawer = ais.Attributes()
    no_iso, no_iso_v = _setup_root_face_boundary_and_iso(drawer)

    face_colors = instance.part.face_colors

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    idx = 0
    while exp.More():
        face = topods.Face(exp.Current())
        if instance.color_override is None and idx < len(face_colors):
            fc = face_colors[idx]
            if fc is not None:
                ais.SetCustomColor(face, _rgba_to_quantity_color(fc))
        ca = ais.CustomAspects(face)
        ca.SetFaceBoundaryDraw(True)
        ca.SetupOwnFaceBoundaryAspect()
        ca.FaceBoundaryAspect().SetColor(_BLACK)
        ca.FaceBoundaryAspect().SetWidth(2.0)
        ca.SetFaceBoundaryUpperContinuity(GeomAbs_Shape.GeomAbs_G1)
        ca.SetUIsoAspect(no_iso)
        ca.SetVIsoAspect(no_iso_v)
        ca.SetIsoOnPlane(False)
        ca.SetIsoOnTriangulation(False)
        exp.Next()
        idx += 1


class OccViewer:
    """Python-side viewer backed by AIS (Open CASCADE)."""

    def __init__(self, viewport: OccViewport) -> None:
        self._viewport = viewport
        self._poi_cache = POIGeometryCache()
        self._assembly: Assembly | None = None

        self._uuid_to_ais: dict[UUID, AIS_Shape] = {}
        self._uuid_to_instance: dict[UUID, ComponentInstance] = {}
        self._wf_edge_overlays: dict[UUID, AIS_Shape] = {}

        self._hover_hilighted: list[AIS_Shape] = []
        self._ghosted_uids: set[UUID] = set()
        self._selected_uids: set[UUID] = set()
        self._focused_uid: UUID | None = None
        self._selection_overlay: AIS_Shape | None = None
        self._inspection_active_uid: UUID | None = None
        self._face_map: TopTools_IndexedMapOfShape | None = None
        self._edge_map: TopTools_IndexedMapOfShape | None = None
        self._vertex_map: TopTools_IndexedMapOfShape | None = None

        self.scene_controller = OccSceneController(self)

        self._ais_drives_hover = False
        self._ais_drives_selection = False

    @property
    def _height(self) -> int:
        """Viewport height in pixels (used by measurement mixin for Y-flip)."""
        return self._viewport.height()

    # -- Assembly loading (the critical path) --------------------------------

    def load_assembly(self, assembly: Assembly) -> None:
        t0 = time.perf_counter()
        ctx = self._viewport.context
        ctx.EraseAll(False)

        self._assembly = assembly
        self._uuid_to_ais.clear()
        self._uuid_to_instance.clear()
        self._wf_edge_overlays.clear()
        self._hover_hilighted.clear()
        self._ghosted_uids.clear()
        self._selected_uids.clear()
        self._unfocus_instance()  

        t_after_setup = time.perf_counter()
        instance_count = 0
        colored_shape_count = 0

        def _walk(node: Assembly | ComponentInstance, parent_xform: np.ndarray) -> None:
            nonlocal instance_count, colored_shape_count
            if isinstance(node, ComponentInstance):
                world = parent_xform @ node.transform
                shape = node.part.occ_shape
                if shape is None:
                    return

                fc_list = node.part.face_colors
                uniform_face_rgba: tuple[float, float, float, float] | None = None
                if fc_list and node.color_override is None:
                    uniform_face_rgba = _face_color_palette_degenerate(node)
                use_per_face = (
                    fc_list is not None
                    and len(fc_list) > 0
                    and node.color_override is None
                    and uniform_face_rgba is None
                )
                if use_per_face:
                    ais = AIS_ColoredShape(shape)
                else:
                    ais = AIS_Shape(shape)
                ais.SetMaterial(_DEFAULT_MATERIAL)

                vis = node.effective_visual()
                display_rgba = uniform_face_rgba if uniform_face_rgba is not None else vis.color
                ctx.SetColor(ais, _rgba_to_quantity_color(display_rgba), False)
                if vis.transparency > 0:
                    ctx.SetTransparency(ais, vis.transparency, False)

                if use_per_face:
                    _configure_colored_shape_faces(ais, shape, node)
                    colored_shape_count += 1
                else:
                    _configure_uniform_ais_shape(ais)
                # Shapes are already BRepMeshed during import (mesh_shape). Do not set a stricter
                # per-AIS deviation here — OCCT will otherwise retriangulate on Display (very slow).

                trsf = _np_4x4_to_gp_trsf(world)
                ctx.SetLocation(ais, TopLoc_Location(trsf))

                ctx.Display(ais, False)
                instance_count += 1

                self._uuid_to_ais[node.id] = ais
                self._uuid_to_instance[node.id] = node

            elif isinstance(node, Assembly):
                for child in node.nodes:
                    _walk(child, parent_xform)

        with self._suspend_immediate_view_redraw():
            _walk(assembly, np.eye(4, dtype=np.float64))
        t_after_walk = time.perf_counter()
        ctx.UpdateCurrentViewer()
        t_done = time.perf_counter()

        log.info(
            "AIS scene: %d instances displayed (%d multi-color AIS_ColoredShape, %d uniform AIS_Shape)",
            instance_count,
            colored_shape_count,
            instance_count - colored_shape_count,
        )
        log.info(
            "load_assembly timing: erase=%.3fs walk+display=%.3fs update_viewer=%.3fs (instances=%d)",
            t_after_setup - t0,
            t_after_walk - t_after_setup,
            t_done - t_after_walk,
            instance_count,
        )

    @contextmanager
    def _suspend_immediate_view_redraw(self) -> Iterator[None]:
        """Defer intermediate view redraws while AIS presentations are updated."""
        view = self._viewport.view
        prev = view.SetImmediateUpdate(False)
        try:
            yield
        finally:
            view.SetImmediateUpdate(prev)

    # -- Camera / view -------------------------------------------------------

    def orbit(self, dx: float, dy: float) -> None:
        pass

    def pan(self, dx: float, dy: float) -> None:
        pass

    def zoom(self, factor: float) -> None:
        pass

    def fit_all(self) -> None:
        self._viewport.display.FitAll()

    def fit_to_selection(self, instance_ids: set[UUID]) -> None:
        if not instance_ids:
            return
        ctx = self._viewport.context
        ctx.ClearSelected(False)
        for uid in instance_ids:
            ais = self._uuid_to_ais.get(uid)
            if ais is not None:
                ctx.AddOrRemoveSelected(ais, False)
        ctx.FitSelected(self._viewport.view, 0.05, True)
        ctx.ClearSelected(True)

    def set_orthographic(self, enabled: bool) -> None:
        """Toggle projection while keeping the same apparent zoom (view-plane height)."""
        view = self._viewport.view
        camera = view.Camera()
        dist = camera.Distance()
        vd_before = camera.ViewDimensions(dist)
        height_before = vd_before.Y()
        if enabled:
            camera.SetProjectionType(Graphic3d_Camera.Projection_Orthographic)
        else:
            camera.SetProjectionType(Graphic3d_Camera.Projection_Perspective)
        vd_after = camera.ViewDimensions(camera.Distance())
        h_after = vd_after.Y()
        if h_after > 1e-12 and height_before > 0:
            camera.SetScale(camera.Scale() * (height_before / h_after))
        view.Redraw()

    def set_view_preset(self, preset: ViewPreset) -> None:
        _PRESET_MAP = {
            ViewPreset.FRONT: V3d_Yneg,
            ViewPreset.BACK: V3d_Ypos,
            ViewPreset.RIGHT: V3d_Xpos,
            ViewPreset.LEFT: V3d_Xneg,
            ViewPreset.TOP: V3d_Zpos,
            ViewPreset.BOTTOM: V3d_Zneg,
            ViewPreset.ISOMETRIC: V3d_XposYnegZpos,
        }
        proj = _PRESET_MAP.get(preset)
        if proj is not None:
            self._viewport.view.SetProj(proj)
            self._viewport.display.FitAll()

    def update_camera(self) -> None:
        pass

    # -- Rendering / frame ---------------------------------------------------

    def get_qimage(self) -> None:
        return None

    def resize_offscreen(self, width: int, height: int) -> None:
        pass

    def _apply_face_boundary_on_instances(self, enabled: bool) -> None:
        """Toggle BRep face boundary lines on each AIS (root + per-face custom drawers)."""
        ctx = self._viewport.context
        for uid, ais in self._uuid_to_ais.items():
            ci = self._uuid_to_instance.get(uid)
            if ci is None or ci.part.occ_shape is None:
                continue
            shape = ci.part.occ_shape
            ais.Attributes().SetFaceBoundaryDraw(enabled)
            if enabled:
                ais.Attributes().SetFaceBoundaryUpperContinuity(GeomAbs_Shape.GeomAbs_G1)
            if isinstance(ais, AIS_ColoredShape):
                exp = TopExp_Explorer(shape, TopAbs_FACE)
                while exp.More():
                    face = topods.Face(exp.Current())
                    ca = ais.CustomAspects(face)
                    ca.SetFaceBoundaryDraw(enabled)
                    if enabled:
                        ca.SetFaceBoundaryUpperContinuity(GeomAbs_Shape.GeomAbs_G1)
                    exp.Next()
            ctx.Redisplay(ais, False)

    def _tear_down_custom_wireframe(self, ctx: Any) -> None:
        """Remove seam-filtered WF overlays and restore solid appearance (transparency + display mode)."""
        if not self._wf_edge_overlays:
            return
        for o in self._wf_edge_overlays.values():
            try:
                ctx.Erase(o, False)
            except Exception:
                pass
        for uid, ais_body in self._uuid_to_ais.items():
            ci = self._uuid_to_instance.get(uid)
            if ci is None:
                continue
            vis = ci.effective_visual()
            if vis.transparency > 0:
                ctx.SetTransparency(ais_body, vis.transparency, False)
            else:
                ctx.UnsetTransparency(ais_body, False)
            try:
                ais_body.SetDisplayMode(AIS_Shaded)
            except Exception:
                pass

    def _ensure_wireframe_edge_overlays(self, ctx: Any) -> None:
        """Lazily build one non-selectable ``AIS_Shape`` (edge compound) per instance."""
        if self._wf_edge_overlays:
            return
        for uid, ais_body in self._uuid_to_ais.items():
            ci = self._uuid_to_instance.get(uid)
            if ci is None or ci.part.occ_shape is None:
                continue
            comp = _seam_filtered_edge_compound(ci.part.occ_shape)
            if comp is None:
                log.debug(
                    "Wireframe overlay skipped for instance %s: no edges after seam/smooth filter.",
                    uid,
                )
                continue
            wais = AIS_Shape(comp)
            ctx.SetColor(wais, _BLACK, False)
            ctx.SetLocation(wais, ctx.Location(ais_body))
            try:
                ctx.Deactivate(wais)
            except Exception:
                pass
            self._wf_edge_overlays[uid] = wais

    def _activate_custom_wireframe(self, ctx: Any) -> None:
        """Wireframe via filtered edge compounds; solids stay shaded + fully transparent for picking."""
        self._ensure_wireframe_edge_overlays(ctx)
        for uid, ais_body in self._uuid_to_ais.items():
            ci = self._uuid_to_instance.get(uid)
            if ci is None:
                continue
            vis = ci.effective_visual()
            overlay = self._wf_edge_overlays.get(uid)
            if overlay is not None:
                ctx.SetTransparency(ais_body, 1.0, False)
                try:
                    ais_body.SetDisplayMode(AIS_Shaded)
                except Exception:
                    pass
                ctx.Display(overlay, False)
                try:
                    overlay.SetDisplayMode(AIS_WireFrame)
                except Exception:
                    pass
                try:
                    ctx.Deactivate(overlay)
                except Exception:
                    pass
            else:
                pname = (
                    (ci.part.metadata.name if ci.part.metadata else None)
                    or str(ci.part.id)
                )
                log.warning(
                    "Wireframe: no filtered-edge overlay for instance %s (part=%s); "
                    "using native AIS wireframe for this body (all topological edges).",
                    uid,
                    pname,
                )
                if vis.transparency > 0:
                    ctx.SetTransparency(ais_body, vis.transparency, False)
                else:
                    ctx.UnsetTransparency(ais_body, False)
                try:
                    ais_body.SetDisplayMode(AIS_WireFrame)
                except Exception:
                    pass

    def set_view_mode(self, mode: ViewMode, *, from_load: bool = False) -> None:
        ctx = self._viewport.context
        view = self._viewport.view
        drawer = ctx.DefaultDrawer()
        wf_line = Prs3d_LineAspect(_BLACK, Aspect_TOL_SOLID, 1.5)

        if mode == ViewMode.SHADED:
            self._tear_down_custom_wireframe(ctx)
            view.SetComputedMode(False)
            ctx.SetDisplayMode(AIS_Shaded, True)
            view.SetShadingModel(Graphic3d_TOSM_PBR)
            drawer.SetFaceBoundaryDraw(False)
            self._apply_face_boundary_on_instances(False)
        elif mode == ViewMode.SHADED_WITH_EDGES:
            self._tear_down_custom_wireframe(ctx)
            view.SetComputedMode(False)
            ctx.SetDisplayMode(AIS_Shaded, True)
            view.SetShadingModel(Graphic3d_TOSM_PBR)
            drawer.SetFaceBoundaryDraw(True)
            # load_assembly already enabled boundaries (per-face for AIS_ColoredShape, root for AIS_Shape).
            if not from_load:
                self._apply_face_boundary_on_instances(True)
        elif mode == ViewMode.WIREFRAME:
            view.SetComputedMode(False)
            view.SetShadingModel(Graphic3d_TOSM_PBR)
            drawer.SetFaceBoundaryDraw(False)
            self._apply_face_boundary_on_instances(False)
            drawer.SetWireDraw(True)
            drawer.SetWireAspect(wf_line)
            drawer.SetUnFreeBoundaryDraw(True)
            drawer.SetUnFreeBoundaryAspect(wf_line)
            drawer.SetFreeBoundaryDraw(True)
            drawer.SetFreeBoundaryAspect(wf_line)
            drawer.SetSeenLineAspect(wf_line)
            ctx.SetDisplayMode(AIS_Shaded, True)
            self._activate_custom_wireframe(ctx)
        ctx.UpdateCurrentViewer()

    # -- Picking (AIS detection) ---------------------------------------------

    def _find_detected_uuid(self) -> UUID | None:
        """Identify which stored AIS object is currently detected by the context."""
        ctx = self._viewport.context
        if not ctx.HasDetected():
            return None
        ctx.InitDetected()
        while ctx.MoreDetected():
            owner = ctx.DetectedCurrentOwner()
            if owner is not None and owner.HasSelectable():
                for uid, ais in self._uuid_to_ais.items():
                    if owner.IsSameSelectable(ais):
                        return uid
            ctx.NextDetected()
        return None

    def pick(self, x: int, y: int, mode: PickMode) -> PickResult | None:
        if self._focused_uid is not None:
            result = self._resolve_detected_subshape()
            if result is not None and (mode == PickMode.INSTANCE or result.mode == mode):
                return result
            return result
        uid = self._find_detected_uuid()
        if uid is not None:
            return PickResult(mode=mode, instance_id=uid)
        return None

    def pick_topology_priority(self, x: int, y: int, cancelled: Any = None) -> PickResult | None:
        if self._focused_uid is not None:
            return self._resolve_detected_subshape()
        return self.pick(x, y, PickMode.INSTANCE)

    def pick_hover_topology(
        self,
        x: int,
        y: int,
        face_result: PickResult | None = None,
        cancelled: Any = None,
    ) -> PickResult | None:
        if self._focused_uid is not None:
            return self._resolve_detected_subshape() or face_result
        uid = self._find_detected_uuid()
        if uid is not None:
            return PickResult(mode=PickMode.INSTANCE, instance_id=uid)
        return face_result

    def pick_all(self, x: int, y: int, **kwargs: Any) -> list[PickResult]:
        if self._focused_uid is not None:
            result = self._resolve_detected_subshape()
            return [result] if result is not None else []
        result = self.pick(x, y, PickMode.INSTANCE)
        return [result] if result is not None else []

    # -- Highlighting --------------------------------------------------------

    def _clear_hover_hilight(self) -> None:
        """Remove all programmatic hover highlights."""
        ctx = self._viewport.context
        for ais in self._hover_hilighted:
            ctx.Unhilight(ais, False)
        self._hover_hilighted.clear()

    def set_hover_highlight(self, result: PickResult | None) -> None:
        if self._ais_drives_hover:
            return
        ctx = self._viewport.context
        self._clear_hover_hilight()
        if result is not None and result.instance_id is not None:
            ais = self._uuid_to_ais.get(result.instance_id)
            if ais is not None:
                ctx.Hilight(ais, False)
                self._hover_hilighted.append(ais)
        ctx.UpdateCurrentViewer()

    def set_selection_highlight(self, result: PickResult | None) -> None:
        ctx = self._viewport.context
        self._clear_selection_overlay()
        if result is None or self._focused_uid is None:
            ctx.UpdateCurrentViewer()
            return
        if result.instance_id != self._focused_uid:
            ctx.UpdateCurrentViewer()
            return

        sub_shape = self._get_subshape_from_result(result)
        if sub_shape is None:
            ctx.UpdateCurrentViewer()
            return

        ais_obj = self._uuid_to_ais.get(self._focused_uid)
        if ais_obj is None:
            ctx.UpdateCurrentViewer()
            return

        if result.mode == PickMode.VERTEX:
            pnt = BRep_Tool.Pnt(topods.Vertex(sub_shape))
            geom_pt = Geom_CartesianPoint(pnt)
            overlay = AIS_Point(geom_pt)
            drawer = overlay.Attributes()
            pa = Prs3d_PointAspect(
                Aspect_TOM_PLUS,
                _SELECT_GREEN,
                _SELECTION_VERTEX_MARKER_BASE,
            )
            drawer.SetPointAspect(pa)
            overlay.SetColor(_SELECT_GREEN)
        else:
            overlay = AIS_Shape(sub_shape)
            overlay.SetColor(_SELECT_GREEN)
            overlay.SetWidth(3.0)

        loc = ctx.Location(ais_obj)
        ctx.SetLocation(overlay, loc)
        ctx.Display(overlay, False)
        if result.mode == PickMode.VERTEX:
            world_pnt = pnt.Transformed(loc.Transformation())
            overlay.SetTransformPersistence(
                Graphic3d_TransformPersScaledAbove(_SELECTION_VERTEX_VIEW_SCALE, world_pnt),
            )
            ctx.Redisplay(overlay, False)
        ctx.Deactivate(overlay)
        self._selection_overlay = overlay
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

    # -- Visibility / isolation / inspection ---------------------------------

    def update_visibility(self, instance_id: UUID, visible: bool) -> None:
        ais = self._uuid_to_ais.get(instance_id)
        if ais is None:
            return
        ctx = self._viewport.context
        if visible:
            ctx.Display(ais, False)
        else:
            ctx.Erase(ais, False)
        ctx.UpdateCurrentViewer()

    # Ghosting only adjusts transparency so presentations are not rebuilt
    # (no ClearCustomAspects / Redisplay per part).
    _GHOST_TRANSPARENCY = 0.85

    def _restore_instance_transparency(self, uid: UUID) -> None:
        """Clear ghost transparency and re-apply the instance's model transparency."""
        ais = self._uuid_to_ais.get(uid)
        ci = self._uuid_to_instance.get(uid)
        if ais is None or ci is None:
            return
        ctx = self._viewport.context
        orig_t = ci.effective_visual().transparency
        if orig_t > 0:
            ctx.SetTransparency(ais, orig_t, False)
        else:
            ctx.UnsetTransparency(ais, False)

    def set_ghosted_instances(self, ghosted_ids: set[UUID]) -> None:
        ctx = self._viewport.context
        newly_ghosted = ghosted_ids - self._ghosted_uids
        newly_restored = self._ghosted_uids - ghosted_ids
        if not newly_ghosted and not newly_restored:
            return

        with self._suspend_immediate_view_redraw():
            for uid in newly_ghosted:
                ais = self._uuid_to_ais.get(uid)
                if ais is None:
                    continue
                ctx.SetTransparency(ais, self._GHOST_TRANSPARENCY, False)

            for uid in newly_restored:
                self._restore_instance_transparency(uid)

        self._ghosted_uids = set(ghosted_ids)
        ctx.UpdateCurrentViewer()

    def set_isolated_instances(self, visible_ids: set[UUID] | None) -> None:
        ctx = self._viewport.context
        for uid, ais in self._uuid_to_ais.items():
            if visible_ids is None or uid in visible_ids:
                ctx.Display(ais, False)
            else:
                ctx.Erase(ais, False)
        ctx.UpdateCurrentViewer()

    def set_inspection_mode(self, mode: InspectionMode, active_id: UUID | None) -> None:
        if mode == InspectionMode.ON and active_id is not None:
            ais = self._uuid_to_ais.get(active_id)
            if ais is not None:
                self._viewport.context.SetTransparency(ais, 0.7, True)
                self._inspection_active_uid = active_id
        elif mode == InspectionMode.OFF and getattr(self, "_inspection_active_uid", None) is not None:
            uid = self._inspection_active_uid
            self._inspection_active_uid = None
            if uid not in self._ghosted_uids:
                ais = self._uuid_to_ais.get(uid)
                ci = self._uuid_to_instance.get(uid)
                if ais is not None and ci is not None:
                    orig_t = ci.effective_visual().transparency
                    if orig_t > 0:
                        self._viewport.context.SetTransparency(ais, orig_t, True)
                    else:
                        self._viewport.context.UnsetTransparency(ais, True)

    def set_user_transparency(self, instance_id: UUID, alpha: float | None) -> None:
        ais = self._uuid_to_ais.get(instance_id)
        if ais is None:
            return
        ctx = self._viewport.context
        if alpha is not None:
            ctx.SetTransparency(ais, 1.0 - alpha, True)
        else:
            ci = self._uuid_to_instance.get(instance_id)
            orig_t = ci.effective_visual().transparency if ci else 0.0
            ctx.SetTransparency(ais, orig_t, True)

    # -- Instance focus (sub-shape selection) ----------------------------------

    def set_focused_instance(self, uid: UUID | None) -> None:
        """Focus an instance for sub-shape picking, or unfocus (None)."""
        if uid == self._focused_uid:
            return
        self._unfocus_instance()
        if uid is None:
            return
        ais = self._uuid_to_ais.get(uid)
        ci = self._uuid_to_instance.get(uid)
        if ais is None or ci is None or ci.part.occ_shape is None:
            return
        ctx = self._viewport.context
        shape = ci.part.occ_shape

        ctx.Deactivate(ais)
        for mode in (_AIS_SEL_FACE, _AIS_SEL_EDGE, _AIS_SEL_VERTEX):
            ctx.Activate(ais, mode)

        self._focused_uid = uid
        self._face_map = _build_shape_index_map(shape, TopAbs_FACE)
        self._edge_map = _build_shape_index_map(shape, TopAbs_EDGE)
        self._vertex_map = _build_shape_index_map(shape, TopAbs_VERTEX)

    def _unfocus_instance(self) -> None:
        """Restore whole-shape selection mode on the previously focused instance."""
        self._clear_selection_overlay()
        if self._focused_uid is not None:
            ais = self._uuid_to_ais.get(self._focused_uid)
            if ais is not None:
                ctx = self._viewport.context
                ctx.Deactivate(ais)
                ctx.Activate(ais, _AIS_SEL_SHAPE)
        self._focused_uid = None
        self._face_map = None
        self._edge_map = None
        self._vertex_map = None

    def _resolve_detected_subshape(self) -> PickResult | None:
        """Read the AIS-detected owner and resolve to a sub-shape PickResult."""
        ctx = self._viewport.context
        if not ctx.HasDetected():
            return None
        ctx.InitDetected()
        while ctx.MoreDetected():
            owner = ctx.DetectedCurrentOwner()
            if owner is None:
                ctx.NextDetected()
                continue
            brep_owner = StdSelect_BRepOwner.DownCast(owner)
            if brep_owner is not None and brep_owner.HasShape():
                sub_shape = brep_owner.Shape()
                shape_type = sub_shape.ShapeType()
                pick_mode = _TOPABS_TO_PICK_MODE.get(shape_type)
                if pick_mode is not None and self._focused_uid is not None:
                    index = self._find_subshape_index(sub_shape, shape_type)
                    if index is not None:
                        kw = {}
                        if pick_mode == PickMode.FACE:
                            kw["face_index"] = index
                        elif pick_mode == PickMode.EDGE:
                            kw["edge_index"] = index
                        elif pick_mode == PickMode.VERTEX:
                            kw["vertex_index"] = index
                        edge_curve_type: str | None = None
                        edge_length_mm: float | None = None
                        if pick_mode == PickMode.EDGE:
                            ci = self._uuid_to_instance.get(self._focused_uid)
                            if ci is not None:
                                edge_curve_type, edge_length_mm = _edge_geometry_for_pick(
                                    ci.part, index,
                                )
                        return PickResult(
                            mode=pick_mode,
                            instance_id=self._focused_uid,
                            edge_curve_type=edge_curve_type,
                            edge_length_mm=edge_length_mm,
                            **kw,
                        )
            if owner.HasSelectable():
                for uid, ais in self._uuid_to_ais.items():
                    if owner.IsSameSelectable(ais):
                        return PickResult(mode=PickMode.INSTANCE, instance_id=uid)
            ctx.NextDetected()
        return None

    def _find_subshape_index(self, sub_shape: Any, shape_type: int) -> int | None:
        """Find the 0-based domain index of a sub-shape in the indexed map."""
        map_ = {
            TopAbs_FACE: self._face_map,
            TopAbs_EDGE: self._edge_map,
            TopAbs_VERTEX: self._vertex_map,
        }.get(shape_type)
        if map_ is None:
            return None
        idx = map_.FindIndex(sub_shape)
        if idx < 1:
            return None
        return idx - 1

    def _get_subshape_from_result(self, result: PickResult) -> Any | None:
        """Look up the TopoDS sub-shape from a PickResult's index."""
        if result.mode == PickMode.FACE and result.face_index is not None:
            if self._face_map and 0 <= result.face_index < self._face_map.Size():
                return self._face_map.FindKey(result.face_index + 1)
        elif result.mode == PickMode.EDGE and result.edge_index is not None:
            if self._edge_map and 0 <= result.edge_index < self._edge_map.Size():
                return self._edge_map.FindKey(result.edge_index + 1)
        elif result.mode == PickMode.VERTEX and result.vertex_index is not None:
            if self._vertex_map and 0 <= result.vertex_index < self._vertex_map.Size():
                return self._vertex_map.FindKey(result.vertex_index + 1)
        return None

    def _clear_selection_overlay(self) -> None:
        """Remove the current sub-shape selection overlay from the scene."""
        if self._selection_overlay is not None:
            try:
                self._selection_overlay.SetTransformPersistence(None)
            except Exception:
                pass
            try:
                self._viewport.context.Remove(self._selection_overlay, False)
            except Exception:
                pass
            self._selection_overlay = None

    # -- Materials -----------------------------------------------------------

    def apply_material_pbr(self, instance_id: UUID, material: Material | None) -> None:
        pass

    # -- Measurement / snap --------------------------------------------------

    def clear_snap(self) -> None:
        pass

    def set_snap_hover(self, world_pos: Point3 | None) -> None:
        pass

    def set_snap_points(self, points: list[Point3]) -> None:
        pass

    def set_snap_hover_and_points(
        self,
        hover_pos: Point3 | None,
        points: list[Point3],
        candidates: list[Point3] | None = None,
    ) -> None:
        pass

    # -- Edge / boundary resolution ------------------------------------------

    def resolve_brep_edge_index(self, part: PartDefinition, edge_pick_index: int) -> int | None:
        """Map viewport edge index to ``part.brep.edges`` list index (both follow MapShapes order)."""
        edges = part.brep.edges
        if edge_pick_index < 0 or edge_pick_index >= len(edges):
            return None
        e = edges[edge_pick_index]
        if e.occ_index != edge_pick_index:
            for i, ed in enumerate(edges):
                if ed.occ_index == edge_pick_index:
                    return i
            return None
        return edge_pick_index

    def get_boundary_polyline(self, part: PartDefinition, edge_pick_index: int) -> list[Point3] | None:
        """Return sampled edge polyline in part-local mm, or None if unknown."""
        idx = self.resolve_brep_edge_index(part, edge_pick_index)
        if idx is None:
            return None
        poly = part.brep.edges[idx].polyline
        if not poly:
            return None
        return list(poly)

    def project_world_to_screen(self, world_pos: Point3) -> tuple[float, float] | None:
        view = self._viewport.view
        x, y, z = float(world_pos[0]), float(world_pos[1]), float(world_pos[2])
        xp, yp = view.Convert(x, y, z)
        return (float(xp), float(yp))

    # -- POI cache -----------------------------------------------------------

    def get_poi_cache(self) -> POIGeometryCache:
        return self._poi_cache

    def get_pois_for_instance(self, instance_id: UUID) -> list[POIEntry]:
        return []

    # -- Internal AIS helpers ------------------------------------------------

    def _highlight_ais(self, uid: UUID) -> None:
        """Programmatic hover highlight for a single instance (e.g. from scene controller)."""
        ais = self._uuid_to_ais.get(uid)
        if ais is None:
            return
        ctx = self._viewport.context
        self._clear_hover_hilight()
        ctx.Hilight(ais, False)
        self._hover_hilighted.append(ais)
        ctx.UpdateCurrentViewer()

    def _clear_ais_highlight(self) -> None:
        self._clear_hover_hilight()
        self._viewport.context.UpdateCurrentViewer()

    def _set_ais_selection(self, uuids: set[UUID]) -> None:
        self._selected_uids = set(uuids)

    def _clear_ais_selection(self) -> None:
        self._selected_uids = set()

    def find_selected_uuids(self) -> list[UUID]:
        """Return UUIDs of all currently selected objects."""
        return list(self._selected_uids)

    def _read_ais_selected_uuids(self) -> list[UUID]:
        """Read selected UUIDs directly from the AIS context (for click detection)."""
        ctx = self._viewport.context
        result: list[UUID] = []
        ctx.InitSelected()
        while ctx.MoreSelected():
            owner = ctx.SelectedOwner()
            if owner is not None and owner.HasSelectable():
                for uid, ais in self._uuid_to_ais.items():
                    if owner.IsSameSelectable(ais):
                        result.append(uid)
                        break
            ctx.NextSelected()
        return result

    def find_detected_uuid(self) -> UUID | None:
        """Return UUID of the currently AIS-detected (hovered) object."""
        return self._find_detected_uuid()

    # -- Lifecycle -----------------------------------------------------------

    def shutdown(self) -> None:
        self._clear_selection_overlay()
        self._focused_uid = None
        self._face_map = None
        self._edge_map = None
        self._vertex_map = None
        self._uuid_to_ais.clear()
        self._uuid_to_instance.clear()
        self._wf_edge_overlays.clear()
        self._hover_hilighted.clear()
        self._ghosted_uids.clear()
        self._selected_uids.clear()
        self._viewport.cleanup()
