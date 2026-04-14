"""AIS-backed viewer: displays OCC shapes via AIS_ColoredShape with per-face colors.

Provides the public API that MainController and its mixins expect.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from uuid import UUID

import numpy as np
from OCC.Core.AIS import AIS_ColoredShape, AIS_Point, AIS_Shape, AIS_Shaded, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_SOLID, Aspect_TOM_PLUS
from OCC.Core.Graphic3d import (
    Graphic3d_Camera,
    Graphic3d_MaterialAspect,
    Graphic3d_PBRMaterial,
    Graphic3d_TOSM_PBR,
)
from OCC.Core.BRep import BRep_Tool
from OCC.Core.Geom import Geom_CartesianPoint
from OCC.Core.Prs3d import Prs3d_IsoAspect, Prs3d_PointAspect
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_sRGB
from OCC.Core.StdSelect import StdSelect_BRepOwner
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.TopoDS import topods
from OCC.Core.V3d import (
    V3d_Xneg,
    V3d_Xpos,
    V3d_XposYnegZpos,
    V3d_Yneg,
    V3d_Ypos,
    V3d_Zneg,
    V3d_Zpos,
)
from OCC.Core.gp import gp_Trsf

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
    from robotics_olp.core_types import ColorRGBA, Point3
    from robotics_olp.domain.model.material import Material
    from robotics_olp.domain.model.part import PartDefinition
    from robotics_olp.infrastructure.occ_viewer.viewport_widget import OccViewport

log = logging.getLogger(__name__)


def _rgba_to_quantity_color(rgba: tuple[float, ...]) -> Quantity_Color:
    """Convert an sRGB RGBA tuple (0-1) to OCC Quantity_Color (sRGB)."""
    return Quantity_Color(rgba[0], rgba[1], rgba[2], Quantity_TOC_sRGB)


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


def _build_shape_index_map(shape: Any, shape_type: int) -> TopTools_IndexedMapOfShape:
    """Build a 1-based indexed map of sub-shapes for face/edge/vertex index lookup."""
    from OCC.Core.TopExp import topexp
    map_ = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, shape_type, map_)
    return map_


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


def _setup_face_boundaries(ais: AIS_ColoredShape, shape: Any) -> None:
    """Enable black BRep edges and suppress isolines on the object's drawer."""
    drawer = ais.Attributes()
    drawer.SetFaceBoundaryDraw(True)
    drawer.SetupOwnFaceBoundaryAspect()
    drawer.FaceBoundaryAspect().SetColor(_BLACK)
    drawer.FaceBoundaryAspect().SetWidth(2.0)

    no_iso = Prs3d_IsoAspect(_BLACK, Aspect_TOL_SOLID, 1.0, 0)
    drawer.SetUIsoAspect(no_iso)
    drawer.SetVIsoAspect(Prs3d_IsoAspect(_BLACK, Aspect_TOL_SOLID, 1.0, 0))
    drawer.SetIsoOnPlane(False)
    drawer.SetIsoOnTriangulation(False)

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = topods.Face(exp.Current())
        ca = ais.CustomAspects(face)
        ca.SetFaceBoundaryDraw(True)
        ca.SetupOwnFaceBoundaryAspect()
        ca.FaceBoundaryAspect().SetColor(_BLACK)
        ca.FaceBoundaryAspect().SetWidth(2.0)
        exp.Next()


class OccViewer:
    """Python-side viewer backed by AIS (Open CASCADE)."""

    def __init__(self, viewport: OccViewport) -> None:
        self._viewport = viewport
        self._poi_cache = POIGeometryCache()
        self._assembly: Assembly | None = None

        self._uuid_to_ais: dict[UUID, AIS_Shape] = {}
        self._uuid_to_instance: dict[UUID, ComponentInstance] = {}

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
        ctx = self._viewport.context
        ctx.EraseAll(False)

        self._assembly = assembly
        self._uuid_to_ais.clear()
        self._uuid_to_instance.clear()
        self._hover_hilighted.clear()
        self._ghosted_uids.clear()
        self._selected_uids.clear()
        self._unfocus_instance()  

        default_mat = _default_material()
        instance_count = 0

        def _walk(node: Assembly | ComponentInstance, parent_xform: np.ndarray) -> None:
            nonlocal instance_count
            if isinstance(node, ComponentInstance):
                world = parent_xform @ node.transform
                shape = node.part.occ_shape
                if shape is None:
                    return

                ais = AIS_ColoredShape(shape)
                ais.SetMaterial(default_mat)

                vis = node.effective_visual()
                ctx.SetColor(ais, _rgba_to_quantity_color(vis.color), False)
                if vis.transparency > 0:
                    ctx.SetTransparency(ais, vis.transparency, False)

                self._apply_face_colors(ais, shape, node)
                _setup_face_boundaries(ais, shape)

                trsf = _np_4x4_to_gp_trsf(world)
                ctx.SetLocation(ais, TopLoc_Location(trsf))

                ctx.Display(ais, False)
                instance_count += 1

                self._uuid_to_ais[node.id] = ais
                self._uuid_to_instance[node.id] = node

            elif isinstance(node, Assembly):
                for child in node.nodes:
                    _walk(child, parent_xform)

        _walk(assembly, np.eye(4, dtype=np.float64))
        ctx.UpdateCurrentViewer()

        log.info("AIS scene: %d instances displayed", instance_count)
        self.fit_all()

    @staticmethod
    def _apply_face_colors(
        ais: AIS_ColoredShape,
        shape: Any,
        node: ComponentInstance,
    ) -> None:
        """Apply per-face colors from the part definition if available."""
        face_colors: list[ColorRGBA | None] | None = node.part.face_colors
        if face_colors is None:
            return
        if node.color_override is not None:
            return
        exp = TopExp_Explorer(shape, TopAbs_FACE)
        idx = 0
        while exp.More():
            if idx < len(face_colors):
                fc = face_colors[idx]
                if fc is not None:
                    face = topods.Face(exp.Current())
                    ais.SetCustomColor(face, _rgba_to_quantity_color(fc))
            exp.Next()
            idx += 1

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
        camera = self._viewport.view.Camera()
        if enabled:
            camera.SetProjectionType(Graphic3d_Camera.Projection_Orthographic)
        else:
            camera.SetProjectionType(Graphic3d_Camera.Projection_Perspective)
        self._viewport.view.Redraw()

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

    def set_view_mode(self, mode: ViewMode) -> None:
        ctx = self._viewport.context
        view = self._viewport.view
        drawer = ctx.DefaultDrawer()
        if mode == ViewMode.SHADED:
            view.SetComputedMode(False)
            ctx.SetDisplayMode(AIS_Shaded, True)
            view.SetShadingModel(Graphic3d_TOSM_PBR)
            drawer.SetFaceBoundaryDraw(False)
        elif mode == ViewMode.SHADED_WITH_EDGES:
            view.SetComputedMode(False)
            ctx.SetDisplayMode(AIS_Shaded, True)
            view.SetShadingModel(Graphic3d_TOSM_PBR)
            drawer.SetFaceBoundaryDraw(True)
        elif mode == ViewMode.WIREFRAME:
            view.SetComputedMode(False)
            ctx.SetDisplayMode(AIS_WireFrame, True)
        elif mode == ViewMode.HLR:
            view.SetComputedMode(True)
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
            drawer.SetPointAspect(Prs3d_PointAspect(Aspect_TOM_PLUS, _SELECT_GREEN, 15.0))
            overlay.SetColor(_SELECT_GREEN)
        else:
            overlay = AIS_Shape(sub_shape)
            overlay.SetColor(_SELECT_GREEN)
            overlay.SetWidth(3.0)

        ctx.SetLocation(overlay, ctx.Location(ais_obj))
        ctx.Display(overlay, False)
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

    _GHOST_COLOR = Quantity_Color(0.98, 0.98, 0.98, Quantity_TOC_sRGB)

    def _restore_instance_appearance(self, uid: UUID) -> None:
        """Restore original color, per-face colors, and black boundaries."""
        ais = self._uuid_to_ais.get(uid)
        ci = self._uuid_to_instance.get(uid)
        if ais is None or ci is None or ci.part.occ_shape is None:
            return
        ctx = self._viewport.context
        shape = ci.part.occ_shape
        vis = ci.effective_visual()

        ais.SetColor(_rgba_to_quantity_color(vis.color))
        ais.SetMaterial(_default_material())
        self._apply_face_colors(ais, shape, ci)
        _setup_face_boundaries(ais, shape)
        ctx.Redisplay(ais, False)
        if vis.transparency > 0:
            ctx.SetTransparency(ais, vis.transparency, False)
        else:
            ctx.UnsetTransparency(ais, False)

    def set_ghosted_instances(self, ghosted_ids: set[UUID]) -> None:
        ctx = self._viewport.context
        newly_ghosted = ghosted_ids - self._ghosted_uids
        newly_restored = self._ghosted_uids - ghosted_ids

        for uid in newly_ghosted:
            ais = self._uuid_to_ais.get(uid)
            if ais is None:
                continue
            ais.ClearCustomAspects()
            ais.Attributes().SetFaceBoundaryDraw(False)
            ais.SetColor(self._GHOST_COLOR)
            ctx.Redisplay(ais, False)
            ctx.SetTransparency(ais, 0.85, False)

        for uid in newly_restored:
            self._restore_instance_appearance(uid)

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
                        return PickResult(
                            mode=pick_mode,
                            instance_id=self._focused_uid,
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

    def resolve_brep_edge_index(self, part: PartDefinition, boundary_edge_index: int) -> int | None:
        return None

    def get_boundary_polyline(self, part: PartDefinition, boundary_edge_index: int) -> list[Point3] | None:
        return None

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
        self._hover_hilighted.clear()
        self._ghosted_uids.clear()
        self._selected_uids.clear()
        self._viewport.cleanup()
