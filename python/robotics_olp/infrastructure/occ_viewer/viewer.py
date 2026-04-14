"""AIS-backed viewer: displays OCC shapes directly via AIS_Shape.

Provides the public API that MainController and its mixins expect.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from uuid import UUID

import numpy as np
from OCC.Core.AIS import AIS_Shape, AIS_Shaded, AIS_WireFrame
from OCC.Core.Graphic3d import Graphic3d_Camera
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.TopLoc import TopLoc_Location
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
    from robotics_olp.core_types import Point3
    from robotics_olp.domain.model.material import Material
    from robotics_olp.domain.model.part import PartDefinition
    from robotics_olp.infrastructure.occ_viewer.viewport_widget import OccViewport

log = logging.getLogger(__name__)


def _rgba_to_quantity_color(rgba: tuple[float, ...]) -> Quantity_Color:
    r, g, b = rgba[0], rgba[1], rgba[2]
    return Quantity_Color(r, g, b, Quantity_TOC_RGB)


def _np_4x4_to_gp_trsf(mat: np.ndarray) -> gp_Trsf:
    """Convert a column-vector 4x4 numpy matrix to gp_Trsf."""
    trsf = gp_Trsf()
    trsf.SetValues(
        mat[0, 0], mat[0, 1], mat[0, 2], mat[0, 3],
        mat[1, 0], mat[1, 1], mat[1, 2], mat[1, 3],
        mat[2, 0], mat[2, 1], mat[2, 2], mat[2, 3],
    )
    return trsf


class OccViewer:
    """Python-side viewer backed by AIS (Open CASCADE)."""

    def __init__(self, viewport: OccViewport) -> None:
        self._viewport = viewport
        self._poi_cache = POIGeometryCache()
        self._assembly: Assembly | None = None

        self._uuid_to_ais: dict[UUID, AIS_Shape] = {}
        self._uuid_to_instance: dict[UUID, ComponentInstance] = {}

        self._hover_hilighted: list[AIS_Shape] = []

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

        instance_count = 0

        def _walk(node: Assembly | ComponentInstance, parent_xform: np.ndarray) -> None:
            nonlocal instance_count
            if isinstance(node, ComponentInstance):
                world = parent_xform @ node.transform
                shape = node.part.occ_shape
                if shape is None:
                    return

                ais = AIS_Shape(shape)

                color = node.effective_visual().color
                ctx.SetColor(ais, _rgba_to_quantity_color(color), False)
                transparency = node.effective_visual().transparency
                if transparency > 0:
                    ctx.SetTransparency(ais, transparency, False)

                trsf = _np_4x4_to_gp_trsf(world)
                loc = TopLoc_Location(trsf)
                ctx.SetLocation(ais, loc)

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
        saved = [uid for uid, ais in self._uuid_to_ais.items() if ctx.IsSelected(ais)]
        ctx.ClearSelected(False)
        for uid in instance_ids:
            ais = self._uuid_to_ais.get(uid)
            if ais is not None:
                ctx.AddOrRemoveSelected(ais, False)
        ctx.FitSelected(self._viewport.view, 0.05, True)
        ctx.ClearSelected(False)
        for uid in saved:
            ais = self._uuid_to_ais.get(uid)
            if ais is not None:
                ctx.AddOrRemoveSelected(ais, False)
        ctx.UpdateCurrentViewer()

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
        if mode == ViewMode.SHADED:
            view.SetComputedMode(False)
            ctx.SetDisplayMode(AIS_Shaded, True)
            drawer = ctx.DefaultDrawer()
            drawer.SetFaceBoundaryDraw(False)
        elif mode == ViewMode.SHADED_WITH_EDGES:
            view.SetComputedMode(False)
            ctx.SetDisplayMode(AIS_Shaded, True)
            drawer = ctx.DefaultDrawer()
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
        uid = self._find_detected_uuid()
        if uid is not None:
            return PickResult(mode=mode, instance_id=uid)
        return None

    def pick_topology_priority(self, x: int, y: int, cancelled: Any = None) -> PickResult | None:
        return self.pick(x, y, PickMode.INSTANCE)

    def pick_hover_topology(
        self,
        x: int,
        y: int,
        face_result: PickResult | None = None,
        cancelled: Any = None,
    ) -> PickResult | None:
        return self.pick(x, y, PickMode.INSTANCE) or face_result

    def pick_all(self, x: int, y: int, **kwargs: Any) -> list[PickResult]:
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
        pass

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

    def set_ghosted_instances(self, ghosted_ids: set[UUID]) -> None:
        ctx = self._viewport.context
        for uid, ais in self._uuid_to_ais.items():
            if uid in ghosted_ids:
                ctx.SetTransparency(ais, 0.85, False)
            else:
                ci = self._uuid_to_instance.get(uid)
                orig_t = ci.effective_visual().transparency if ci else 0.0
                ctx.SetTransparency(ais, orig_t, False)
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
        elif mode == InspectionMode.OFF:
            ctx = self._viewport.context
            for uid, ais in self._uuid_to_ais.items():
                ci = self._uuid_to_instance.get(uid)
                orig_t = ci.effective_visual().transparency if ci else 0.0
                ctx.SetTransparency(ais, orig_t, False)
            ctx.UpdateCurrentViewer()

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
        ctx = self._viewport.context
        ctx.ClearSelected(False)
        for uid in uuids:
            ais = self._uuid_to_ais.get(uid)
            if ais is not None:
                ctx.AddOrRemoveSelected(ais, False)
        ctx.UpdateCurrentViewer()

    def _clear_ais_selection(self) -> None:
        ctx = self._viewport.context
        ctx.ClearSelected(True)

    def find_selected_uuids(self) -> list[UUID]:
        """Return UUIDs of all currently AIS-selected objects."""
        ctx = self._viewport.context
        return [uid for uid, ais in self._uuid_to_ais.items() if ctx.IsSelected(ais)]

    def find_detected_uuid(self) -> UUID | None:
        """Return UUID of the currently AIS-detected (hovered) object."""
        return self._find_detected_uuid()

    # -- Lifecycle -----------------------------------------------------------

    def shutdown(self) -> None:
        pass
