"""Bgfx-backed viewer for the C++ bgfx viewport.

Provides the public API that MainController and its mixins expect.
load_assembly extracts mesh data and sends it to the C++ viewport;
other methods delegate to olp_renderer or are stubs for future features.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from uuid import UUID

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.poi import POIGeometryCache, POIEntry
from robotics_olp.domain.model.selection import (
    InspectionMode,
    PickMode,
    PickResult,
    ViewMode,
    ViewPreset,
)
from robotics_olp.infrastructure.bgfx.mesh_extract import extract_scene
from robotics_olp.infrastructure.bgfx.scene_controller import SceneController

if TYPE_CHECKING:
    from robotics_olp.core_types import Point3
    from robotics_olp.domain.model.material import Material
    from robotics_olp.domain.model.part import PartDefinition

log = logging.getLogger(__name__)


class BgfxViewer:
    """Python-side viewer backed by the C++ bgfx viewport."""

    def __init__(self, width: int, height: int) -> None:
        self._width = width
        self._height = height
        self._poi_cache = POIGeometryCache()
        self._assembly: Assembly | None = None
        self._id_to_instance: dict[int, ComponentInstance] = {}
        self._uuid_to_render_id: dict[UUID, int] = {}
        self.scene_controller = SceneController(self)

        # When True, C++ already owns the hover/selection state (viewport
        # click / GPU readback originated the event).  Python-side methods
        # that would push the same state back to C++ become no-ops.
        self._cpp_drives_hover = False
        self._cpp_drives_selection = False

    # -- Assembly loading (the critical path) ------------------------------

    def load_assembly(self, assembly: Assembly) -> None:
        import olp_renderer

        self._assembly = assembly
        self._id_to_instance.clear()
        self._uuid_to_render_id.clear()

        scene = extract_scene(assembly)
        if not scene.instances:
            log.warning("Assembly produced no renderable instances")
            return

        log.info(
            "Uploading scene: %d shared meshes, %d instances",
            len(scene.meshes),
            len(scene.instances),
        )

        olp_renderer.begin_scene()

        for em in scene.meshes:
            olp_renderer.register_mesh(
                em.mesh_id, em.vertices, em.normals, em.indices, em.edge_vertices,
            )

        for inst in scene.instances:
            olp_renderer.add_instance(inst.instance_id, inst.mesh_id, inst.transform)
            ci = self._find_instance(assembly, inst.component_id)
            if ci is not None:
                self._id_to_instance[inst.instance_id] = ci
                self._uuid_to_render_id[ci.id] = inst.instance_id

        olp_renderer.end_scene()
        olp_renderer.fit_all()

    @staticmethod
    def _find_instance(
        root: Assembly | ComponentInstance, target_id: UUID
    ) -> ComponentInstance | None:
        """Walk tree to find an instance by UUID."""
        if isinstance(root, ComponentInstance):
            return root if root.id == target_id else None
        for child in root.nodes:
            result = BgfxViewer._find_instance(child, target_id)
            if result is not None:
                return result
        return None

    # -- Camera / view (handled by C++ viewport natively) ------------------

    def orbit(self, dx: float, dy: float) -> None:
        pass

    def pan(self, dx: float, dy: float) -> None:
        pass

    def zoom(self, factor: float) -> None:
        pass

    def fit_all(self) -> None:
        import olp_renderer

        olp_renderer.fit_all()

    def fit_to_selection(self, instance_ids: set[UUID]) -> None:
        pass

    def set_orthographic(self, enabled: bool) -> None:
        import olp_renderer

        olp_renderer.set_projection(enabled)

    def set_view_preset(self, preset: ViewPreset) -> None:
        import olp_renderer

        _PRESET_MAP = {
            ViewPreset.FRONT: 1,
            ViewPreset.BACK: 2,
            ViewPreset.RIGHT: 3,
            ViewPreset.LEFT: 4,
            ViewPreset.TOP: 5,
            ViewPreset.BOTTOM: 6,
            ViewPreset.ISOMETRIC: 7,
        }
        code = _PRESET_MAP.get(preset)
        if code is not None:
            olp_renderer.set_view_preset(code)

    def update_camera(self) -> None:
        pass

    # -- Rendering / frame -------------------------------------------------

    def get_qimage(self) -> None:
        return None

    def resize_offscreen(self, width: int, height: int) -> None:
        self._width = width
        self._height = height

    def set_view_mode(self, mode: ViewMode) -> None:
        pass

    # -- Picking (GPU ID-buffer readback) ------------------------------------

    def _render_id_to_pick(self, render_id: int, mode: PickMode) -> PickResult | None:
        """Translate a C++ render ID into a domain PickResult, or None if background."""
        if render_id <= 0:
            return None
        ci = self._id_to_instance.get(render_id)
        if ci is None:
            return None
        return PickResult(mode=mode, instance_id=ci.id)

    def pick(self, x: int, y: int, mode: PickMode) -> PickResult | None:
        import olp_renderer

        render_id = olp_renderer.get_hovered_id()
        return self._render_id_to_pick(render_id, mode)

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

    # -- Highlighting -------------------------------------------------------
    #
    # When _cpp_drives_hover/_cpp_drives_selection are True the call
    # originated from a C++ callback (viewport click / GPU readback) and
    # the C++ viewport already has the correct state — pushing it back
    # would be redundant or harmful.  When False the call originates from
    # Python (tree click/hover) and we must push to C++.
    #
    # Note: SelectionMixin calls set_selection_highlight(None) for all
    # instance-mode picks.  The actual selection payload is intercepted
    # at the _execute_action level in MainController instead.

    def set_hover_highlight(self, result: PickResult | None) -> None:
        if self._cpp_drives_hover:
            return
        import olp_renderer

        if result is None:
            olp_renderer.set_hovered_id(-1)
        else:
            rid = self._instance_uuid_to_render_id(result.instance_id)
            olp_renderer.set_hovered_id(rid if rid is not None else -1)

    def set_selection_highlight(self, result: PickResult | None) -> None:
        # Selection push is handled by MainController._execute_action
        # which has access to the original payload before the mixin
        # strips it to None for instance-mode picks.
        pass

    def set_assembly_hover_instances(self, instance_ids: set[UUID] | None) -> None:
        pass  # single-instance hover only; C++ doesn't support multi-hover yet

    # -- Visibility / isolation / inspection --------------------------------

    def update_visibility(self, instance_id: UUID, visible: bool) -> None:
        import olp_renderer

        render_id = self._instance_uuid_to_render_id(instance_id)
        if render_id is not None:
            olp_renderer.set_visibility(render_id, visible)

    def set_ghosted_instances(self, ghosted_ids: set[UUID]) -> None:
        pass  # ghost rendering available in C++ but disabled for now

    def set_isolated_instances(self, visible_ids: set[UUID] | None) -> None:
        """Show only visible_ids (None = show all)."""
        import olp_renderer

        if visible_ids is None:
            for rid in self._id_to_instance:
                olp_renderer.set_visibility(rid, True)
        else:
            for rid, ci in self._id_to_instance.items():
                olp_renderer.set_visibility(rid, ci.id in visible_ids)

    def set_inspection_mode(self, mode: InspectionMode, active_id: UUID | None) -> None:
        pass  # transparency not yet implemented in bgfx

    def set_user_transparency(self, instance_id: UUID, alpha: float | None) -> None:
        pass

    # -- Materials (not yet implemented) -----------------------------------

    def apply_material_pbr(self, instance_id: UUID, material: Material | None) -> None:
        pass

    # -- Measurement / snap (not yet implemented) --------------------------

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

    # -- Edge / boundary resolution (not yet implemented) ------------------

    def resolve_brep_edge_index(self, part: PartDefinition, boundary_edge_index: int) -> int | None:
        return None

    def get_boundary_polyline(self, part: PartDefinition, boundary_edge_index: int) -> list[Point3] | None:
        return None

    def project_world_to_screen(self, world_pos: Point3) -> tuple[float, float] | None:
        return None

    # -- POI cache ---------------------------------------------------------

    def get_poi_cache(self) -> POIGeometryCache:
        return self._poi_cache

    def get_pois_for_instance(self, instance_id: UUID) -> list[POIEntry]:
        return []

    # -- Internal ----------------------------------------------------------

    def _instance_uuid_to_render_id(self, uuid: UUID) -> int | None:
        return self._uuid_to_render_id.get(uuid)

    # -- Lifecycle ---------------------------------------------------------

    def shutdown(self) -> None:
        import olp_renderer

        olp_renderer.shutdown()
