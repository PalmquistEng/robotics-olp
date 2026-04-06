"""Bgfx-backed viewer: replaces OffscreenPandaViewer for rendering.

Provides the same public API that MainController and its mixins expect.
Most methods are no-ops in this initial version; only load_assembly
actually does work (extracts mesh data and sends it to the C++ viewport).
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

if TYPE_CHECKING:
    from robotics_olp.core_types import Point3
    from robotics_olp.domain.model.material import Material
    from robotics_olp.domain.model.part import PartDefinition

log = logging.getLogger(__name__)


class BgfxViewer:
    """Drop-in replacement for OffscreenPandaViewer backed by the C++ bgfx viewport."""

    def __init__(self, width: int, height: int) -> None:
        self._width = width
        self._height = height
        self._poi_cache = POIGeometryCache()
        self._assembly: Assembly | None = None
        self._id_to_instance: dict[int, ComponentInstance] = {}
        self._uuid_to_render_id: dict[UUID, int] = {}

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
            olp_renderer.register_mesh(em.mesh_id, em.vertices, em.normals, em.indices)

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
        pass

    def set_view_preset(self, preset: ViewPreset) -> None:
        pass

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

    # -- Highlighting (driven by C++ viewport outline/tint) -----------------

    def set_hover_highlight(self, result: PickResult | None) -> None:
        pass  # C++ viewport handles hover highlight via GPU hover readback

    def set_selection_highlight(self, result: PickResult | None) -> None:
        pass  # C++ viewport handles selection highlight via outline shader

    def set_assembly_hover_instances(self, instance_ids: set[UUID] | None) -> None:
        pass

    # -- Visibility / isolation / inspection --------------------------------

    def update_visibility(self, instance_id: UUID, visible: bool) -> None:
        import olp_renderer

        render_id = self._instance_uuid_to_render_id(instance_id)
        if render_id is not None:
            olp_renderer.set_visibility(render_id, visible)

    def set_ghosted_instances(self, ghosted_ids: set[UUID]) -> None:
        pass

    def set_isolated_instances(self, visible_ids: set[UUID] | None) -> None:
        pass

    def set_inspection_mode(self, mode: InspectionMode, active_id: UUID | None) -> None:
        pass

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
