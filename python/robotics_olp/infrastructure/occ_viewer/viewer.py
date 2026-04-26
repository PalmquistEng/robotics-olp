"""AIS-backed viewer: displays OCC shapes via AIS_Shape or AIS_ColoredShape (per-face colors).

Provides the public API that MainController and its mixins expect.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from uuid import UUID

from OCC.Core.AIS import AIS_ColoredShape, AIS_Shape
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.gp import gp_Pnt

from robotics_olp.config.models import ViewerHighlightConfig, ViewerOriginAxesConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.poi import POIGeometryCache
from robotics_olp.domain.model.selection import PickResult, ViewMode
from robotics_olp.infrastructure.occ_viewer.scene_controller import OccSceneController
from robotics_olp.infrastructure.occ_viewer.vertex_marker import (
    replace_vertex_cross_shape,
    replace_vertex_screen_plane_cross_shape,
)
from robotics_olp.infrastructure.occ_viewer.viewer_ais_integration import OccViewerAisIntegrationMixin
from robotics_olp.infrastructure.occ_viewer.viewer_coordinate_system import OccViewerCoordinateSystemMixin
from robotics_olp.infrastructure.occ_viewer.viewer_highlight import OccViewerHighlightMixin
from robotics_olp.infrastructure.occ_viewer.viewer_lifecycle import OccViewerLifecycleMixin
from robotics_olp.infrastructure.occ_viewer.viewer_load import OccViewerLoadMixin
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_display import (
    OccViewerMeasurementDisplayMixin,
    _DimensionDisplay,
)
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_snap import OccViewerMeasurementSnapMixin
from robotics_olp.infrastructure.occ_viewer.viewer_picking import OccViewerPickingMixin
from robotics_olp.infrastructure.occ_viewer.viewer_poi import OccViewerPoiMixin
from robotics_olp.infrastructure.occ_viewer.viewer_screen_geometry import OccViewerScreenGeometryMixin
from robotics_olp.infrastructure.occ_viewer.viewer_section import OccViewerSectionMixin, _SectionEntry
from robotics_olp.infrastructure.occ_viewer.viewer_stubs import OccViewerStubsMixin
from robotics_olp.infrastructure.occ_viewer.viewer_visibility import OccViewerVisibilityMixin
from robotics_olp.infrastructure.occ_viewer.viewer_view import OccViewerViewMixin

if TYPE_CHECKING:
    from robotics_olp.infrastructure.occ_viewer.viewport_widget import OccViewport

log = logging.getLogger(__name__)


class OccViewer(
    OccViewerLoadMixin,
    OccViewerViewMixin,
    OccViewerPickingMixin,
    OccViewerHighlightMixin,
    OccViewerCoordinateSystemMixin,
    OccViewerVisibilityMixin,
    OccViewerSectionMixin,
    OccViewerStubsMixin,
    OccViewerMeasurementSnapMixin,
    OccViewerMeasurementDisplayMixin,
    OccViewerScreenGeometryMixin,
    OccViewerPoiMixin,
    OccViewerAisIntegrationMixin,
    OccViewerLifecycleMixin,
):
    """Python-side viewer backed by AIS (Open CASCADE)."""

    def __init__(
        self,
        viewport: OccViewport,
        highlight: ViewerHighlightConfig | None = None,
        scene_axes: ViewerOriginAxesConfig | None = None,
    ) -> None:
        self._viewport = viewport
        self._highlight = highlight if highlight is not None else ViewerHighlightConfig()
        self._scene_axes_config = scene_axes if scene_axes is not None else ViewerOriginAxesConfig()
        self._scene_csys_trihedron: object | None = None
        self._poi_cache = POIGeometryCache()
        self._assembly: Assembly | None = None

        self._uuid_to_ais: dict[UUID, AIS_Shape] = {}
        self._uuid_to_instance: dict[UUID, ComponentInstance] = {}
        self._wf_edge_overlays: dict[UUID, AIS_Shape] = {}

        self._hover_instance_wire_overlays: list[AIS_Shape] = []
        self._hover_vertex_overlay: AIS_Shape | None = None
        self._hover_subshape_overlay: AIS_Shape | AIS_ColoredShape | None = None
        self._hover_subshape_halo_overlay: AIS_Shape | None = None
        self._hover_face_boundary_overlay: AIS_Shape | None = None
        self._hover_face_shaded_overlay: AIS_Shape | None = None
        self._hover_vertex_tune: tuple[gp_Pnt, TopLoc_Location, float] | None = None
        self._selection_vertex_tune: tuple[gp_Pnt, TopLoc_Location, float] | None = None
        self._selection_vertex_ring_overlay: AIS_Shape | None = None
        self._ghosted_uids: set[UUID] = set()
        self._selected_uids: set[UUID] = set()
        self._focused_uid: UUID | None = None
        self._selection_overlay: AIS_Shape | None = None
        self._selection_face_boundary_overlay: AIS_Shape | None = None
        self._selection_topology_key: tuple[object, ...] | None = None
        self._selection_topology_pick: PickResult | None = None
        self._hover_applied_key: tuple[object, ...] | None = None
        self._inspection_active_uid: UUID | None = None
        self._face_map: TopTools_IndexedMapOfShape | None = None
        self._edge_map: TopTools_IndexedMapOfShape | None = None
        self._vertex_map: TopTools_IndexedMapOfShape | None = None
        self._measurement_shape_index_maps: dict[
            UUID,
            tuple[TopTools_IndexedMapOfShape, TopTools_IndexedMapOfShape, TopTools_IndexedMapOfShape],
        ] = {}

        self.scene_controller = OccSceneController(self)
        self._viewport.apply_viewer_highlight_config(self._highlight)

        self._ais_drives_hover = False
        self._ais_drives_selection = False
        self._global_topology_picking = False
        self._topology_hover_subshape_activation = False

        self._view_mode: ViewMode = ViewMode.SHADED
        self._isolation_visible_ids: set[UUID] | None = None
        self._manual_hidden_instance_ids: set[UUID] = set()
        self._wf_overlay_instance_ids: frozenset[UUID] = frozenset()

        self._measurement_displays: dict[UUID, _DimensionDisplay] = {}
        self._section_planes: dict[UUID, _SectionEntry] = {}

    @property
    def _height(self) -> int:
        """Viewport height in pixels (used by measurement mixin for Y-flip)."""
        return self._viewport.height()

    def _topology_overlay_line_width(self) -> float:
        """Line width (px) for focused face/edge selection overlays."""
        return max(2.0, float(self._highlight.highlight_line_thickness) * 0.85)

    def _topology_hover_overlay_line_width(self) -> float:
        """Line width (px) for topology hover; thinner than selection so it reads as preview."""
        h = self._highlight
        if h.topology_hover_line_thickness_px is not None:
            return max(1.0, float(h.topology_hover_line_thickness_px))
        return max(
            float(h.topology_hover_line_min_px),
            float(h.highlight_line_thickness) * float(h.topology_hover_line_scale),
        )

    def _topology_hover_boundary_line_width(self) -> float:
        """Line width (px) for the outer boundary wire around face hover (matches boundary scale)."""
        return max(1.0, float(self._highlight.highlight_boundary_thickness))

    def _world_mm_per_pixel_at(self, world: gp_Pnt) -> float:
        """Vertical model extent (mm) per viewport pixel at *world* (approx. constant screen size)."""
        view = self._viewport.view
        cam = view.Camera()
        eye = cam.Eye()
        d = cam.Direction()
        vx = float(world.X() - eye.X())
        vy = float(world.Y() - eye.Y())
        vz = float(world.Z() - eye.Z())
        dist = abs(vx * float(d.X()) + vy * float(d.Y()) + vz * float(d.Z()))
        if dist < 1e-9:
            dist = float(cam.Distance())
        vd = cam.ViewDimensions(dist)
        hpx = max(1, self._height)
        return float(vd.Y()) / float(hpx)

    def _vertex_half_arm_mm(self, world: gp_Pnt, arm_px: float) -> float:
        return max(0.05, float(arm_px) * self._world_mm_per_pixel_at(world))

    def _apply_pick_pixel_tolerance(self, *, topology: bool) -> None:
        """Widen AIS MoveTo/Select picking in topology mode so thin edges are easier to hit."""
        ctx = self._viewport.context
        h = self._highlight
        px = max(h.pick_radius_edge, h.pick_radius_vertex) if topology else h.pick_radius
        px = int(max(2, min(px, 48)))
        try:
            ctx.SetPixelTolerance(px)
        except (TypeError, RuntimeError, AttributeError):
            pass

    def clear_transient_topology_hover_for_pick(self) -> None:
        """Remove hover/snap AIS that sit above the model so ``MoveTo`` hits the part (measurement clicks)."""
        self._clear_hover_subshape_overlay()
        self._clear_hover_vertex_overlay()
        self.clear_snap()

    def sync_ais_pick_at(self, px: int, py: int) -> None:
        """Refresh AIS detection at pixel coordinates after the scene graph changed."""
        self._viewport.display.MoveTo(int(px), int(py))

    def refresh_vertex_marker_scale(self) -> None:
        """Rescale vertex / POI markers (view-plane + or part-axis cross) after camera moves."""
        ctx = self._viewport.context
        view = self._viewport.view
        touched = False

        def _refresh_pair(ais: object | None, tune: tuple | None) -> None:
            nonlocal touched
            if ais is None or tune is None:
                return
            try:
                p, loc, arm_px = tune
                world = p.Transformed(loc.Transformation())
                half = self._vertex_half_arm_mm(world, float(arm_px))
                if getattr(ais, "_robotics_screen_plane_cross", False):
                    replace_vertex_screen_plane_cross_shape(ais, p, half, loc, view)
                else:
                    replace_vertex_cross_shape(ais, p, half)
                ctx.Redisplay(ais, False)
                touched = True
            except Exception:
                log.debug("refresh_vertex_marker_scale failed", exc_info=True)

        for pair in (
            (self._hover_vertex_overlay, self._hover_vertex_tune),
            (self._selection_overlay, self._selection_vertex_tune),
        ):
            _refresh_pair(pair[0], pair[1])
        for ais, p, loc, arm_px in getattr(self, "_measurement_anchor_tunes", []) or []:
            _refresh_pair(ais, (p, loc, arm_px))
        for entry in getattr(self, "_measurement_displays", {}).values():
            for ais, p, loc, arm_px in entry.anchor_tunes:
                _refresh_pair(ais, (p, loc, arm_px))
        if getattr(self, "_measure_snap_hover_ais", None) is not None and getattr(
            self, "_measure_snap_hover_tune", None,
        ) is not None:
            _refresh_pair(self._measure_snap_hover_ais, self._measure_snap_hover_tune)
        for ais, p, loc, arm_px in getattr(self, "_measure_snap_point_tunes", []) or []:
            _refresh_pair(ais, (p, loc, arm_px))
        for ais, p, loc, arm_px in getattr(self, "_measure_snap_alt_tunes", []) or []:
            _refresh_pair(ais, (p, loc, arm_px))
        try:
            self.refresh_measurement_displays_scale()
        except Exception:
            log.debug("refresh_measurement_displays_scale failed", exc_info=True)
        self._scene_csys_refresh_scale()
        if touched:
            ctx.UpdateCurrentViewer()
