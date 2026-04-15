"""Camera, fit, and view-mode switching (shaded / shaded+edges / wireframe)."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from OCC.Core.AIS import AIS_ColoredShape, AIS_Shaded, AIS_Shape, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_SOLID
from OCC.Core.GeomAbs import GeomAbs_Shape
from OCC.Core.Graphic3d import Graphic3d_Camera, Graphic3d_TOSM_PBR
from OCC.Core.Prs3d import Prs3d_LineAspect
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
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

from robotics_olp.domain.model.selection import ViewMode, ViewPreset
from robotics_olp.infrastructure.occ_viewer.shape_display import seam_filtered_edge_compound
from robotics_olp.infrastructure.occ_viewer.viewer_constants import BLACK

log = logging.getLogger(__name__)


class OccViewerViewMixin:
    """Orbit/pan/zoom stubs, fit, projection, presets, and ``set_view_mode``."""

    def _wireframe_body_should_show(self, uid: UUID) -> bool:
        """Respect tree hide and isolate when showing wireframe bodies or edge overlays."""
        iso = self._isolation_visible_ids
        hidden = self._manual_hidden_instance_ids
        return (iso is None or uid in iso) and uid not in hidden

    def orbit(self, dx: float, dy: float) -> None:
        pass

    def pan(self, dx: float, dy: float) -> None:
        pass

    def zoom(self, factor: float) -> None:
        pass

    def fit_all(self) -> None:
        self._viewport.display.FitAll()
        self.refresh_vertex_marker_scale()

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
        self.refresh_vertex_marker_scale()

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
            self.refresh_vertex_marker_scale()

    def update_camera(self) -> None:
        pass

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
        iso = self._isolation_visible_ids
        hidden = self._manual_hidden_instance_ids
        for uid, ais_body in self._uuid_to_ais.items():
            ci = self._uuid_to_instance.get(uid)
            if ci is None:
                continue
            show = uid not in hidden and (iso is None or uid in iso)
            if show:
                try:
                    ctx.Display(ais_body, False)
                except Exception:
                    pass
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
            comp = seam_filtered_edge_compound(ci.part.occ_shape)
            if comp is None:
                log.debug(
                    "Wireframe overlay skipped for instance %s: no edges after seam/smooth filter.",
                    uid,
                )
                continue
            wais = AIS_Shape(comp)
            ctx.SetColor(wais, BLACK, False)
            ctx.SetLocation(wais, ctx.Location(ais_body))
            try:
                ctx.Deactivate(wais)
            except Exception:
                pass
            self._wf_edge_overlays[uid] = wais

    def _activate_custom_wireframe(self, ctx: Any) -> None:
        """Wireframe via filtered edge compounds; body solids are erased so only edges draw.

        Bodies stay registered with the context (Erase hides presentation) so instance
        picking and topology focus keep working on the original AIS_Shape handles.
        """
        self._ensure_wireframe_edge_overlays(ctx)
        for uid, ais_body in self._uuid_to_ais.items():
            ci = self._uuid_to_instance.get(uid)
            if ci is None:
                continue
            vis = ci.effective_visual()
            overlay = self._wf_edge_overlays.get(uid)
            show = self._wireframe_body_should_show(uid)
            if overlay is not None:
                if show:
                    try:
                        ctx.UnsetTransparency(ais_body, False)
                    except Exception:
                        pass
                    try:
                        ais_body.SetDisplayMode(AIS_Shaded)
                    except Exception:
                        pass
                    try:
                        ctx.Erase(ais_body, False)
                    except Exception:
                        pass
                    try:
                        ctx.Display(overlay, False)
                    except Exception:
                        pass
                    try:
                        overlay.SetDisplayMode(AIS_WireFrame)
                    except Exception:
                        pass
                    try:
                        ctx.Deactivate(overlay)
                    except Exception:
                        pass
                else:
                    try:
                        ctx.Erase(overlay, False)
                    except Exception:
                        pass
                    try:
                        ctx.Erase(ais_body, False)
                    except Exception:
                        pass
            else:
                if not show:
                    try:
                        ctx.Erase(ais_body, False)
                    except Exception:
                        pass
                    continue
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

    def _sync_wireframe_overlay_visibility(self) -> None:
        """After isolate/visibility/ghost, keep edge-only bodies erased when overlays are active."""
        if self._view_mode != ViewMode.WIREFRAME:
            return
        if not self._wf_overlay_instance_ids:
            return
        ctx = self._viewport.context
        self._ensure_wireframe_edge_overlays(ctx)
        for uid in self._wf_overlay_instance_ids:
            ais_body = self._uuid_to_ais.get(uid)
            overlay = self._wf_edge_overlays.get(uid)
            if ais_body is None or overlay is None:
                continue
            show = self._wireframe_body_should_show(uid)
            if show:
                try:
                    ctx.UnsetTransparency(ais_body, False)
                except Exception:
                    pass
                try:
                    ais_body.SetDisplayMode(AIS_Shaded)
                except Exception:
                    pass
                try:
                    ctx.Erase(ais_body, False)
                except Exception:
                    pass
                try:
                    ctx.Display(overlay, False)
                except Exception:
                    pass
                try:
                    overlay.SetDisplayMode(AIS_WireFrame)
                except Exception:
                    pass
                try:
                    ctx.Deactivate(overlay)
                except Exception:
                    pass
            else:
                try:
                    ctx.Erase(overlay, False)
                except Exception:
                    pass
                try:
                    ctx.Erase(ais_body, False)
                except Exception:
                    pass

    def set_view_mode(self, mode: ViewMode, *, from_load: bool = False) -> None:
        self._view_mode = mode
        ctx = self._viewport.context
        view = self._viewport.view
        drawer = ctx.DefaultDrawer()
        wf_line = Prs3d_LineAspect(BLACK, Aspect_TOL_SOLID, 1.5)

        if mode == ViewMode.SHADED:
            self._tear_down_custom_wireframe(ctx)
            self._wf_overlay_instance_ids = frozenset()
            view.SetComputedMode(False)
            ctx.SetDisplayMode(AIS_Shaded, True)
            view.SetShadingModel(Graphic3d_TOSM_PBR)
            drawer.SetFaceBoundaryDraw(False)
            self._apply_face_boundary_on_instances(False)
        elif mode == ViewMode.SHADED_WITH_EDGES:
            self._tear_down_custom_wireframe(ctx)
            self._wf_overlay_instance_ids = frozenset()
            view.SetComputedMode(False)
            ctx.SetDisplayMode(AIS_Shaded, True)
            view.SetShadingModel(Graphic3d_TOSM_PBR)
            drawer.SetFaceBoundaryDraw(True)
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
            self._wf_overlay_instance_ids = frozenset(self._wf_edge_overlays.keys())
        ctx.UpdateCurrentViewer()
