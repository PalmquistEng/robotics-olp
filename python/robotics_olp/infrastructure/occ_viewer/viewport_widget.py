"""Qt widget embedding an Open CASCADE AIS 3D viewport.

Uses pythonocc's Viewer3d (wrapping V3d_Viewer / V3d_View /
AIS_InteractiveContext) and maps it to a native QWidget window handle.

Mouse interaction:
  - Left drag: orbit
  - Middle drag: pan
  - Right drag: dynamic zoom
  - Scroll wheel: zoom
  - Left click: select
  - Right click: context menu
  - Mouse move (no buttons): AIS hover detection
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

from OCC.Core.AIS import AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOHM_COLOR, Aspect_TOL_SOLID
from OCC.Core.GeomAbs import GeomAbs_Shape
from OCC.Core.Graphic3d import (
    Graphic3d_RM_RASTERIZATION,
    Graphic3d_RTM_BLEND_OIT,
    Graphic3d_TOSM_PBR,
    Graphic3d_ToneMappingMethod_Disabled,
)
from OCC.Core.Prs3d import (
    Prs3d_IsoAspect,
    Prs3d_TypeOfHighlight_Dynamic,
    Prs3d_TypeOfHighlight_LocalDynamic,
    Prs3d_TypeOfHighlight_LocalSelected,
    Prs3d_TypeOfHighlight_Selected,
)
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_sRGB
from OCC.Core.V3d import V3d_AmbientLight, V3d_DirectionalLight
from OCC.Core.gp import gp_Dir
from OCC.Display.OCCViewer import Viewer3d
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QWidget

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerHighlightConfig

_CLICK_DRAG_THRESHOLD = 4


class OccViewport(QWidget):
    """Qt widget hosting an AIS interactive 3D view.

    Signals match the interface expected by MainController.
    """

    pick_requested = Signal(int, int)
    hover_requested = Signal(int, int)
    hover_cleared = Signal()
    selection_changed = Signal(list)
    right_click_requested = Signal(int, int)
    # Emitted on every section-gizmo move *and* release so the
    # controller can refresh the section panel offset spinner in
    # real time as the user drags. Driving offset_mm from the gizmo
    # is identical to driving it from the spinner — both the
    # numeric and graphical readouts must stay in sync mid-drag.
    section_gizmo_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._display = Viewer3d()
        self._inited = False

        self._drag_start_x = 0
        self._drag_start_y = 0
        self._hover_last_px = 0
        self._hover_last_py = 0
        self._hover_last_valid = False
        # True between gizmo-press and gizmo-release: routes mouse
        # moves to the section gizmo instead of orbit, and suppresses
        # the would-be selection click on release.
        self._gizmo_dragging = False

        self._viewer_ref = None
        self._scene_controller = None
        self._highlight_for_ais: ViewerHighlightConfig | None = None

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        self.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAutoFillBackground(False)
        self.setMinimumSize(400, 300)

    def cleanup(self) -> None:
        """Release OCC resources in the correct order to avoid segfault on exit."""
        if not self._inited:
            return
        self._inited = False
        try:
            self._display.Context.RemoveAll(False)
        except Exception:
            pass

    # -- Lazy initialisation (needs a valid winId) -------------------------

    def _ensure_init(self) -> None:
        if self._inited:
            return
        self._display.Create(
            window_handle=int(self.winId()),
            parent=self,
        )
        self._display.SetModeShaded()
        self._display.set_bg_gradient_color(
            [230, 232, 235], [160, 165, 172],
        )
        self._display.display_triedron()

        self._configure_rendering()
        self._configure_drawer()
        self._configure_highlight_styles()
        self._configure_ais_picking_only()
        self._inited = True

    def _configure_drawer(self) -> None:
        """Configure default drawer: edges, tessellation quality, suppress isolines."""
        black = Quantity_Color(0.0, 0.0, 0.0, Quantity_TOC_sRGB)
        drawer = self._display.Context.DefaultDrawer()

        drawer.SetDeviationCoefficient(0.0005)
        drawer.SetDeviationAngle(math.radians(12.0))
        drawer.SetMaximalChordialDeviation(0.01)

        drawer.SetFaceBoundaryDraw(True)
        drawer.SetupOwnFaceBoundaryAspect()
        fba = drawer.FaceBoundaryAspect()
        fba.SetColor(black)
        fba.SetWidth(2.0)
        drawer.SetFaceBoundaryUpperContinuity(GeomAbs_Shape.GeomAbs_G1)

        no_iso = Prs3d_IsoAspect(black, Aspect_TOL_SOLID, 1.0, 0)
        drawer.SetUIsoAspect(no_iso)
        drawer.SetVIsoAspect(Prs3d_IsoAspect(black, Aspect_TOL_SOLID, 1.0, 0))
        drawer.SetIsoOnPlane(False)
        drawer.SetIsoOnTriangulation(False)

    def _configure_ais_picking_only(self) -> None:
        """Turn off AIS MoveTo auto-draw; hover/selection are driven by our overlays."""
        ctx = self._display.Context
        try:
            ctx.SetAutomaticHilight(False)
        except (AttributeError, TypeError, RuntimeError):
            pass

    def _configure_highlight_styles(self) -> None:
        """Cool-grey AIS preselection wire; selection style kept visually minimal.

        Hover RGB matches ``ViewerHighlightConfig.hover_line`` when the viewer
        has registered config via ``apply_viewer_highlight_config``.
        """
        from robotics_olp.infrastructure.occ_viewer.shape_display import rgba_to_quantity_color

        ctx = self._display.Context
        if self._highlight_for_ais is not None:
            hover_color = rgba_to_quantity_color(self._highlight_for_ais.hover_line)
        else:
            hover_color = Quantity_Color(0.72, 0.74, 0.78, Quantity_TOC_sRGB)

        for hl_type in (
            Prs3d_TypeOfHighlight_Dynamic,
            Prs3d_TypeOfHighlight_LocalDynamic,
        ):
            style = ctx.HighlightStyle(hl_type)
            style.SetMethod(Aspect_TOHM_COLOR)
            style.SetDisplayMode(AIS_WireFrame)
            style.SetColor(hover_color)
            no_iso = Prs3d_IsoAspect(hover_color, Aspect_TOL_SOLID, 1.0, 0)
            style.SetUIsoAspect(no_iso)
            style.SetVIsoAspect(Prs3d_IsoAspect(hover_color, Aspect_TOL_SOLID, 1.0, 0))
            style.SetIsoOnPlane(False)
            style.SetIsoOnTriangulation(False)
            style.SetFaceBoundaryUpperContinuity(GeomAbs_Shape.GeomAbs_G1)

        for hl_type in (
            Prs3d_TypeOfHighlight_Selected,
            Prs3d_TypeOfHighlight_LocalSelected,
        ):
            style = ctx.HighlightStyle(hl_type)
            style.SetMethod(Aspect_TOHM_COLOR)
            style.SetColor(hover_color)
            style.SetTransparency(1.0)
            style.SetDisplayMode(-1)
            style.SetFaceBoundaryUpperContinuity(GeomAbs_Shape.GeomAbs_G1)

    def _configure_rendering(self) -> None:
        """Set up high-quality rendering: PBR shading, MSAA, lighting."""
        view = self._display.View
        viewer = self._display.Viewer

        view.SetShadingModel(Graphic3d_TOSM_PBR)

        params = view.ChangeRenderingParams()
        params.NbMsaaSamples = 8
        params.Method = Graphic3d_RM_RASTERIZATION
        params.IsAntialiasingEnabled = True
        params.IsShadowEnabled = True
        params.ShadowMapResolution = 2048
        params.ShadowMapBias = 0.005
        params.ToEnableDepthPrepass = True
        params.ToEnableAlphaToCoverage = True
        params.TransparencyMethod = Graphic3d_RTM_BLEND_OIT
        params.OitDepthFactor = 0.0
        params.ToneMappingMethod = Graphic3d_ToneMappingMethod_Disabled
        params.RenderResolutionScale = 1.0

        to_remove = []
        viewer.InitDefinedLights()
        while viewer.MoreDefinedLights():
            to_remove.append(viewer.DefinedLight())
            viewer.NextDefinedLights()
        for light in to_remove:
            viewer.DelLight(light)

        key_light = V3d_DirectionalLight(
            gp_Dir(0.5, -1.0, -0.7),
            Quantity_Color(1.0, 0.98, 0.95, Quantity_TOC_sRGB),
        )
        key_light.SetIntensity(2.5)
        key_light.SetEnabled(True)
        viewer.AddLight(key_light)

        fill_light = V3d_DirectionalLight(
            gp_Dir(-0.8, 0.4, 0.5),
            Quantity_Color(0.88, 0.92, 1.0, Quantity_TOC_sRGB),
        )
        fill_light.SetIntensity(1.0)
        fill_light.SetEnabled(True)
        viewer.AddLight(fill_light)

        rim_light = V3d_DirectionalLight(
            gp_Dir(0.0, 1.0, -0.3),
            Quantity_Color(1.0, 1.0, 1.0, Quantity_TOC_sRGB),
        )
        rim_light.SetIntensity(0.5)
        rim_light.SetEnabled(True)
        viewer.AddLight(rim_light)

        ambient = V3d_AmbientLight(Quantity_Color(1.0, 1.0, 1.0, Quantity_TOC_sRGB))
        ambient.SetIntensity(0.25)
        ambient.SetEnabled(True)
        viewer.AddLight(ambient)

        viewer.SetLightOn()

    # -- Public accessors --------------------------------------------------

    @property
    def display(self) -> Viewer3d:
        self._ensure_init()
        return self._display

    @property
    def context(self):
        """AIS_InteractiveContext."""
        self._ensure_init()
        return self._display.Context

    @property
    def view(self):
        """V3d_View."""
        self._ensure_init()
        return self._display.View

    @property
    def viewer(self):
        """V3d_Viewer."""
        self._ensure_init()
        return self._display.Viewer

    # -- Viewer binding ----------------------------------------------------

    def apply_viewer_highlight_config(self, highlight: ViewerHighlightConfig) -> None:
        """Keep AIS MoveTo / dynamic highlight color in sync with app highlight config."""
        self._highlight_for_ais = highlight
        if self._inited:
            self._configure_highlight_styles()

    def set_viewer(self, viewer: object) -> None:
        from robotics_olp.infrastructure.occ_viewer.viewer import OccViewer

        if isinstance(viewer, OccViewer):
            self._viewer_ref = viewer
            self._scene_controller = viewer.scene_controller
            _ = self.context

    def _notify_view_changed(self) -> None:
        if not self._inited:
            return
        vr = self._viewer_ref
        if vr is not None:
            try:
                vr.refresh_vertex_marker_scale()
            except Exception:
                log.debug("refresh_vertex_marker_scale failed", exc_info=True)

    # -- Qt event overrides ------------------------------------------------

    def paintEngine(self):  # noqa: N802
        return None

    def paintEvent(self, event) -> None:  # noqa: N802
        self._ensure_init()
        self._display.Context.UpdateCurrentViewer()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._inited:
            self._display.View.MustBeResized()
            self._notify_view_changed()

    def focusInEvent(self, event) -> None:  # noqa: N802
        if self._inited:
            self._display.Repaint()

    def focusOutEvent(self, event) -> None:  # noqa: N802
        if self._inited:
            self._display.Repaint()
        # If focus is lost mid-drag (e.g. user clicks another panel),
        # tear the drag down so the next click here doesn't keep
        # treating moves as a continued drag.
        self._cancel_section_gizmo_drag()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        super().keyPressEvent(event)
        if event.key() == Qt.Key.Key_Escape and self._gizmo_dragging:
            self._cancel_section_gizmo_drag()
            return
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._repeat_last_hover_if_valid()

    def _cancel_section_gizmo_drag(self) -> None:
        """Tear down a pending gizmo drag without committing a rebuild."""
        if not self._gizmo_dragging:
            return
        self._gizmo_dragging = False
        viewer = self._viewer_ref
        if viewer is not None:
            cancel_fn = getattr(viewer, "section_gizmo_cancel", None)
            if cancel_fn is not None:
                try:
                    cancel_fn()
                except (AttributeError, TypeError, RuntimeError):
                    log.debug("section_gizmo_cancel failed", exc_info=True)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        super().keyReleaseEvent(event)
        if event.key() == Qt.Key.Key_Shift:
            self._repeat_last_hover_if_valid()

    def _repeat_last_hover_if_valid(self) -> None:
        """Re-run hover after modifier change (e.g. measurement SHIFT POI override) without mouse motion."""
        if not self._inited or not self._hover_last_valid:
            return
        self._display.MoveTo(self._hover_last_px, self._hover_last_py)
        self.hover_requested.emit(self._hover_last_px, self._hover_last_py)

    # -- Mouse interaction -------------------------------------------------

    def wheelEvent(self, event) -> None:  # noqa: N802
        self._ensure_init()
        delta = event.angleDelta().y()
        zoom_factor = 1.12 if delta > 0 else 1.0 / 1.12
        self._display.ZoomFactor(zoom_factor)
        self._notify_view_changed()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.setFocus()
        self._ensure_init()
        pos = event.pos()
        self._drag_start_x = pos.x()
        self._drag_start_y = pos.y()
        # Section gizmo wins over orbit on left-button hits. We
        # check before ``StartRotation`` so the camera stays put
        # while the user drags a handle. Anything else (right-drag
        # zoom, middle-drag pan, etc.) keeps its existing behaviour.
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._try_start_section_gizmo_drag(pos.x(), pos.y())
        ):
            return
        self._display.StartRotation(self._drag_start_x, self._drag_start_y)

    def _try_start_section_gizmo_drag(self, px: int, py: int) -> bool:
        """Hand the press to the section mixin if a gizmo handle is hit."""
        viewer = self._viewer_ref
        if viewer is None:
            return False
        press_fn = getattr(viewer, "section_gizmo_press", None)
        if press_fn is None:
            return False
        try:
            started = bool(press_fn(int(px), int(py)))
        except (AttributeError, TypeError, RuntimeError):
            log.debug("section_gizmo_press failed", exc_info=True)
            return False
        self._gizmo_dragging = started
        return started

    def _is_click(self, pos) -> bool:
        """True when the release position is close enough to the press position."""
        dx = abs(pos.x() - self._drag_start_x)
        dy = abs(pos.y() - self._drag_start_y)
        return dx <= _CLICK_DRAG_THRESHOLD and dy <= _CLICK_DRAG_THRESHOLD

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._ensure_init()
        pos = event.pos()
        btn = event.button()
        px, py = pos.x(), pos.y()

        if self._gizmo_dragging and btn == Qt.MouseButton.LeftButton:
            self._gizmo_dragging = False
            viewer = self._viewer_ref
            if viewer is not None:
                release_fn = getattr(viewer, "section_gizmo_release", None)
                if release_fn is not None:
                    try:
                        release_fn(int(px), int(py))
                    except (AttributeError, TypeError, RuntimeError):
                        log.debug("section_gizmo_release failed", exc_info=True)
            self.section_gizmo_changed.emit()
            return

        if btn == Qt.MouseButton.LeftButton and self._is_click(pos):
            self._display.MoveTo(px, py)
            self._emit_selection(px, py)
        elif btn == Qt.MouseButton.RightButton and self._is_click(pos):
            self._display.MoveTo(px, py)
            self.right_click_requested.emit(px, py)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self._ensure_init()
        pos = event.pos()
        buttons = event.buttons()

        if self._gizmo_dragging and buttons == Qt.MouseButton.LeftButton:
            viewer = self._viewer_ref
            if viewer is not None:
                drag_fn = getattr(viewer, "section_gizmo_drag", None)
                if drag_fn is not None:
                    try:
                        drag_fn(int(pos.x()), int(pos.y()))
                    except (AttributeError, TypeError, RuntimeError):
                        log.debug("section_gizmo_drag failed", exc_info=True)
            self.section_gizmo_changed.emit()
            self._notify_view_changed()
            return

        if buttons == Qt.MouseButton.LeftButton:
            self._display.Rotation(pos.x(), pos.y())
            self._notify_view_changed()
        elif buttons == Qt.MouseButton.MiddleButton:
            dx = pos.x() - self._drag_start_x
            dy = pos.y() - self._drag_start_y
            self._drag_start_x = pos.x()
            self._drag_start_y = pos.y()
            self._display.Pan(dx, -dy)
            self._notify_view_changed()
        elif buttons == Qt.MouseButton.RightButton:
            self._display.DynamicZoom(
                abs(self._drag_start_x),
                abs(self._drag_start_y),
                abs(pos.x()),
                abs(pos.y()),
            )
            self._drag_start_x = pos.x()
            self._drag_start_y = pos.y()
            self._notify_view_changed()
        else:
            px, py = pos.x(), pos.y()
            self._display.MoveTo(px, py)
            self._emit_hover(px, py)

    # -- Selection / hover emission ----------------------------------------

    def _emit_selection(self, px: int, py: int) -> None:
        """Translate AIS detection (click) into domain selection signals."""
        sc = self._scene_controller
        viewer = self._viewer_ref
        if sc is None:
            return

        if viewer is not None and viewer._focused_uid is not None:
            result = viewer._resolve_detected_subshape()
            clicked_uid = result.instance_id if result is not None else None
        else:
            clicked_uid = sc.read_detected_uuid()
        selected_uuids = [clicked_uid] if clicked_uid is not None else []

        if viewer is not None:
            viewer._ais_drives_selection = True
        try:
            sc.on_selection_changed(selected_uuids)
            self.selection_changed.emit(selected_uuids)
            self.pick_requested.emit(px, py)
        finally:
            if viewer is not None:
                viewer._ais_drives_selection = False

    def _emit_hover(self, px: int, py: int) -> None:
        """Translate AIS detection (hover) into domain signals."""
        sc = self._scene_controller
        viewer = self._viewer_ref
        if sc is None:
            return

        if viewer is not None and viewer._focused_uid is not None:
            result = viewer._resolve_detected_subshape()
            uid = result.instance_id if result is not None else None
        else:
            uid = sc.read_detected_uuid()

        if viewer is not None:
            viewer._ais_drives_hover = True
        try:
            sc.on_hover_changed(uid)
        finally:
            if viewer is not None:
                viewer._ais_drives_hover = False
        # Emit after the flag is cleared: synchronous slots call set_hover_highlight, which
        # early-outs while _ais_drives_hover is True (would skip vertex wire overlay).
        self._hover_last_px = px
        self._hover_last_py = py
        if uid is not None:
            self._hover_last_valid = True
            self.hover_requested.emit(px, py)
        else:
            self._hover_last_valid = False
            self.hover_cleared.emit()

    # -- Compatibility stubs -----------------------------------------------

    def set_image(self, image: object) -> None:
        pass

    def apply_pending_resize(self) -> None:
        pass

    @property
    def is_navigating(self) -> bool:
        return False

    def _pixel_size(self) -> tuple[int, int]:
        dpr = self.devicePixelRatioF()
        return int(self.width() * dpr), int(self.height() * dpr)
