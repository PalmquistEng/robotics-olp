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
import sys

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QWidget

from OCC.Core.AIS import AIS_Shape
from OCC.Display.OCCViewer import Viewer3d

log = logging.getLogger(__name__)


class OccViewport(QWidget):
    """Qt widget hosting an AIS interactive 3D view.

    Signals match the interface expected by MainController.
    """

    pick_requested = Signal(int, int)
    hover_requested = Signal(int, int)
    hover_cleared = Signal()
    selection_changed = Signal(list)
    right_click_requested = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._display = Viewer3d()
        self._inited = False

        self._drag_start_x = 0
        self._drag_start_y = 0

        self._viewer_ref = None
        self._scene_controller = None

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        self.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAutoFillBackground(False)
        self.setMinimumSize(400, 300)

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
            [206, 215, 222], [128, 128, 128],
        )
        self._display.display_triedron()
        self._display.EnableAntiAliasing()
        self._display.View.SetShadingModel(
            __import__("OCC.Core.Graphic3d", fromlist=["Graphic3d_TOSM_FRAGMENT"]).Graphic3d_TOSM_FRAGMENT,
        )
        drawer = self._display.Context.DefaultDrawer()
        drawer.SetFaceBoundaryDraw(True)
        self._inited = True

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

    def set_viewer(self, viewer: object) -> None:
        from robotics_olp.infrastructure.occ_viewer.viewer import OccViewer

        if isinstance(viewer, OccViewer):
            self._viewer_ref = viewer
            self._scene_controller = viewer.scene_controller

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

    def focusInEvent(self, event) -> None:  # noqa: N802
        if self._inited:
            self._display.Repaint()

    def focusOutEvent(self, event) -> None:  # noqa: N802
        if self._inited:
            self._display.Repaint()

    # -- Mouse interaction -------------------------------------------------

    def wheelEvent(self, event) -> None:  # noqa: N802
        self._ensure_init()
        delta = event.angleDelta().y()
        zoom_factor = 2.0 if delta > 0 else 0.5
        self._display.ZoomFactor(zoom_factor)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.setFocus()
        self._ensure_init()
        pos = event.pos()
        self._drag_start_x = pos.x()
        self._drag_start_y = pos.y()
        self._display.StartRotation(self._drag_start_x, self._drag_start_y)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._ensure_init()
        pos = event.pos()
        btn = event.button()

        if btn == Qt.MouseButton.LeftButton:
            self._display.Select(pos.x(), pos.y())
            self._emit_selection()
        elif btn == Qt.MouseButton.RightButton:
            self.right_click_requested.emit(pos.x(), pos.y())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self._ensure_init()
        pos = event.pos()
        buttons = event.buttons()

        if buttons == Qt.MouseButton.LeftButton:
            self._display.Rotation(pos.x(), pos.y())
        elif buttons == Qt.MouseButton.MiddleButton:
            dx = pos.x() - self._drag_start_x
            dy = pos.y() - self._drag_start_y
            self._drag_start_x = pos.x()
            self._drag_start_y = pos.y()
            self._display.Pan(dx, -dy)
        elif buttons == Qt.MouseButton.RightButton:
            self._display.DynamicZoom(
                abs(self._drag_start_x),
                abs(self._drag_start_y),
                abs(pos.x()),
                abs(pos.y()),
            )
            self._drag_start_x = pos.x()
            self._drag_start_y = pos.y()
        else:
            self._display.MoveTo(pos.x(), pos.y())
            self._emit_hover()

    # -- Selection / hover emission ----------------------------------------

    def _emit_selection(self) -> None:
        """Translate AIS selection into domain signals."""
        sc = self._scene_controller
        if sc is None:
            return
        ctx = self._display.Context
        ctx.InitSelected()
        selected_uuids = []
        while ctx.MoreSelected():
            ais_obj = ctx.SelectedInteractive()
            uid = sc.ais_to_uuid(ais_obj)
            if uid is not None:
                selected_uuids.append(uid)
            ctx.NextSelected()
        sc.on_selection_changed(selected_uuids)
        self.selection_changed.emit(selected_uuids)
        if selected_uuids:
            self.pick_requested.emit(0, 0)
        else:
            self.pick_requested.emit(0, 0)

    def _emit_hover(self) -> None:
        """Translate AIS detection (hover) into domain signals."""
        sc = self._scene_controller
        if sc is None:
            return
        ctx = self._display.Context
        if ctx.HasDetected():
            detected = ctx.DetectedInteractive()
            uid = sc.ais_to_uuid(detected)
            sc.on_hover_changed(uid)
            if uid is not None:
                self.hover_requested.emit(0, 0)
        else:
            sc.on_hover_changed(None)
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
