"""Qt widget that displays Panda3D offscreen frames and forwards mouse events."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QMouseEvent, QPainter, QWheelEvent
from PySide6.QtWidgets import QWidget

if TYPE_CHECKING:
    from robotics_olp.infrastructure.panda3d.offscreen_viewer import OffscreenPandaViewer

_CLICK_THRESHOLD_PX = 3


class PandaViewport(QWidget):
    """Displays QImage frames from an :class:`OffscreenPandaViewer` and
    translates mouse input into camera orbit / pan / zoom calls."""

    pick_requested = Signal(int, int)
    hover_requested = Signal(int, int)
    hover_cleared = Signal()
    right_click_requested = Signal(int, int)

    _ZOOM_IN_FACTOR = 0.9
    _ZOOM_OUT_FACTOR = 1.1

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QImage | None = None
        self._viewer: OffscreenPandaViewer | None = None
        self._drag_action: str | None = None
        self._last_pos: tuple[float, float] | None = None
        self._press_pos: tuple[float, float] | None = None
        self._size_dirty = False

        self.setMinimumSize(400, 300)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

    def set_viewer(self, viewer: OffscreenPandaViewer | None) -> None:
        self._viewer = viewer

    def set_image(self, image: QImage) -> None:
        self._image = image

    def apply_pending_resize(self) -> None:
        """Rebuild the offscreen buffer if the widget was resized.

        Called once per frame from the render loop — avoids buffer thrashing
        when Qt fires dozens of resize events during initial layout.
        """
        if not self._size_dirty or self._viewer is None:
            return
        pw, ph = self._pixel_size()
        if pw > 0 and ph > 0:
            self._viewer.resize_offscreen(pw, ph)
        self._size_dirty = False

    # -- Qt event overrides ------------------------------------------------

    def paintEvent(self, event: object) -> None:  # noqa: N802
        painter = QPainter(self)
        if self._image:
            painter.drawImage(self.rect(), self._image)

    def _pixel_size(self) -> tuple[int, int]:
        """Physical pixel size (accounts for Retina / HiDPI scaling)."""
        dpr = self.devicePixelRatioF()
        return int(self.width() * dpr), int(self.height() * dpr)

    def resizeEvent(self, event: object) -> None:  # noqa: N802
        super().resizeEvent(event)  # type: ignore[arg-type]
        self._size_dirty = True

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = (event.position().x(), event.position().y())
        self._press_pos = pos
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_action = "orbit"
        elif event.button() == Qt.MouseButton.RightButton:
            self._drag_action = "pan"
        else:
            self._drag_action = None
        self._last_pos = pos

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._viewer is None:
            return

        x, y = event.position().x(), event.position().y()

        if self._drag_action is not None and self._last_pos is not None:
            half_w = max(self.width() * 0.5, 1.0)
            half_h = max(self.height() * 0.5, 1.0)
            dx = (x - self._last_pos[0]) / half_w
            dy = -(y - self._last_pos[1]) / half_h

            if self._drag_action == "orbit":
                self._viewer.orbit(dx, dy)
            elif self._drag_action == "pan":
                self._viewer.pan(dx, dy)

            self._last_pos = (x, y)
        else:
            dpr = self.devicePixelRatioF()
            self.hover_requested.emit(int(x * dpr), int(y * dpr))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._press_pos is not None
        ):
            rx, ry = event.position().x(), event.position().y()
            dx = abs(rx - self._press_pos[0])
            dy = abs(ry - self._press_pos[1])
            if dx <= _CLICK_THRESHOLD_PX and dy <= _CLICK_THRESHOLD_PX:
                dpr = self.devicePixelRatioF()
                px = int(rx * dpr)
                py = int(ry * dpr)
                self.pick_requested.emit(px, py)
        elif (
            event.button() == Qt.MouseButton.RightButton
            and self._press_pos is not None
        ):
            rx, ry = event.position().x(), event.position().y()
            dx = abs(rx - self._press_pos[0])
            dy = abs(ry - self._press_pos[1])
            if dx <= _CLICK_THRESHOLD_PX and dy <= _CLICK_THRESHOLD_PX:
                dpr = self.devicePixelRatioF()
                px = int(rx * dpr)
                py = int(ry * dpr)
                self.right_click_requested.emit(px, py)

        self._drag_action = None
        self._last_pos = None
        self._press_pos = None

    def leaveEvent(self, event: object) -> None:  # noqa: N802
        super().leaveEvent(event)  # type: ignore[arg-type]
        self.hover_cleared.emit()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self._viewer is None:
            return
        if event.angleDelta().y() > 0:
            self._viewer.zoom(self._ZOOM_IN_FACTOR)
        else:
            self._viewer.zoom(self._ZOOM_OUT_FACTOR)
