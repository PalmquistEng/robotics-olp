"""Qt widget that embeds the C++ bgfx viewport QWindow."""

from __future__ import annotations

import logging
import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QWindow
from PySide6.QtWidgets import QVBoxLayout, QWidget

import shiboken6

log = logging.getLogger(__name__)


def _find_shader_dir() -> str:
    """Locate compiled shaders relative to the olp_renderer module."""
    import olp_renderer

    module_dir = os.path.dirname(os.path.abspath(olp_renderer.__file__))
    candidates = [
        os.path.join(module_dir, "shaders"),
        os.path.join(module_dir, "..", "shaders"),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return os.path.join(module_dir, "shaders")


class BgfxViewport(QWidget):
    """Qt widget embedding the C++ bgfx viewport QWindow.

    Camera orbit/pan/zoom are handled natively by the C++ QWindow.
    C++ fires callbacks on hover/selection change; this widget routes them
    through the SceneController and then emits Qt signals for the UI layer.
    """

    pick_requested = Signal(int, int)
    hover_requested = Signal(int, int)
    hover_cleared = Signal()
    selection_changed = Signal(list)
    right_click_requested = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        import olp_renderer

        ptr = olp_renderer.create_viewport()
        olp_renderer.set_shader_dir(_find_shader_dir())

        window = shiboken6.wrapInstance(ptr, QWindow)
        self._container = QWidget.createWindowContainer(window, self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._container)

        self.setMinimumSize(400, 300)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._last_hover_id: int = -1
        self._scene_controller = None
        self._viewer_ref = None

        olp_renderer.on_hover_changed(self._on_cpp_hover)
        olp_renderer.on_selection_changed(self._on_cpp_selection)

    # -- C++ → SceneController → Qt signal bridge --------------------------

    def set_viewer(self, viewer: object) -> None:
        from robotics_olp.infrastructure.bgfx.viewer import BgfxViewer

        if isinstance(viewer, BgfxViewer):
            self._viewer_ref = viewer
            self._scene_controller = viewer.scene_controller

    def _on_cpp_hover(self, instance_id: int) -> None:
        if self._scene_controller is not None:
            self._scene_controller.on_hover_changed(instance_id)

        viewer = self._viewer_ref
        if viewer is not None:
            viewer._cpp_drives_hover = True
        try:
            if instance_id > 0:
                self.hover_requested.emit(instance_id, 0)
            elif self._last_hover_id > 0:
                self.hover_cleared.emit()
            self._last_hover_id = instance_id
        finally:
            if viewer is not None:
                viewer._cpp_drives_hover = False

    def _on_cpp_selection(self, ids: list[int]) -> None:
        if self._scene_controller is not None:
            self._scene_controller.on_selection_changed(ids)

        viewer = self._viewer_ref
        if viewer is not None:
            viewer._cpp_drives_selection = True
        try:
            self.selection_changed.emit(ids)
            if ids:
                self.pick_requested.emit(ids[-1], 0)
            else:
                self.pick_requested.emit(0, 0)
        finally:
            if viewer is not None:
                viewer._cpp_drives_selection = False

    # -- Compatibility stubs (unused by bgfx path) -------------------------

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
