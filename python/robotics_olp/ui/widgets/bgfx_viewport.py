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
    """Drop-in replacement for PandaViewport that renders via bgfx.

    Signal interface matches PandaViewport so the MainController can
    connect without changes.  Camera orbit/pan/zoom are handled natively
    by the C++ QWindow.

    C++ fires callbacks on hover/selection change; this widget translates
    them into the Qt signals the controller expects.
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

        olp_renderer.on_hover_changed(self._on_cpp_hover)
        olp_renderer.on_selection_changed(self._on_cpp_selection)

    # -- C++ → Qt signal bridge --------------------------------------------

    def _on_cpp_hover(self, instance_id: int) -> None:
        if instance_id > 0:
            self.hover_requested.emit(instance_id, 0)
        elif self._last_hover_id > 0:
            self.hover_cleared.emit()
        self._last_hover_id = instance_id

    def _on_cpp_selection(self, ids: list[int]) -> None:
        self.selection_changed.emit(ids)
        if ids:
            self.pick_requested.emit(ids[-1], 0)
        else:
            self.pick_requested.emit(0, 0)

    # -- Stub interface matching PandaViewport -----------------------------

    def set_viewer(self, viewer: object) -> None:
        pass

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
