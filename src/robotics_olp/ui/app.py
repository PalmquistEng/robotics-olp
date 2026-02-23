"""Qt application launcher — offscreen Panda3D, QTimer-driven rendering."""

from __future__ import annotations

import os
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from robotics_olp.app.config.models import AppConfig
from robotics_olp.infrastructure.panda3d import init_graphics
from robotics_olp.ui.controllers.main_controller import MainController
from robotics_olp.ui.main_window import MainWindow

_FRAME_INTERVAL_MS = 16


def launch(config: AppConfig) -> None:
    app = QApplication.instance() or QApplication(sys.argv)

    window = MainWindow()
    window.show()

    init_graphics(config.viewer, offscreen=True)

    from robotics_olp.infrastructure.panda3d.offscreen_viewer import OffscreenPandaViewer
    pw, ph = window.viewport._pixel_size()

    viewer = OffscreenPandaViewer(width=pw, height=ph, config=config.viewer)
    window.viewport.set_viewer(viewer)

    controller = MainController(window, viewer, config)

    timer = QTimer()

    def _update_frame() -> None:
        window.viewport.apply_pending_resize()
        image = viewer.get_qimage()
        if image:
            window.viewport.set_image(image)
            window.viewport.update()

    timer.timeout.connect(_update_frame)
    timer.start(_FRAME_INTERVAL_MS)

    def _on_about_to_quit() -> None:
        timer.stop()
        window.viewport.set_viewer(None)
        viewer.shutdown()

    app.aboutToQuit.connect(_on_about_to_quit)

    # prevent GC of objects that must survive until app exit
    app._panda_refs = (viewer, controller, timer)

    app.exec()

    # Hard exit: skip Python GC of Panda3D/GL objects whose OpenGL context
    # is already gone — avoids SIGSEGV on macOS CocoaGraphicsPipe teardown.
    os._exit(0)
