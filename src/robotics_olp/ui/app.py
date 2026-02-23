"""Qt application launcher — QTimer-driven rendering loop."""

from __future__ import annotations

import os
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from robotics_olp.config.models import AppConfig
from robotics_olp.ui.controllers.main_controller import MainController
from robotics_olp.ui.main_window import MainWindow
from robotics_olp.ui.viewer_bootstrap import create_viewer

_FRAME_INTERVAL_MS = 16


def launch(config: AppConfig) -> None:
    """Create the Qt app, Panda3D viewer, wire controllers, and run."""
    app = QApplication.instance() or QApplication(sys.argv)

    window = MainWindow()
    window.show()

    viewer = create_viewer(window, config.viewer)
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
