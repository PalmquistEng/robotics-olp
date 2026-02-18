"""Qt application launcher — offscreen Panda3D, QTimer-driven rendering."""

from __future__ import annotations

import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from robotics_olp.app.config.models import AppConfig
from robotics_olp.infrastructure.panda3d import init_graphics

_FRAME_INTERVAL_MS = 16


def launch(config: AppConfig) -> None:
    app = QApplication.instance() or QApplication(sys.argv)

    from robotics_olp.ui.main_window import MainWindow
    window = MainWindow()
    window.show()

    init_graphics(config.viewer, offscreen=True)

    from robotics_olp.infrastructure.panda3d.offscreen_viewer import OffscreenPandaViewer
    pw, ph = window.viewport._pixel_size()

    viewer = OffscreenPandaViewer(width=pw, height=ph, config=config.viewer)
    window.viewport.set_viewer(viewer)

    from robotics_olp.ui.controllers.main_controller import MainController
    controller = MainController(window, viewer, config)

    timer = QTimer()

    def _update_frame():
        window.viewport.apply_pending_resize()
        image = viewer.get_qimage()
        if image:
            window.viewport.set_image(image)
            window.viewport.update()

    timer.timeout.connect(_update_frame)
    timer.start(_FRAME_INTERVAL_MS)

    # 🔴 CRITICAL: clean shutdown hook
    def _on_about_to_quit():
        timer.stop()                # 1️⃣ stop frame updates
        viewer.taskMgr.stop()       # 2️⃣ stop Panda tasks
        # DO NOT remove windows manually

    app.aboutToQuit.connect(_on_about_to_quit)

    app._panda_refs = (viewer, controller, timer)

    app.exec()
