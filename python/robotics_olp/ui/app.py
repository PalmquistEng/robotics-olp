"""Qt application launcher — bgfx rendering is driven by the C++ QWindow's own QTimer."""

from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QApplication

from robotics_olp.config.models import AppConfig
from robotics_olp.ui.controllers.main_controller import MainController
from robotics_olp.ui.main_window import MainWindow
from robotics_olp.ui.viewer_bootstrap import create_viewer


def launch(config: AppConfig) -> None:
    """Create the Qt app, bgfx viewer, wire controllers, and run."""
    app = QApplication.instance() or QApplication(sys.argv)

    window = MainWindow()
    window.show()

    viewer = create_viewer(window, config.viewer)
    window.viewport.set_viewer(viewer)
    controller = MainController(window, viewer, config)

    def _on_about_to_quit() -> None:
        viewer.shutdown()

    app.aboutToQuit.connect(_on_about_to_quit)

    # prevent GC of objects that must survive until app exit
    app._bgfx_refs = (viewer, controller)  # type: ignore[attr-defined]

    app.exec()

    # Hard exit: skip Python GC of bgfx/GL objects whose GPU context is
    # already gone — avoids SIGBUS on macOS Qt + bgfx teardown.
    os._exit(0)
