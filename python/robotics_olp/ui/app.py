"""Qt application launcher — AIS rendering uses the OCC V3d viewer."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from robotics_olp.config.models import AppConfig
from robotics_olp.ui.controllers.main_controller import MainController
from robotics_olp.ui.main_window import MainWindow
from robotics_olp.ui.viewer_bootstrap import create_viewer


def launch(config: AppConfig) -> None:
    """Create the Qt app, AIS viewer, wire controllers, and run."""
    app = QApplication.instance() or QApplication(sys.argv)

    window = MainWindow()
    window.show()

    viewer = create_viewer(window, config.viewer)
    window.viewport.set_viewer(viewer)
    controller = MainController(window, viewer, config)

    def _on_about_to_quit() -> None:
        viewer.shutdown()

    app.aboutToQuit.connect(_on_about_to_quit)

    app._refs = (viewer, controller)  # type: ignore[attr-defined]

    app.exec()
