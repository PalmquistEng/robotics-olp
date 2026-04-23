"""Qt application launcher — AIS rendering uses the OCC V3d viewer."""

from __future__ import annotations

import os
import sys

from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from robotics_olp.config.models import AppConfig
from robotics_olp.ui.controllers.main_controller import MainController
from robotics_olp.ui.main_window import MainWindow
from robotics_olp.ui.viewer_bootstrap import create_viewer


def _setup_gl_format() -> None:
    """Request an OpenGL 4.1 Core context with MSAA (macOS max)."""
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    fmt.setVersion(4, 1)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)
    fmt.setSamples(8)
    QSurfaceFormat.setDefaultFormat(fmt)


def launch(config: AppConfig) -> None:
    """Create the Qt app, AIS viewer, wire controllers, and run."""
    _setup_gl_format()
    app = QApplication.instance() or QApplication(sys.argv)
    # Set an org + app identifier so the no-arg ``QSettings()`` in
    # controllers (e.g. "remember last-opened directory") resolves to
    # a stable per-user config file instead of Qt's fallback "unknown".
    app.setOrganizationName("RoboticsOLP")
    app.setApplicationName("RoboticsOLP")

    window = MainWindow()
    window.show()

    viewer = create_viewer(window, config.viewer)
    window.viewport.set_viewer(viewer)
    controller = MainController(window, viewer, config)

    def _on_about_to_quit() -> None:
        viewer.shutdown()
        os._exit(0)

    app.aboutToQuit.connect(_on_about_to_quit)

    app._refs = (viewer, controller)  # type: ignore[attr-defined]

    app.exec()
