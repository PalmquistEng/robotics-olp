"""Panda3D viewer creation and wiring — isolated from Qt lifecycle.

Separates the Panda3D/OpenGL initialisation from the Qt event loop so
that each concern can be tested and modified independently.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from robotics_olp.config.models import ViewerConfig
from robotics_olp.infrastructure.panda3d import init_graphics

if TYPE_CHECKING:
    from robotics_olp.infrastructure.panda3d.offscreen_viewer import OffscreenPandaViewer
    from robotics_olp.ui.main_window import MainWindow


def create_viewer(window: MainWindow, config: ViewerConfig) -> OffscreenPandaViewer:
    """Initialise the Panda3D graphics backend and return a wired viewer.

    1. Applies PRC settings via ``init_graphics``.
    2. Creates an ``OffscreenPandaViewer`` sized to the viewport.
    3. Connects the viewer to the viewport widget.
    """
    init_graphics(config, offscreen=True)

    from robotics_olp.infrastructure.panda3d.offscreen_viewer import OffscreenPandaViewer

    pw, ph = window.viewport._pixel_size()
    viewer = OffscreenPandaViewer(width=pw, height=ph, config=config)
    window.viewport.set_viewer(viewer)
    return viewer
