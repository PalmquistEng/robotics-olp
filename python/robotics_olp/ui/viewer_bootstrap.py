"""Viewer creation — bgfx backend (replaces Panda3D).

The bgfx viewport QWindow is already created and embedded by the
BgfxViewport widget in main_window.py.  This module only creates the
Python-side BgfxViewer that the MainController uses for load_assembly,
pick, highlight, etc.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from robotics_olp.config.models import ViewerConfig
from robotics_olp.infrastructure.bgfx.viewer import BgfxViewer

if TYPE_CHECKING:
    from robotics_olp.ui.main_window import MainWindow


def create_viewer(window: MainWindow, config: ViewerConfig) -> BgfxViewer:
    """Create a BgfxViewer sized to the current viewport."""
    pw, ph = window.viewport._pixel_size()
    return BgfxViewer(width=pw, height=ph)
