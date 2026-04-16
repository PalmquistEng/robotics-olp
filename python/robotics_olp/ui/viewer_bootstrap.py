"""Viewer creation — AIS backend.

The OCC viewport QWidget is already created and embedded by the
OccViewport widget in main_window.py.  This module creates the
Python-side OccViewer that the MainController uses for load_assembly,
pick, highlight, etc.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from robotics_olp.config.models import ViewerConfig
from robotics_olp.infrastructure.occ_viewer.viewer import OccViewer

if TYPE_CHECKING:
    from robotics_olp.ui.main_window import MainWindow


def create_viewer(window: MainWindow, config: ViewerConfig) -> OccViewer:
    """Create an OccViewer backed by the viewport's AIS context."""
    return OccViewer(
        viewport=window.viewport,
        highlight=config.highlight,
        scene_axes=config.origin_axes,
    )
