"""Entry point: load config and run application (Qt UI or standalone Panda3D)."""

from __future__ import annotations

import sys

from robotics_olp.app.config import load_config


def main() -> None:
    config = load_config()

    if "--standalone" in sys.argv:
        from robotics_olp.app.runner import run

        run(config)
    else:
        from robotics_olp.ui import launch

        launch(config)
