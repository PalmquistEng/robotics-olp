"""Entry point: load config and launch the Qt application."""

from __future__ import annotations

from robotics_olp.app.config import load_config


def main() -> None:
    config = load_config()

    from robotics_olp.ui import launch

    launch(config)
