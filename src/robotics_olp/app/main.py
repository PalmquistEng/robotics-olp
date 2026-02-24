"""Entry point: load config and launch the Qt application."""

from __future__ import annotations

import logging
import sys

from robotics_olp.config import load_config


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )

    config = load_config()

    from robotics_olp.ui import launch

    launch(config)
