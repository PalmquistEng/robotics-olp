"""Entry point: load config and launch the Qt application."""

from __future__ import annotations

import logging
import os
import sys

from robotics_olp.config import load_config

_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_CPP_BUILD = os.path.join(_REPO_ROOT, "cpp", "build")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )

    if os.path.isdir(_CPP_BUILD) and _CPP_BUILD not in sys.path:
        sys.path.insert(0, _CPP_BUILD)

    config = load_config()

    from robotics_olp.ui import launch

    launch(config)
