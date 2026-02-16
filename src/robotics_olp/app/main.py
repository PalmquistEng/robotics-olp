"""Entry point: load config and run application."""

from __future__ import annotations

from robotics_olp.app.config import load_config
from robotics_olp.app.runner import run


def main() -> None:
    config = load_config()
    run(config)
