"""Application layer: orchestration, config, entry points."""

from robotics_olp.app.config import load_config
from robotics_olp.app.config.models import AppConfig

__all__ = ["load_config", "AppConfig"]
