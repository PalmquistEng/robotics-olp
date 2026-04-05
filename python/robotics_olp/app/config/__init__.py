"""Backward-compat shim — config moved to robotics_olp.config."""

from robotics_olp.config.models import (  # noqa: F401
    AppConfig,
    CadConfig,
    SceneGridConfig,
    ViewerConfig,
    load_config,
)
