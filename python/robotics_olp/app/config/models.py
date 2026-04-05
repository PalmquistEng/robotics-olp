"""Backward-compat shim — config models moved to robotics_olp.config.models."""

from robotics_olp.config.models import (  # noqa: F401
    AdapterConfig,
    AppConfig,
    CadConfig,
    SceneGridConfig,
    ViewerBackgroundConfig,
    ViewerCameraConfig,
    ViewerConfig,
    ViewerEdgesConfig,
    ViewerGizmoConfig,
    ViewerGraphicsConfig,
    ViewerGridConfig,
    ViewerHighlightConfig,
    ViewerLightingConfig,
    ViewerMeshConfig,
    ViewerOriginAxesConfig,
    ViewerSSAOConfig,
    ViewerShadowConfig,
    load_config,
)
