"""Shared configuration models — neutral package with no app/infra dependencies.

Both the ``app`` layer and ``infrastructure`` layer may import from here
without creating circular dependencies.
"""

from robotics_olp.config.models import (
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

__all__ = [
    "AdapterConfig",
    "AppConfig",
    "CadConfig",
    "SceneGridConfig",
    "ViewerBackgroundConfig",
    "ViewerCameraConfig",
    "ViewerConfig",
    "ViewerEdgesConfig",
    "ViewerGizmoConfig",
    "ViewerGraphicsConfig",
    "ViewerGridConfig",
    "ViewerHighlightConfig",
    "ViewerLightingConfig",
    "ViewerMeshConfig",
    "ViewerOriginAxesConfig",
    "ViewerSSAOConfig",
    "ViewerShadowConfig",
    "load_config",
]
