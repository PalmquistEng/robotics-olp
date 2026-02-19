"""Pydantic config models (viewer, CAD, scene). Override via env or future config file."""

from __future__ import annotations

import os

from pydantic import BaseModel, Field


class ViewerGraphicsConfig(BaseModel):
    gl_version: str = Field(default="4,1", description="OpenGL major,minor (env: OLP_GL_VERSION)")
    load_display: str = "pandagl"
    framebuffer_multisample: bool = True
    multisamples: int = 4
    antialias_type: str = "multisample"


class ViewerCameraConfig(BaseModel):
    fov: float = 36.0
    near: float = 1.0
    far: float = 500_000.0
    initial_pos: tuple[float, float, float] = (200.0, -300.0, 200.0)
    look_at: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cam_target_z: float = 50.0
    cam_distance: float = 600.0
    cam_pitch: float = -30.0
    cam_yaw: float = 45.0


class ViewerLightingConfig(BaseModel):
    ambient_color: tuple[float, float, float, float] = (0.12, 0.13, 0.15, 1.0)
    headlight_color: tuple[float, float, float, float] = (0.10, 0.11, 0.13, 1.0)
    key_color: tuple[float, float, float, float] = (1.0, 0.98, 0.95, 1.0)
    key_hpr: tuple[float, float, float] = (50.0, -35.0, 0.0)
    fill_color: tuple[float, float, float, float] = (0.18, 0.20, 0.22, 1.0)
    fill_hpr: tuple[float, float, float] = (-130.0, -20.0, 0.0)
    rim_color: tuple[float, float, float, float] = (0.35, 0.38, 0.42, 1.0)
    rim_hpr: tuple[float, float, float] = (180.0, -10.0, 0.0)


class ViewerShadowConfig(BaseModel):
    enabled: bool = False
    resolution: int = 2048
    film_size: float = 1400.0
    near_far: tuple[float, float] = (10.0, 3000.0)
    light_pos: tuple[float, float, float] = (600.0, -600.0, 500.0)


class ViewerSSAOConfig(BaseModel):
    enabled: bool = True
    numsamples: int = 16
    radius: float = 0.035
    amount: float = 1.4
    strength: float = 0.012
    falloff: float = 2e-06
    gamma: float = 1.05


class ViewerGridConfig(BaseModel):
    size: int = 1000
    step: int = 50
    major_step: int = 200
    minor_color: tuple[float, float, float, float] = (0.50, 0.52, 0.55, 0.85)
    major_color: tuple[float, float, float, float] = (0.38, 0.40, 0.43, 0.95)
    line_thickness: float = 1.2


class ViewerOriginAxesConfig(BaseModel):
    length: float = 80.0
    thickness: float = 2.0
    x_color: tuple[float, float, float, float] = (0.85, 0.15, 0.15, 1.0)
    y_color: tuple[float, float, float, float] = (0.15, 0.70, 0.15, 1.0)
    z_color: tuple[float, float, float, float] = (0.15, 0.30, 0.85, 1.0)


class ViewerEdgesConfig(BaseModel):
    thickness: float = 1.6
    color: tuple[float, float, float, float] = (0.12, 0.13, 0.16, 1.0)
    depth_offset: int = 1
    bin_name: str = "fixed"
    bin_sort: int = 20


class ViewerMeshConfig(BaseModel):
    diffuse_color: tuple[float, float, float, float] = (0.35, 0.55, 0.88, 1.0)


class ViewerBackgroundConfig(BaseModel):
    sky_color: tuple[float, float, float, float] = (0.55, 0.58, 0.62, 1.0)
    ground_color: tuple[float, float, float, float] = (0.92, 0.93, 0.96, 1.0)
    subdiv: int = 2
    offset: float = 0.75


class ViewerConfig(BaseModel):
    graphics: ViewerGraphicsConfig = Field(default_factory=ViewerGraphicsConfig)
    camera: ViewerCameraConfig = Field(default_factory=ViewerCameraConfig)
    lighting: ViewerLightingConfig = Field(default_factory=ViewerLightingConfig)
    shadow: ViewerShadowConfig = Field(default_factory=ViewerShadowConfig)
    ssao: ViewerSSAOConfig = Field(default_factory=ViewerSSAOConfig)
    grid: ViewerGridConfig = Field(default_factory=ViewerGridConfig)
    origin_axes: ViewerOriginAxesConfig = Field(default_factory=ViewerOriginAxesConfig)
    edges: ViewerEdgesConfig = Field(default_factory=ViewerEdgesConfig)
    mesh: ViewerMeshConfig = Field(default_factory=ViewerMeshConfig)
    background: ViewerBackgroundConfig = Field(default_factory=ViewerBackgroundConfig)


class CadConfig(BaseModel):
    linear_deflection: float = 0.5
    linear_deflection_sphere: float = 0.3
    linear_deflection_step: float = 0.1
    box_dims: tuple[float, float, float] = (100.0, 100.0, 100.0)
    sphere_radius: float = 60.0
    sphere_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pyramid_dims: tuple[float, float, float] = (100.0, 100.0, 100.0)
    pyramid_ltx: float = 0.0


class AdapterConfig(BaseModel):
    samples_per_edge: int = 20


class SceneGridConfig(BaseModel):
    rows: int = 100
    cols: int = 100
    spacing_mm: float = 200.0


class AppConfig(BaseModel):
    step_path: str = ""
    use_grid: bool = False
    default_demo: bool = True

    viewer: ViewerConfig = Field(default_factory=ViewerConfig)
    cad: CadConfig = Field(default_factory=CadConfig)
    adapter: AdapterConfig = Field(default_factory=AdapterConfig)
    scene_grid: SceneGridConfig = Field(default_factory=SceneGridConfig)

    model_config = {"extra": "forbid"}


def load_config(env_prefix: str = "OLP_") -> AppConfig:
    cfg = AppConfig()
    if gl := os.environ.get(f"{env_prefix}GL_VERSION"):
        cfg.viewer.graphics.gl_version = gl
    if step := os.environ.get(f"{env_prefix}STEP_PATH"):
        cfg.step_path = step.strip().strip('"').strip("'")
    return cfg
