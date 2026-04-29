"""Pydantic config models (viewer, CAD, scene). Override via env or future config file."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import AliasChoices, Field

from robotics_olp.core_types import ColorRGBA, Dimensions3, EulerAngles, NearFar, Point3
from robotics_olp.domain.model.base import StrictBaseModel


class ViewerGraphicsConfig(StrictBaseModel):
    """Anti-aliasing and backend settings."""

    multisamples: int = 4


class ViewerCameraConfig(StrictBaseModel):
    """Camera projection and initial orbit position."""

    fov: float = 36.0  # Horizontal field of view in degrees
    near: float = 10.0  # Near clipping plane distance (fallback before fit_all)
    far: float = 100_000.0  # Far clipping plane distance (fallback before fit_all)
    fit_padding: float = 1.05  # Padding factor when fitting camera to geometry
    initial_pos: Point3 = (200.0, -300.0, 200.0)
    look_at: Point3 = (0.0, 0.0, 0.0)
    cam_target_z: float = 50.0  # Z height of the orbit pivot point
    cam_distance: float = 600.0  # Initial orbit distance from target
    cam_pitch: float = 30.0  # Initial pitch angle in degrees (0 = horizon)
    cam_yaw: float = 45.0  # Initial yaw angle in degrees


class ViewerLightingConfig(StrictBaseModel):
    """Three-point lighting rig plus ambient and headlight.

    All colors are RGBA floats in [0, 1].  Euler angles are heading/pitch/roll
    in degrees, orienting the directional light.
    """

    ambient_color: ColorRGBA = (0.12, 0.13, 0.15, 1.0)
    headlight_color: ColorRGBA = (0.10, 0.11, 0.13, 1.0)
    key_color: ColorRGBA = (1.0, 0.98, 0.95, 1.0)
    key_hpr: EulerAngles = (50.0, -35.0, 0.0)
    fill_color: ColorRGBA = (0.18, 0.20, 0.22, 1.0)
    fill_hpr: EulerAngles = (-130.0, -20.0, 0.0)
    rim_color: ColorRGBA = (0.35, 0.38, 0.42, 1.0)
    rim_hpr: EulerAngles = (180.0, -10.0, 0.0)


class ViewerShadowConfig(StrictBaseModel):
    """Shadow-map settings (currently disabled by default)."""

    enabled: bool = False
    resolution: int = 2048  # Shadow map texture size in pixels
    film_size: float = 1400.0  # Orthographic film size covering the scene
    near_far: NearFar = (10.0, 3000.0)
    light_pos: Point3 = (600.0, -600.0, 500.0)


class ViewerSSAOConfig(StrictBaseModel):
    """Screen-Space Ambient Occlusion parameters.

    Controls the subtle contact shadows that add depth perception to
    geometry crevices and edges.
    """

    enabled: bool = True
    numsamples: int = 24  # Sample count per pixel (higher = smoother, slower)
    radius: float = 0.08  # Screen-space sampling radius
    amount: float = 4.0  # Overall occlusion intensity multiplier
    strength: float = 0.018  # Per-sample contribution strength
    falloff: float = 1.2e-06  # Distance falloff exponent
    gamma: float = 1.0  # Output gamma correction (1.0 = no adjustment)


class ViewerGridConfig(StrictBaseModel):
    """Ground-plane reference grid drawn in the XY plane."""

    size: int = 1000  # Total grid extent in each direction (mm)
    step: int = 50  # Minor grid line spacing (mm)
    major_step: int = 200  # Major (bold) grid line spacing (mm)
    minor_color: ColorRGBA = (0.50, 0.52, 0.55, 0.85)
    major_color: ColorRGBA = (0.38, 0.40, 0.43, 0.95)
    line_thickness: float = 1.2  # Screen-space pixel width


class ViewerOriginAxesConfig(StrictBaseModel):
    """Scene XYZ triad at world origin (assembly) or at the isolated instance (isolate mode)."""

    enabled: bool = True
    length: float = 80.0  # Fallback axis length (mm) when bbox is unavailable; triad scales with scene bbox
    # shaded: OCCT stock cones; ``arrow_tip_length_scale`` maps to ``ShadingConeLengthPercent``. wireframe: segment tips.
    datum_display_mode: Literal["shaded", "wireframe"] = "shaded"
    arrow_tip_length_scale: float = 3.0  # Shaded ``ShadingConeLengthPercent`` ≈ 0.085 × this (axis fraction; clamped)
    arrow_tip_radius_scale: float = 1.5  # Shaded ``ShadingConeRadiusPercent`` = 0.04 × this (cone base vs axis; clamped)
    thickness: float = 1.0  # Screen-space pixel width (AIS_Trihedron datum axes)
    x_color: ColorRGBA = (0.85, 0.15, 0.15, 1.0)
    y_color: ColorRGBA = (0.15, 0.70, 0.15, 1.0)
    z_color: ColorRGBA = (0.15, 0.30, 0.85, 1.0)


class ViewerGizmoConfig(StrictBaseModel):
    """View-orientation gizmo rendered in a separate display region.

    Displays a small XYZ triad in a corner of the viewport that rotates
    with the camera but is independent of zoom, pan, and model transforms.
    """

    enabled: bool = True
    size_px: int = 240  # Fixed pixel size of the gizmo square region
    position: str = "bottom-left"  # Corner placement (bottom-left, bottom-right, top-left, top-right)
    axis_length: float = 1.0  # Length of each axis arrow in gizmo space
    shaft_radius: float = 0.04  # Cylinder radius relative to axis length
    cone_radius: float = 0.10  # Arrowhead cone radius
    cone_length: float = 0.22  # Arrowhead cone length
    label_scale: float = 0.25  # Text label size
    x_color: ColorRGBA = (0.85, 0.15, 0.15, 1.0)
    y_color: ColorRGBA = (0.15, 0.70, 0.15, 1.0)
    z_color: ColorRGBA = (0.15, 0.30, 0.85, 1.0)
    camera_distance: float = 6.5  # Distance of gizmo camera from origin
    fov: float = 40.0  # Field of view — wide enough to keep labels visible at all angles


class ViewerEdgesConfig(StrictBaseModel):
    """B-Rep edge rendering — GPU-expanded screen-space quads.

    Edges are drawn as camera-facing quads whose width is constant in
    pixels regardless of zoom level.
    """

    thickness: float = 1.5  # Screen-space pixel width
    color: ColorRGBA = (0.30, 0.30, 0.32, 1.0)  # Soft dark grey (not black)
    depth_offset: int = 2  # Z-bias to prevent edge/face fighting
    bin_name: str = "fixed"  # Render bin for draw ordering
    bin_sort: int = 20  # Sort key within the bin


class ViewerHLRConfig(StrictBaseModel):
    """Hidden Line Removed mode — technical drawing style."""

    edge_color: ColorRGBA = (0.27, 0.27, 0.27, 1.0)  # #444444 medium gray
    edge_thickness: float = 3.0  # Line thickness in pixels
    show_hidden_edges: bool = False  # Real-time HLR default: visible/view-facing lines only
    hidden_edge_color: ColorRGBA = (0.48, 0.48, 0.5, 1.0)  # Lighter hidden lines
    hidden_edge_thickness: float = 1.5  # Hidden lines are thinner
    hidden_dash_px: float = 8.0  # Dash length in pixels
    hidden_gap_px: float = 6.0  # Gap length in pixels
    hidden_depth_epsilon: float = 0.0008  # Depth compare bias for hidden-line test


class ViewerHighlightConfig(StrictBaseModel):
    """Colors and rendering for hover and selection highlights.

    Face/instance highlights are semi-transparent overlays.  Edge
    highlights use the GPU line shader at a thicker width.  All colors
    are RGBA floats in [0, 1].

    **Line width:** On many **macOS** OpenGL stacks, line widths above ~1
    device pixel are ignored (Apple deprecated wide lines).  Requested
    thickness still applies on other platforms; for thicker hover on macOS
    you would need a mesh-based or shader-based “tube” outline (not wired
    through ``AIS_Shape.SetWidth`` here).
    """

    # --- Hover / preselection (saturated orange; selection stays green) ---
    # One hue across every hover cue (instance outline, edge halo, face
    # boundary, vertex cross, generic wire accents) so the user always reads
    # "orange = about to commit, green = committed" without second-guessing
    # which highlight layer they're looking at. Face *fill* keeps the
    # value-lift behaviour (surface gets lighter, not re-coloured) so
    # material identity still reads through the hover.
    # AIS MoveTo dynamic highlight + generic wire accents (viewport_widget).
    hover_line: ColorRGBA = (1.00, 0.55, 0.10, 0.98)
    # Face-hover boundary wire. Always used now (face fill stays lifted-base;
    # only the wire around it signals "hover"), so this is no longer just a
    # fallback.
    hover_face_boundary_line: ColorRGBA = Field(
        (1.00, 0.60, 0.12, 1.00),
        validation_alias=AliasChoices("hover_face_boundary_line", "hover_boundary_line"),
    )
    hover_face_overlay_alpha: float = 0.32  # Alpha of hover fill (lower = subtler on mesh)
    hover_face_value_lift: float = 0.03  # HSV V added to base for fill (keep small — easy to overshoot)
    hover_face_saturation_scale: float = 1.0  # 1.0 = leave saturation unchanged (avoids “glowing” mids)
    # Edge topology hover: thick halo + thin dark core (two AIS passes).
    # Halo is the attention-getter (saturated orange); core is a dark
    # desaturated orange so the edge reads as a precise line on top of the
    # halo, especially on macOS where line widths >1 px are ignored.
    hover_edge_halo_line: ColorRGBA = (1.00, 0.58, 0.14, 1.00)
    hover_edge_core_line: ColorRGBA = (0.25, 0.12, 0.00, 1.00)
    hover_edge_halo_thickness_px: float = 6.5
    hover_edge_core_thickness_px: float = 2.0
    # Whole-instance hover: subtle outline of the part.
    instance_hover_outline_line: ColorRGBA = (1.00, 0.55, 0.10, 0.95)
    instance_hover_outline_thickness_px: float = 2.1
    # Vertex / POI hover: small filled cross (screen-plane marker).
    hover_vertex_dot_fill: ColorRGBA = (1.00, 0.78, 0.20, 1.00)
    # Screen-space half-arm (px) for topology vertex hover (+ marker).
    hover_vertex_dot_radius_px: float = 11.2
    # Legacy field; focused vertex cross uses ``selection_topology_wire`` (same as measurement anchors).
    selection_vertex_dot_fill: ColorRGBA = (0.0, 0.85, 0.3, 1.0)
    selection_vertex_ring_line: ColorRGBA = (0.08, 0.48, 0.22, 1.0)
    selection_vertex_dot_radius_px: float = 11.9
    selection_vertex_ring_radius_px: float = 7.0
    selection_vertex_ring_line_px: float = 1.75
    # RGBA: A controls how much body shows through the green (lower A = more see-through).
    selection_face: ColorRGBA = (0.0, 0.7, 0.0, 0.4)
    selection_line: ColorRGBA = (0.88, 1.0, 0.88, 1.0)  # Very light green, opaque (covers dark mesh edges)
    selection_boundary_line: ColorRGBA = (0.35, 0.88, 0.35, 1.0)  # Light green outline
    selection_topology_wire: ColorRGBA = (
        0.0,
        0.85,
        0.3,
        1.0,
    )  # Focused topology edge/face wire + measurement anchor wires/crosses (same green everywhere)
    highlight_line_thickness: float = 5.0  # Single-edge/vertex highlight width in pixels
    # Topology hover (focused face/edge wire overlay): scale × highlight_line_thickness, clamped to min.
    topology_hover_line_scale: float = 0.72  # Stronger default; may still render ~1px on macOS OpenGL
    topology_hover_line_min_px: float = 2.25
    topology_hover_line_thickness_px: float | None = 4  # None  # If set, overrides scale/min for hover only
    highlight_boundary_thickness: float = 4.0  # Face/instance boundary outline width in pixels
    vertex_marker_radius_px: float = 11.9  # Screen-space marker half-arm in pixels (selected)
    vertex_marker_radius_hover_px: float = 11.2  # Screen-space marker half-arm (hover)
    vertex_marker_arm_width_px: float = 2.1  # Crosshair arm thickness in pixels
    depth_offset: int = 4  # Polygon-offset scale for topology hover wires (face edge loop vs shaded mesh)
    wireframe_selection_edge_color: ColorRGBA = (
        0.0,
        0.85,
        0.3,
        1.0,
    )  # Same green as selection_topology_wire (reserved for wireframe selection styling)
    ghost_alpha: float = 0.12  # Face opacity for ghosted instances; depth test on, depth write off
    ghost_color: ColorRGBA = (0.48, 0.48, 0.5, 1.0)  # Uniform grey for ghosted faces (RGB used)
    ghost_edges: bool = True  # When True, dim and thin edges on ghosted instances; when False, ghost faces only
    ghost_edge_color: ColorRGBA = (0.18, 0.18, 0.22, 1.0)  # Dimmed edges on ghosted instances (if ghost_edges)
    ghost_edge_thickness: float = 1.0  # Pixel width for edges on ghosted instances (if ghost_edges)
    selection_outline_color: ColorRGBA = (1.0, 1.0, 1.0, 1.0)  # White contour
    selection_outline_thickness: float = 2.0  # Hard outline width in pixels
    selection_glow_radius: float = 5.0  # Soft glow radius beyond the hard outline
    selection_glow_color: ColorRGBA = (0.6, 0.85, 1.0, 0.45)  # Pale blue glow
    inspection_alpha: float = 0.15  # Face opacity for selected instance in Inspection Mode (0.1–0.25)
    snap_marker_hover: ColorRGBA = (0.0, 1.0, 1.0, 1.0)  # Cyan for snap hover
    snap_marker_clicked: ColorRGBA = (1.0, 1.0, 1.0, 1.0)  # White for clicked points
    snap_marker_candidate: ColorRGBA = (0.0, 0.7, 0.7, 0.6)  # Dim cyan for candidate markers
    snap_marker_candidate_radius_px: float = 4.9  # Smaller crosshair for candidates
    pick_radius: int = 6  # AIS pixel tolerance when picking whole instances only
    pick_radius_edge: int = 6  # AIS pixel tolerance in instance topology mode (edges need more)
    pick_radius_vertex: int = 8  # With edge, max() sets AIS pixel tolerance in topology mode
    snap_radius_px: int = 20  # Snap target selection radius (SnapResolver)
    snap_radius_fallback_px: int = 40  # Fallback radius for distant POIs (e.g. large face surface center)
    lock_radius_px: int = 40  # Hover-lock retention radius (SnapResolver)
    # Measurement snap / POI hover tint — SHIFT hover cross and any non-vertex
    # snap cross use this color. Matches the generic hover orange palette so
    # the user reads every "about to commit" marker (vertex cross, face
    # boundary, edge halo, instance outline, measurement snap cross) as the
    # same interaction layer. Warm orange (same hue as
    # ``hover_vertex_dot_fill``) keeps the cross readable against both dark
    # and light surfaces.
    measurement_hover: ColorRGBA = (1.00, 0.78, 0.20, 1.00)
    measurement_hover_arm_px: float = 7.0
    measurement_selected_arm_px: float = 10.5
    measurement_alternate: ColorRGBA = (0.88, 0.96, 1.0, 1.0)
    measurement_alternate_line_px: float = 2.1
    measurement_alternate_arm_px: float = 5.6
    # SHIFT + edge/face surface center POI: orange wire on the owning edge or
    # face boundary, matching the hover palette so the POI hint reads as part
    # of the same "hover" layer as the cross that accompanies it.
    measurement_shift_poi_owner_line: ColorRGBA = (1.00, 0.60, 0.12, 1.00)
    measurement_shift_poi_owner_line_px: float = 2.25
    measurement_poi_screen_threshold_px: float = 9.0
    measurement_poi_marker_arm_px: float = 6.3
    measurement_poi_marker_hover_arm_px: float = 8.4
    # Committed distance measurement dimension (line/arrows = black world-space, text = black billboard).
    measurement_dim_line_color: ColorRGBA = (0.05, 0.05, 0.05, 1.0)
    measurement_dim_line_px: float = 2.0
    measurement_dim_text_color: ColorRGBA = (0.05, 0.05, 0.05, 1.0)
    measurement_dim_text_height_px: float = 32.0
    measurement_dim_arrow_length_px: float = 18.0
    measurement_dim_arrow_half_width_px: float = 3.2
    """Half of the arrow base width in px; paired with ``arrow_length_px`` this gives a
    drawing-style arrow with ~20° included angle (``2·atan(3.2/18) ≈ 20°``)."""
    measurement_dim_short_threshold_px: float = 70.0
    """Screen-length (px) below which arrows flip outward and the label snaps beside one arrow."""
    measurement_dim_text_offset_px: float = 14.0
    """Perpendicular screen offset (px) of the text from the dimension line (midpoint case)."""
    measurement_committed_anchor_color: ColorRGBA = (0.05, 0.05, 0.05, 1.0)
    """Color of the anchor markers kept on screen after a measurement is committed.
    Kept black (matching the dim line) so the whole annotation reads as one object
    rather than competing with the green active-selection color."""
    measurement_committed_anchor_arm_px: float = 5.25
    """Half-arm of the POI cross for committed-measurement anchors (≈75% of the
    active-pick arm ``measurement_selected_arm_px=7.0``). Smaller = "reference marker",
    not "currently selected"."""
    measurement_committed_anchor_line_px: float = 1.6
    """Line width of committed-measurement anchor overlays (cross arms, edge / face
    boundary wires). Thinner than the active topology wire so it reads as annotation."""
    measurement_dim_extension_line_color: ColorRGBA = (0.05, 0.05, 0.05, 1.0)
    """Color of projected-dimension extension lines (from the original picks to the
    axis-aligned dim line). Same black as the main dim line so the annotation reads as
    one object."""
    measurement_dim_extension_line_px: float = 1.0
    """Line width (px) for projected-dim extension lines. Thinner than the main dim
    line so the dim reads as the primary geometry and the extensions as connectors."""
    measurement_dim_extension_gap_px: float = 6.0
    """Screen-space gap (px) between the *edge* of the pick cross and the start of
    the extension line. Matches mechanical-drawing convention — the extension line
    does not touch the feature, leaving a small visual breather. Measured from the
    outside of the cross (not the center), so changing the cross arm length does not
    change the apparent gap."""
    measurement_dim_extension_overshoot_px: float = 6.0
    """Screen-space overshoot (px) of the extension line past the dim line. The
    extension runs slightly beyond the arrow so it reads as a drawing-style
    extension line rather than a connector that stops at the dim line."""
    measurement_dim_hit_tolerance_px: float = 6.0
    """Screen-space tolerance (px) for hit-testing a committed measurement. Clicks
    within this distance of the dim line / arrows / text anchor are treated as
    "cycle projection on this measurement" instead of starting a new pick."""


class ViewerMeshConfig(StrictBaseModel):
    """Default mesh surface appearance."""

    diffuse_color: ColorRGBA = (0.35, 0.55, 0.88, 1.0)  # Steel blue


class ViewerSectionConfig(StrictBaseModel):
    """Sectioning (cutting-plane) presentation.

    Applied by :class:`OccViewerSectionMixin` when it creates and
    updates ``Graphic3d_ClipPlane`` handles. Colors are RGBA floats in
    [0, 1]; pixel widths are device-independent.
    """

    # Cap = the filled "cut" surface inside the solid. Rendered by OCCT
    # from the clip plane's own material, not the part material. Warm
    # coral — light enough to stay readable against most part colours,
    # distinct enough to signal "this is a cross-section, not a real
    # face". Deliberately avoids saturated red, which lights poorly
    # under Phong shading and reads as nearly black on dark parts.
    cap_color: ColorRGBA = (1.0, 0.62, 0.55, 1.0)      # warm coral
    cap_hatch_on: bool = True                          # Fusion-style hatch fill
    # Per-edge boolean work dominates large assemblies — turn hatch off via
    # ``cap_hatch_on`` before tuning thread counts (much cheaper savings).

    # Plane preview = translucent ghost rectangle sized to the model's
    # footprint *on the cut plane* (bbox corners projected onto the
    # plane's u/v axes), so an oblique cut through a thin part stays
    # compact instead of exploding to the world-axis bbox. Very
    # transparent (alpha ≈ 0.20) so the model underneath reads through.
    preview_color: ColorRGBA = (0.15, 0.65, 0.90, 0.20)
    preview_border_color: ColorRGBA = (0.10, 0.55, 0.80, 0.90)
    preview_border_px: float = 1.8
    # Total padding fraction applied to the plane-local bbox footprint.
    # 0.20 → 10 % overhang on each u/v side (total edge = 1.2 × the
    # projected footprint), i.e. the plane is ~20 % larger than the
    # part's cross-section exactly at the cut.
    preview_scale: float = 0.20

    # Default offset when a face plane is picked — 0 means "exactly on
    # the face". The panel spinner uses this as its reset value.
    default_offset_mm: float = 0.0


class ViewerBackgroundConfig(StrictBaseModel):
    """Screen-space vertical gradient background (sky to ground).

    Rendered as a full-screen quad in clip space — fixed on screen
    regardless of camera orientation or zoom.
    """

    sky_color: ColorRGBA = (0.82, 0.84, 0.88, 1.0)
    ground_color: ColorRGBA = (0.95, 0.95, 0.96, 1.0)


class ViewerConfig(StrictBaseModel):
    """Top-level viewer configuration grouping all visual subsystems."""

    graphics: ViewerGraphicsConfig = Field(default_factory=ViewerGraphicsConfig)
    camera: ViewerCameraConfig = Field(default_factory=ViewerCameraConfig)
    lighting: ViewerLightingConfig = Field(default_factory=ViewerLightingConfig)
    shadow: ViewerShadowConfig = Field(default_factory=ViewerShadowConfig)
    ssao: ViewerSSAOConfig = Field(default_factory=ViewerSSAOConfig)
    grid: ViewerGridConfig = Field(default_factory=ViewerGridConfig)
    origin_axes: ViewerOriginAxesConfig = Field(default_factory=ViewerOriginAxesConfig)
    gizmo: ViewerGizmoConfig = Field(default_factory=ViewerGizmoConfig)
    edges: ViewerEdgesConfig = Field(default_factory=ViewerEdgesConfig)
    hlr: ViewerHLRConfig = Field(default_factory=ViewerHLRConfig)
    highlight: ViewerHighlightConfig = Field(default_factory=ViewerHighlightConfig)
    mesh: ViewerMeshConfig = Field(default_factory=ViewerMeshConfig)
    background: ViewerBackgroundConfig = Field(default_factory=ViewerBackgroundConfig)
    section: ViewerSectionConfig = Field(default_factory=ViewerSectionConfig)


class CadConfig(StrictBaseModel):
    """OpenCascade tessellation and demo geometry parameters."""

    linear_deflection: float = 0.5  # Mesh chordal tolerance for general shapes (mm)
    linear_deflection_sphere: float = 0.3  # Tighter tolerance for spheres
    linear_deflection_step: float = 0.1  # Tolerance used when loading STEP files
    linear_deflection_iges: float = 0.1  # Tolerance used when loading IGES files
    box_dims: Dimensions3 = (100.0, 100.0, 100.0)  # Demo box size
    sphere_radius: float = 60.0  # Demo sphere radius
    sphere_center: Point3 = (0.0, 0.0, 0.0)
    pyramid_dims: Dimensions3 = (100.0, 100.0, 100.0)  # Demo pyramid size
    pyramid_ltx: float = 0.0  # Pyramid lateral offset


class AdapterConfig(StrictBaseModel):
    """B-Rep edge discretisation settings."""

    samples_per_edge: int = 20  # Number of polyline points per curved edge


class SceneGridConfig(StrictBaseModel):
    """Grid layout for batch-placing multiple models in the scene."""

    rows: int = 100
    cols: int = 100
    spacing_mm: float = 200.0  # Distance between grid cells


class AppConfig(StrictBaseModel):
    """Root application configuration.

    Aggregates viewer, CAD, adapter, and scene settings.  Extra keys
    are forbidden to catch typos early.
    """

    step_path: str = ""  # Path to a STEP file to load on startup
    use_grid: bool = False  # Arrange loaded models in a grid layout
    default_demo: bool = True  # Show built-in demo geometry when no file is loaded

    viewer: ViewerConfig = Field(default_factory=ViewerConfig)
    cad: CadConfig = Field(default_factory=CadConfig)
    adapter: AdapterConfig = Field(default_factory=AdapterConfig)
    scene_grid: SceneGridConfig = Field(default_factory=SceneGridConfig)

    model_config = {"extra": "forbid"}


def load_config(env_prefix: str = "OLP_") -> AppConfig:
    cfg = AppConfig()
    if step := os.environ.get(f"{env_prefix}STEP_PATH"):
        cfg.step_path = step.strip().strip('"').strip("'")
    return cfg
