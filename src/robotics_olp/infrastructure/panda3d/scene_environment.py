"""Scene environment setup: lighting, grid, origin axes, background gradient, SSAO.

All functions are called once during viewer initialisation.  They receive
the Panda3D ``render`` NodePath and the relevant config section as arguments.
"""

from __future__ import annotations

import array
from typing import TYPE_CHECKING, Callable

from panda3d.core import (
    AmbientLight,
    DirectionalLight,
    Geom,
    GeomEnums,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    NodePath,
    OmniBoundingVolume,
    Shader,
    TransparencyAttrib,
    Vec4,
)

from robotics_olp.config.models import (
    ViewerBackgroundConfig,
    ViewerConfig,
    ViewerGridConfig,
    ViewerLightingConfig,
    ViewerOriginAxesConfig,
)
from robotics_olp.core_types import Point3
from robotics_olp.infrastructure.panda3d.assembly_renderer import build_edge_geom
from robotics_olp.infrastructure.panda3d.pick_buffer import (
    MAIN_CAMERA_MASK,
    PICK_CAMERA_MASK,
)

if TYPE_CHECKING:
    from direct.filter.CommonFilters import CommonFilters
    from panda3d.core import GraphicsOutput

    ApplyEdgeShaderFn = Callable[[NodePath, float, tuple[float, ...]], None]


def setup_lighting(
    render: NodePath,
    camera: NodePath,
    config: ViewerLightingConfig,
) -> NodePath:
    """Create a three-point lighting rig plus ambient and headlight.

    Returns the key-light NodePath (needed for shadow setup).
    """
    L = config

    ambient = AmbientLight("ambient")
    ambient.setColor(L.ambient_color)
    render.setLight(render.attachNewNode(ambient))

    headlight = DirectionalLight("headlight")
    headlight.setColor(Vec4(*L.headlight_color))
    render.setLight(camera.attachNewNode(headlight))

    dlight = DirectionalLight("dlight")
    dlight.setColor(Vec4(*L.key_color))
    dlight_np = render.attachNewNode(dlight)
    dlight_np.setHpr(*L.key_hpr)
    render.setLight(dlight_np)

    fill_light = DirectionalLight("fill")
    fill_light.setColor(Vec4(*L.fill_color))
    fill_np = render.attachNewNode(fill_light)
    fill_np.setHpr(*L.fill_hpr)
    render.setLight(fill_np)

    rim_light = DirectionalLight("rim")
    rim_light.setColor(Vec4(*L.rim_color))
    rim_np = render.attachNewNode(rim_light)
    rim_np.setHpr(*L.rim_hpr)
    render.setLight(rim_np)

    return dlight_np


def setup_graphics_enhancements(
    render: NodePath,
    buffer: GraphicsOutput,
    cam: NodePath,
    cam_target: NodePath,
    dlight_np: NodePath,
    config: ViewerConfig,
) -> CommonFilters | None:
    """Enable shadows, shader-auto, and SSAO.  Returns the CommonFilters
    instance (if SSAO is active) so the viewer can hold a reference."""
    from direct.filter.CommonFilters import CommonFilters

    S = config.shadow
    if S.enabled:
        dlight = dlight_np.node()
        dlight.setShadowCaster(True, S.resolution, S.resolution)
        lens = dlight.getLens()
        lens.setFilmSize(S.film_size, S.film_size)
        lens.setNearFar(*S.near_far)
        dlight_np.setPos(*S.light_pos)
        dlight_np.lookAt(cam_target)

    render.setShaderAuto()

    filters: CommonFilters | None = None
    if config.ssao.enabled:
        filters = CommonFilters(buffer, cam)
        ao = config.ssao
        filters.setAmbientOcclusion(
            numsamples=ao.numsamples,
            radius=ao.radius,
            amount=ao.amount,
            strength=ao.strength,
            falloff=ao.falloff,
        )
        filters.setGammaAdjust(ao.gamma)

    return filters


def add_grid(
    render: NodePath,
    config: ViewerGridConfig,
    apply_edge_shader: ApplyEdgeShaderFn,
) -> None:
    """Draw a ground-plane reference grid in the XY plane."""
    G = config
    half = G.size // 2

    minor_lines: list[list[Point3]] = []
    major_lines: list[list[Point3]] = []
    for x in range(-half, half + G.step, G.step):
        line: list[Point3] = [(x, -half, 0), (x, half, 0)]
        (major_lines if x % G.major_step == 0 else minor_lines).append(line)
    for y in range(-half, half + G.step, G.step):
        line = [(-half, y, 0), (half, y, 0)]
        (major_lines if y % G.major_step == 0 else minor_lines).append(line)

    grid = render.attachNewNode("grid")
    for lines, color in [(minor_lines, G.minor_color), (major_lines, G.major_color)]:
        node = build_edge_geom(lines)
        if node is None:
            continue
        np_ = grid.attachNewNode(node)
        apply_edge_shader(np_, G.line_thickness, color)
    grid.setDepthWrite(False)
    grid.setBin("fixed", 0)
    grid.show(MAIN_CAMERA_MASK)
    grid.hide(PICK_CAMERA_MASK)


def add_origin_axes(
    render: NodePath,
    config: ViewerOriginAxesConfig,
    apply_edge_shader: ApplyEdgeShaderFn,
) -> None:
    """Draw RGB axis indicators at the world origin."""
    A = config
    axes_np = render.attachNewNode("origin_axes")
    for line, color in [
        ([(0, 0, 0), (A.length, 0, 0)], A.x_color),
        ([(0, 0, 0), (0, A.length, 0)], A.y_color),
        ([(0, 0, 0), (0, 0, A.length)], A.z_color),
    ]:
        node = build_edge_geom([line])
        if node is None:
            continue
        np_ = axes_np.attachNewNode(node)
        apply_edge_shader(np_, A.thickness, color)
    axes_np.setDepthWrite(False)
    axes_np.setBin("fixed", 30)
    axes_np.show(MAIN_CAMERA_MASK)
    axes_np.hide(PICK_CAMERA_MASK)


def add_gradient_background(
    render: NodePath,
    config: ViewerBackgroundConfig,
) -> None:
    """Screen-space gradient quad — fixed on screen regardless of camera."""
    from robotics_olp.infrastructure.panda3d.shaders import BG_FRAG, BG_VERT

    B = config

    vformat = GeomVertexFormat.getV3()
    vdata = GeomVertexData("bg_quad", vformat, GeomEnums.UHStatic)
    vdata.uncleanSetNumRows(4)
    positions = array.array("f", [
        -1.0, -1.0, 1.0,
         1.0, -1.0, 1.0,
         1.0,  1.0, 1.0,
        -1.0,  1.0, 1.0,
    ])
    memoryview(vdata.modifyArray(0)).cast("B").cast("f")[:] = positions

    tris = GeomTriangles(GeomEnums.UHStatic)
    tris.addVertices(0, 1, 2)
    tris.addVertices(0, 2, 3)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode("bg_quad")
    node.addGeom(geom)
    node.setBounds(OmniBoundingVolume())
    node.setFinal(True)

    bg_np = render.attachNewNode(node)
    bg_np.setShader(Shader.make(Shader.SL_GLSL, BG_VERT, BG_FRAG), 10)
    bg_np.setShaderInput("u_sky_color", Vec4(*B.sky_color))
    bg_np.setShaderInput("u_ground_color", Vec4(*B.ground_color))
    bg_np.setLightOff(10)
    bg_np.setBin("background", 0)
    bg_np.setDepthWrite(False)
    bg_np.setDepthTest(False)
    bg_np.show(MAIN_CAMERA_MASK)
    bg_np.hide(PICK_CAMERA_MASK)


def create_ground_shadow(render: NodePath) -> NodePath:
    """Create a soft oval shadow quad that can be positioned below the model."""
    from robotics_olp.infrastructure.panda3d.shaders import (
        GROUND_SHADOW_FRAG,
        GROUND_SHADOW_VERT,
    )

    vformat = GeomVertexFormat.getV3t2()
    vdata = GeomVertexData("shadow_quad", vformat, GeomEnums.UHStatic)
    vdata.uncleanSetNumRows(4)
    buf = array.array("f", [
        -1.0, -1.0, 0.0,  0.0, 0.0,
         1.0, -1.0, 0.0,  1.0, 0.0,
         1.0,  1.0, 0.0,  1.0, 1.0,
        -1.0,  1.0, 0.0,  0.0, 1.0,
    ])
    memoryview(vdata.modifyArray(0)).cast("B").cast("f")[:] = buf

    tris = GeomTriangles(GeomEnums.UHStatic)
    tris.addVertices(0, 1, 2)
    tris.addVertices(0, 2, 3)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode("ground_shadow")
    node.addGeom(geom)

    shadow_np = render.attachNewNode(node)
    shadow_np.setShader(
        Shader.make(Shader.SL_GLSL, GROUND_SHADOW_VERT, GROUND_SHADOW_FRAG), 10,
    )
    shadow_np.setLightOff(10)
    shadow_np.setTransparency(TransparencyAttrib.MAlpha)
    shadow_np.setDepthWrite(False)
    shadow_np.setBin("transparent", 5)
    shadow_np.show(MAIN_CAMERA_MASK)
    shadow_np.hide(PICK_CAMERA_MASK)
    shadow_np.hide()
    return shadow_np
