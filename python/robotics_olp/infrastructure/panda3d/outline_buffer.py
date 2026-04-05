"""Screen-space selection outline via mask buffer + edge-detection composite.

Renders selected instances as white silhouettes to an auxiliary mask
buffer, then composites a constant-width contour over the main render
using an in-scene full-screen NDC quad with edge-detection.

Architecture
------------
1. **Mask buffer** – A secondary offscreen buffer with its own camera
   (``OUTLINE_CAMERA_MASK``).  The camera uses tag-state overrides:
   mesh nodes tagged ``"outline" = "on"`` render solid white; all
   other geometry is discarded via ``setInitialState``.

2. **Composite overlay** – A full-screen quad in NDC space attached to
   ``render`` with ``setBin("fixed", 60)`` so it draws after the 3D
   scene.  Its vertex shader bypasses the MVP (``gl_Position =
   p3d_Vertex``) and computes UVs from position — the same proven
   technique used by the background gradient quad.

The mask camera is parented to ``render`` and has its transform
copied from the main camera each frame via ``setTransform``.

The mask texture may be padded to power-of-2 by the driver, so the
composite shader uses ``u_tex_scale`` to map screen UVs to the
actually-used portion of the texture.
"""

from __future__ import annotations

import array as _array

from panda3d.core import (
    AntialiasAttrib,
    Camera,
    ColorBlendAttrib,
    DepthTestAttrib,
    DepthWriteAttrib,
    FrameBufferProperties,
    Geom,
    GeomEnums,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GraphicsEngine,
    GraphicsOutput,
    GraphicsPipe,
    LColor,
    LVecBase2f,
    Lens,
    NodePath,
    OmniBoundingVolume,
    RenderState,
    Shader,
    ShaderAttrib,
    Texture,
    TransparencyAttrib,
    Vec4,
    WindowProperties,
)

from robotics_olp.config.models import ViewerHighlightConfig
from robotics_olp.infrastructure.panda3d.pick_buffer import (
    MAIN_CAMERA_MASK,
    OUTLINE_CAMERA_MASK,
    PICK_CAMERA_MASK,
)
from robotics_olp.infrastructure.panda3d.shaders import (
    OUTLINE_COMPOSITE_FRAG,
    OUTLINE_COMPOSITE_VERT,
    OUTLINE_DISCARD_FRAG,
    OUTLINE_MASK_FRAG,
    OUTLINE_MASK_VERT,
)


class OutlineBuffer:
    """Screen-space outline rendered via mask buffer + edge-detection composite."""

    def __init__(
        self,
        engine: GraphicsEngine,
        pipe: GraphicsPipe,
        host: GraphicsOutput,
        render: NodePath,
        main_lens: Lens,
        width: int,
        height: int,
        config: ViewerHighlightConfig,
    ) -> None:
        self._engine = engine
        self._pipe = pipe
        self._lens = main_lens
        self._width = width
        self._height = height
        self._config = config
        self._active = False

        self._render = render
        self._cam_np = self._make_outline_camera(render)
        self._mask_buffer, self._mask_tex = self._make_mask_buffer(host, width, height)
        self._overlay_card = self._setup_composite(render, width, height)

        self._mask_buffer.setActive(False)
        self._overlay_card.stash()

    # -- construction helpers ------------------------------------------------

    def _make_outline_camera(self, render: NodePath) -> NodePath:
        cam_node = Camera("outline_mask_cam")
        cam_node.setLens(self._lens)
        cam_node.setCameraMask(OUTLINE_CAMERA_MASK)

        mask_shader = Shader.make(Shader.SL_GLSL, OUTLINE_MASK_VERT, OUTLINE_MASK_FRAG)
        tag_attrib = ShaderAttrib.make(mask_shader, 100)
        tag_state = RenderState.makeEmpty()
        tag_state = tag_state.setAttrib(tag_attrib)
        tag_state = tag_state.setAttrib(TransparencyAttrib.make(TransparencyAttrib.MNone))
        tag_state = tag_state.setAttrib(AntialiasAttrib.make(AntialiasAttrib.MNone))
        tag_state = tag_state.setAttrib(DepthTestAttrib.make(DepthTestAttrib.MLessEqual))
        tag_state = tag_state.setAttrib(DepthWriteAttrib.make(DepthWriteAttrib.MOn))
        cam_node.setTagStateKey("outline")
        cam_node.setTagState("on", tag_state)

        discard_shader = Shader.make(Shader.SL_GLSL, OUTLINE_MASK_VERT, OUTLINE_DISCARD_FRAG)
        initial_attrib = ShaderAttrib.make(discard_shader, 100)
        initial_state = RenderState.makeEmpty()
        initial_state = initial_state.setAttrib(initial_attrib)
        initial_state = initial_state.setAttrib(TransparencyAttrib.make(TransparencyAttrib.MNone))
        initial_state = initial_state.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MNone))
        initial_state = initial_state.setAttrib(AntialiasAttrib.make(AntialiasAttrib.MNone))
        cam_node.setInitialState(initial_state)

        cam_np = render.attachNewNode(cam_node)
        return cam_np

    def _make_mask_buffer(
        self, host: GraphicsOutput, width: int, height: int,
    ) -> tuple[GraphicsOutput, Texture]:
        fb = FrameBufferProperties()
        fb.setRgbColor(True)
        fb.setColorBits(8)
        fb.setAlphaBits(0)
        fb.setDepthBits(24)
        fb.setMultisamples(0)
        fb.setSrgbColor(False)

        buf: GraphicsOutput = self._engine.makeOutput(
            self._pipe,
            "outline_mask_buffer",
            -10,
            fb,
            WindowProperties.size(width, height),
            GraphicsPipe.BFRefuseWindow,
            host.getGsg(),
            host,
        )
        buf.setClearColor(LColor(0, 0, 0, 1))
        buf.setClearColorActive(True)
        buf.setClearDepthActive(True)

        tex = Texture("outline_mask_tex")
        tex.setFormat(Texture.FRgba8)
        tex.setWrapU(Texture.WMClamp)
        tex.setWrapV(Texture.WMClamp)
        buf.addRenderTexture(tex, GraphicsOutput.RTMBindOrCopy, GraphicsOutput.RTPColor)

        dr = buf.makeDisplayRegion()
        dr.setCamera(self._cam_np)

        return buf, tex

    def _tex_scale(self) -> LVecBase2f:
        """Ratio of buffer pixels to texture texels (handles power-of-2 padding)."""
        tex_w = max(self._mask_tex.getXSize(), 1)
        tex_h = max(self._mask_tex.getYSize(), 1)
        buf_w = self._mask_buffer.getXSize()
        buf_h = self._mask_buffer.getYSize()
        return LVecBase2f(buf_w / tex_w, buf_h / tex_h)

    def _setup_composite(
        self, render: NodePath, width: int, height: int,
    ) -> NodePath:
        """Build an NDC full-screen quad (same technique as the BG gradient)."""
        vformat = GeomVertexFormat.getV3()
        vdata = GeomVertexData("outline_quad", vformat, GeomEnums.UHStatic)
        vdata.uncleanSetNumRows(4)
        positions = _array.array("f", [
            -1.0, -1.0, 0.0,
             1.0, -1.0, 0.0,
             1.0,  1.0, 0.0,
            -1.0,  1.0, 0.0,
        ])
        memoryview(vdata.modifyArray(0)).cast("B").cast("f")[:] = positions

        tris = GeomTriangles(GeomEnums.UHStatic)
        tris.addVertices(0, 1, 2)
        tris.addVertices(0, 2, 3)

        geom = Geom(vdata)
        geom.addPrimitive(tris)
        node = GeomNode("outline_card")
        node.addGeom(geom)
        node.setBounds(OmniBoundingVolume())
        node.setFinal(True)

        card_np = render.attachNewNode(node)
        composite_shader = Shader.make(
            Shader.SL_GLSL, OUTLINE_COMPOSITE_VERT, OUTLINE_COMPOSITE_FRAG,
        )
        card_np.setShader(composite_shader, 10)
        card_np.setShaderInput("u_mask_tex", self._mask_tex)
        card_np.setShaderInput("u_outline_color", Vec4(*self._config.selection_outline_color))
        card_np.setShaderInput("u_thickness_px", float(self._config.selection_outline_thickness))
        card_np.setShaderInput("u_glow_color", Vec4(*self._config.selection_glow_color))
        card_np.setShaderInput("u_glow_radius", float(self._config.selection_glow_radius))
        card_np.setShaderInput("u_viewport_size", LVecBase2f(width, height))
        card_np.setShaderInput("u_tex_scale", self._tex_scale())
        card_np.setTransparency(TransparencyAttrib.MAlpha)
        card_np.setDepthTest(False)
        card_np.setDepthWrite(False)
        card_np.setLightOff(10)
        card_np.setBin("fixed", 60)
        card_np.show(MAIN_CAMERA_MASK)
        card_np.hide(PICK_CAMERA_MASK)
        card_np.hide(OUTLINE_CAMERA_MASK)

        return card_np

    # -- public API ----------------------------------------------------------

    def sync_camera(self, main_cam: NodePath) -> None:
        """Copy the actual Camera node's world transform relative to render."""
        self._cam_np.setTransform(self._render, main_cam.getTransform(self._render))

    def set_active(self, active: bool) -> None:
        """Enable/disable the outline. Disable when nothing is selected."""
        if active == self._active:
            return
        self._active = active
        self._mask_buffer.setActive(active)
        if active:
            self._overlay_card.unstash()
        else:
            self._overlay_card.stash()

    def resize(self, host: GraphicsOutput, width: int, height: int) -> None:
        if width == self._width and height == self._height:
            return
        self._width = width
        self._height = height

        self._engine.removeWindow(self._mask_buffer)
        self._mask_buffer, self._mask_tex = self._make_mask_buffer(host, width, height)

        self._overlay_card.setShaderInput("u_mask_tex", self._mask_tex)
        self._overlay_card.setShaderInput("u_viewport_size", LVecBase2f(width, height))
        self._overlay_card.setShaderInput("u_tex_scale", self._tex_scale())

        self._mask_buffer.setActive(self._active)

    def update_lens(self, lens: Lens) -> None:
        self._lens = lens
        cam_node: Camera = self._cam_np.node()  # type: ignore[assignment]
        cam_node.setLens(lens)

    def destroy(self) -> None:
        if self._mask_buffer is not None:
            self._engine.removeWindow(self._mask_buffer)
            self._mask_buffer = None
        if self._cam_np is not None:
            self._cam_np.removeNode()
            self._cam_np = None
        if self._overlay_card is not None:
            self._overlay_card.removeNode()
            self._overlay_card = None
