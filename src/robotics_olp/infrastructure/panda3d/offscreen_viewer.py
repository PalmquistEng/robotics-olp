"""Offscreen Panda3D viewer: renders to a RAM-backed texture, no on-screen window.

Qt displays each frame as a QImage.  No Cocoa NSView, no embedding, no
window-system interaction — Panda only touches the GPU and copies pixels
back to RAM.
"""

from __future__ import annotations

import array
import math
from math import cos, pi, sin
from uuid import UUID

from direct.filter.CommonFilters import CommonFilters
from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AmbientLight,
    AntialiasAttrib,
    BillboardEffect,
    CompassEffect,
    DirectionalLight,
    FrameBufferProperties,
    Geom,
    GeomEnums,
    GeomNode,
    GeomTriangles,
    GeomVertexArrayFormat,
    GeomVertexData,
    GeomVertexFormat,
    GraphicsOutput,
    GraphicsPipe,
    InternalName,
    LVecBase2f,
    NodePath,
    OmniBoundingVolume,
    Point3,
    Shader,
    Texture,
    TransparencyAttrib,
    Vec3,
    Vec4,
    WindowProperties,
)
from PySide6.QtGui import QImage

from robotics_olp.app.config.models import ViewerConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.infrastructure.panda3d.assembly_renderer import (
    PandaAssemblyRenderer,
    build_edge_geom,
)
from robotics_olp.infrastructure.panda3d.shaders import EDGE_FRAG, EDGE_VERT
from robotics_olp.infrastructure.panda3d.pick_buffer import (
    MAIN_CAMERA_MASK,
    PICK_CAMERA_MASK,
    PickBuffer,
)
from robotics_olp.core_types import Point3 as Pt3
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.infrastructure.panda3d.pick_registry import PickRegistry


class OffscreenPandaViewer(ShowBase):
    """Panda3D viewer that renders to an offscreen buffer.

    Produces QImage frames on demand via :meth:`get_qimage`.  No on-screen
    window, so all Cocoa/X11/Win32 embedding issues are eliminated.

    Camera is controlled via :meth:`orbit`, :meth:`pan`, :meth:`zoom`
    (called by the Qt viewport widget in response to mouse events).
    """

    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        config: ViewerConfig | None = None,
    ) -> None:
        self._config = config or ViewerConfig()
        self._width = width
        self._height = height

        ShowBase.__init__(self, windowType="offscreen")

        self._create_render_buffer(width, height)

        c = self._config.camera
        self.camLens.setFov(c.fov)
        self.camLens.setNearFar(c.near, c.far)
        self.render.setAntialias(AntialiasAttrib.MAuto)
        self.render.setShaderInput("u_viewport_size", LVecBase2f(width, height))

        self.cam.node().setCameraMask(MAIN_CAMERA_MASK)

        self.disableMouse()

        self.cam_target = self.render.attachNewNode("cam_target")
        self.cam_target.setPos(0, 0, c.cam_target_z)
        self.cam_distance = c.cam_distance
        self.cam_pitch = c.cam_pitch
        self.cam_yaw = c.cam_yaw

        self.add_gradient_background()
        self._setup_lighting()
        self.add_grid()
        self.add_origin_axes()
        self._setup_graphics_enhancements()
        self.update_camera()

        self._assembly_container: NodePath = self.render.attachNewNode("assembly")
        self._assembly_container.setShaderInput("u_pick_mode", 0)
        self._assembly_container.setShaderInput("u_point_size", 1.0)

        self._hover_highlight_np: NodePath = self.render.attachNewNode("hover_highlight")
        self._hover_highlight_np.show(MAIN_CAMERA_MASK)
        self._hover_highlight_np.hide(PICK_CAMERA_MASK)
        self._hover_instance_id: UUID | None = None

        self._selection_highlight_np: NodePath = self.render.attachNewNode("selection_highlight")
        self._selection_highlight_np.show(MAIN_CAMERA_MASK)
        self._selection_highlight_np.hide(PICK_CAMERA_MASK)
        self._selection_instance_id: UUID | None = None

        self._assembly: Assembly | None = None
        self._instance_cache: dict[UUID, ComponentInstance] = {}
        self._highlight_geom_cache: dict[tuple[UUID, str, int], GeomNode] = {}

        self._pick_registry = PickRegistry()
        self._renderer = PandaAssemblyRenderer(config=self._config)
        self._renderer.set_pick_registry(self._pick_registry)

        self._pick_buffer = PickBuffer(
            engine=self.graphicsEngine,
            pipe=self.pipe,
            host=self._buffer,
            render=self.render,
            main_lens=self.camLens,
            width=width,
            height=height,
        )

    # -- Offscreen buffer --------------------------------------------------

    def _create_render_buffer(self, width: int, height: int) -> None:
        self._fb_props = FrameBufferProperties()
        self._fb_props.setRgbColor(True)
        self._fb_props.setDepthBits(24)
        self._fb_props.setAlphaBits(8)

        self._buffer: GraphicsOutput = self.graphicsEngine.makeOutput(
            self.pipe,
            "render_buffer",
            -2,
            self._fb_props,
            WindowProperties.size(width, height),
            GraphicsPipe.BFRefuseWindow,
            self.win.getGsg(),
            self.win,
        )

        self._render_texture = Texture()
        self._buffer.addRenderTexture(
            self._render_texture,
            GraphicsOutput.RTMCopyRam,
            GraphicsOutput.RTPColor,
        )

        dr = self._buffer.makeDisplayRegion()
        dr.setCamera(self.cam)
        for i in range(self.win.getNumDisplayRegions()):
            self.win.getDisplayRegion(i).setActive(False)

    def resize_offscreen(self, width: int, height: int) -> None:
        """Recreate the offscreen buffer at a new size.

        GraphicsBuffer has no requestProperties — we must tear down and
        rebuild.
        """
        if width == self._width and height == self._height:
            return
        self._width = width
        self._height = height

        self.graphicsEngine.removeWindow(self._buffer)

        self._buffer = self.graphicsEngine.makeOutput(
            self.pipe,
            "render_buffer",
            -2,
            self._fb_props,
            WindowProperties.size(width, height),
            GraphicsPipe.BFRefuseWindow,
            self.win.getGsg(),
            self.win,
        )

        self._render_texture = Texture()
        self._buffer.addRenderTexture(
            self._render_texture,
            GraphicsOutput.RTMCopyRam,
            GraphicsOutput.RTPColor,
        )

        dr = self._buffer.makeDisplayRegion()
        dr.setCamera(self.cam)

        self.camLens.setAspectRatio(width / max(height, 1))
        self.render.setShaderInput("u_viewport_size", LVecBase2f(width, height))

        self._pick_buffer.resize(self._buffer, width, height)

    def get_qimage(self) -> QImage | None:
        """Render one frame and return it as a QImage (BGRA, top-to-bottom)."""
        self.taskMgr.step()
        self.graphicsEngine.renderFrame()

        ram = self._render_texture.getRamImage()
        if not ram:
            return None

        return QImage(
            bytes(ram),
            self._render_texture.getXSize(),
            self._render_texture.getYSize(),
            QImage.Format.Format_ARGB32
        ).mirrored()

    # -- Camera controls (driven by Qt mouse events) -----------------------

    def update_camera(self) -> None:
        rad_pitch = math.radians(self.cam_pitch)
        rad_yaw = math.radians(self.cam_yaw)
        x = self.cam_distance * cos(rad_pitch) * sin(rad_yaw)
        y = -self.cam_distance * cos(rad_pitch) * cos(rad_yaw)
        z = self.cam_distance * sin(rad_pitch)
        self.camera.setPos(
            self.cam_target.getX() + x,
            self.cam_target.getY() + y,
            self.cam_target.getZ() + z,
        )
        self.camera.lookAt(self.cam_target)

    def orbit(self, dx: float, dy: float) -> None:
        """Rotate camera around target.  *dx*/*dy* are normalised deltas."""
        self.cam_yaw -= dx * 200
        self.cam_pitch = max(-89, min(89, self.cam_pitch - dy * 200))
        self.update_camera()

    def pan(self, dx: float, dy: float) -> None:
        """Translate camera target.  *dx*/*dy* are normalised deltas."""
        mat = self.camera.getMat(self.render)
        right, up = mat.getRow3(0), mat.getRow3(2)
        scale = self.cam_distance * 0.2
        self.cam_target.setPos(
            self.cam_target.getPos() - right * dx * scale - up * dy * scale,
        )
        self.update_camera()

    def zoom(self, factor: float) -> None:
        """Multiply camera distance by *factor* (< 1 zooms in)."""
        self.cam_distance *= factor
        self.update_camera()

    # -- Lighting ----------------------------------------------------------

    def _setup_lighting(self) -> None:
        L = self._config.lighting
        ambient = AmbientLight("ambient")
        ambient.setColor(L.ambient_color)
        self.render.setLight(self.render.attachNewNode(ambient))

        headlight = DirectionalLight("headlight")
        headlight.setColor(Vec4(*L.headlight_color))
        self.render.setLight(self.camera.attachNewNode(headlight))

        dlight = DirectionalLight("dlight")
        dlight.setColor(Vec4(*L.key_color))
        dlight_np = self.render.attachNewNode(dlight)
        dlight_np.setHpr(*L.key_hpr)
        self.render.setLight(dlight_np)
        self._dlight_np = dlight_np

        fill_light = DirectionalLight("fill")
        fill_light.setColor(Vec4(*L.fill_color))
        fill_np = self.render.attachNewNode(fill_light)
        fill_np.setHpr(*L.fill_hpr)
        self.render.setLight(fill_np)

        rim_light = DirectionalLight("rim")
        rim_light.setColor(Vec4(*L.rim_color))
        rim_np = self.render.attachNewNode(rim_light)
        rim_np.setHpr(*L.rim_hpr)
        self.render.setLight(rim_np)

    def _setup_graphics_enhancements(self) -> None:
        S = self._config.shadow
        if S.enabled:
            dlight = self._dlight_np.node()
            dlight.setShadowCaster(True, S.resolution, S.resolution)
            lens = dlight.getLens()
            lens.setFilmSize(S.film_size, S.film_size)
            lens.setNearFar(*S.near_far)
            self._dlight_np.setPos(*S.light_pos)
            self._dlight_np.lookAt(self.cam_target)
        self.render.setShaderAuto()
        if self._config.ssao.enabled:
            self._filters = CommonFilters(self._buffer, self.cam)
            ao = self._config.ssao
            self._filters.setAmbientOcclusion(
                numsamples=ao.numsamples,
                radius=ao.radius,
                amount=ao.amount,
                strength=ao.strength,
                falloff=ao.falloff,
            )
            self._filters.setGammaAdjust(ao.gamma)

    # -- Grid & axes -------------------------------------------------------

    def _apply_edge_shader(
        self, np_: NodePath, thickness_px: float, color: tuple[float, ...],
    ) -> None:
        """Apply the GPU edge shader with all required uniforms set directly."""
        np_.setShader(Shader.make(Shader.SL_GLSL, EDGE_VERT, EDGE_FRAG), 2)
        np_.setShaderInput("u_thickness_px", thickness_px)
        np_.setShaderInput("u_color", Vec4(*color))
        np_.setShaderInput("u_viewport_size", LVecBase2f(self._width, self._height))
        np_.setLightOff(2)
        np_.setTwoSided(True)

    def add_grid(self) -> None:
        G = self._config.grid
        half = G.size // 2

        minor_lines: list[list[Pt3]] = []
        major_lines: list[list[Pt3]] = []
        for x in range(-half, half + G.step, G.step):
            line = [(x, -half, 0), (x, half, 0)]
            (major_lines if x % G.major_step == 0 else minor_lines).append(line)
        for y in range(-half, half + G.step, G.step):
            line = [(-half, y, 0), (half, y, 0)]
            (major_lines if y % G.major_step == 0 else minor_lines).append(line)

        grid = self.render.attachNewNode("grid")
        for lines, color in [(minor_lines, G.minor_color), (major_lines, G.major_color)]:
            node = build_edge_geom(lines)
            if node is None:
                continue
            np_ = grid.attachNewNode(node)
            self._apply_edge_shader(np_, G.line_thickness, color)
        grid.setDepthWrite(False)
        grid.setBin("fixed", 0)
        grid.show(MAIN_CAMERA_MASK)
        grid.hide(PICK_CAMERA_MASK)

    def add_origin_axes(self) -> None:
        A = self._config.origin_axes

        axes_np = self.render.attachNewNode("origin_axes")
        for line, color in [
            ([(0, 0, 0), (A.length, 0, 0)], A.x_color),
            ([(0, 0, 0), (0, A.length, 0)], A.y_color),
            ([(0, 0, 0), (0, 0, A.length)], A.z_color),
        ]:
            node = build_edge_geom([line])
            if node is None:
                continue
            np_ = axes_np.attachNewNode(node)
            self._apply_edge_shader(np_, A.thickness, color)
        axes_np.setDepthWrite(False)
        axes_np.setBin("fixed", 30)
        axes_np.show(MAIN_CAMERA_MASK)
        axes_np.hide(PICK_CAMERA_MASK)

    def add_gradient_background(self) -> None:
        B = self._config.background
        subdiv, offset = B.subdiv, B.offset
        sky_color, ground_color = B.sky_color, B.ground_color
        vertex_format = GeomVertexFormat()
        arr_fmt = GeomVertexArrayFormat()
        arr_fmt.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
        vertex_format.addArray(arr_fmt)
        arr_fmt_c = GeomVertexArrayFormat()
        arr_fmt_c.addColumn(InternalName.make("color"), 4, Geom.NTUint8, Geom.CColor)
        vertex_format.addArray(arr_fmt_c)
        vertex_format = GeomVertexFormat.registerFormat(vertex_format)
        vertex_data = GeomVertexData("bg_prism", vertex_format, GeomEnums.UHStatic)
        vertex_data.uncleanSetNumRows(4 + subdiv * 2)
        values = array.array("f", [-1000.0, -50.0, 86.6, 1000.0, -50.0, 86.6])
        offset_angle = pi / 1.5 * offset
        delta_angle = (pi / 0.75 - offset_angle * 2.0) / (subdiv + 1)
        for i in range(subdiv):
            angle = pi / 3.0 + offset_angle + delta_angle * (i + 1)
            y, z = -cos(angle) * 100.0, sin(angle) * 100.0
            values.extend([-1000.0, y, z, 1000.0, y, z])
        values.extend([-1000.0, -50.0, -86.6, 1000.0, -50.0, -86.6])
        memoryview(vertex_data.modifyArray(0)).cast("B").cast("f")[:] = values
        c1 = tuple(int(round(c * 255)) for c in sky_color)
        c2 = tuple(int(round(c * 255)) for c in ground_color)
        color_values = array.array("B", c1 * 2)
        x_interp = 0 if subdiv == 1 else 1
        s = subdiv - x_interp
        for i in range(subdiv):
            f1 = (subdiv - x_interp - i) / max(s, 1)
            f2 = 1.0 - f1
            interp = tuple(int(round(a * f1 + b * f2)) for a, b in zip(c1, c2))
            color_values.extend(interp * 2)
        color_values.extend(c2 * 2)
        memoryview(vertex_data.modifyArray(1)).cast("B")[:] = color_values
        tris = GeomTriangles(GeomEnums.UHStatic)
        indices = array.array("H", [0, 3, 1, 0, 2, 3])
        for i in range(subdiv + 1):
            j = i * 2
            indices.extend([j, 3 + j, 1 + j, j, 2 + j, 3 + j])
        j = (subdiv + 1) * 2
        indices.extend([j, 1, 1 + j, j, 0, 1])
        tris_array = tris.modifyVertices()
        tris_array.uncleanSetNumRows((subdiv + 3) * 6)
        memoryview(tris_array).cast("B").cast("H")[:] = indices
        geom = Geom(vertex_data)
        geom.addPrimitive(tris)
        node = GeomNode("bg_prism")
        node.addGeom(geom)
        node.setBounds(OmniBoundingVolume())
        prism = NodePath(node)
        prism.setLightOff(1)
        prism.setBin("background", 0)
        prism.setDepthWrite(False)
        prism.setDepthTest(False)
        pivot = self.render.attachNewNode("bg_pivot")
        pivot.setEffect(CompassEffect.make(self.camera, CompassEffect.PPos))
        prism.reparentTo(pivot)
        prism.setEffect(
            BillboardEffect.make(
                Vec3.up(), False, True, 0.0, NodePath(), Point3(0.0, -10.0, 0.0), False,
            ),
        )
        pivot.show(MAIN_CAMERA_MASK)
        pivot.hide(PICK_CAMERA_MASK)

    # -- Assembly ----------------------------------------------------------

    def load_assembly(self, assembly: Assembly) -> None:
        """Clear existing geometry and render a new assembly."""
        self._pick_registry.clear()
        self._clear_highlight(self._hover_highlight_np)
        self._clear_highlight(self._selection_highlight_np)
        self._assembly_container.removeNode()
        self._assembly_container = self.render.attachNewNode("assembly")
        self._assembly_container.setShaderInput("u_pick_mode", 0)
        self._assembly_container.setShaderInput("u_point_size", 1.0)
        self._renderer = PandaAssemblyRenderer(config=self._config)
        self._renderer.set_pick_registry(self._pick_registry)
        self._renderer.set_viewport_size(float(self._width), float(self._height))
        self._renderer.render_assembly(assembly, self._assembly_container)
        self._assembly = assembly
        self._instance_cache.clear()
        self._highlight_geom_cache.clear()
        self._cache_instances(assembly)

    def update_visibility(self, instance_id: UUID, visible: bool) -> None:
        """Show/hide a single component instance by id."""
        self._renderer.update_visibility(instance_id, visible)
        if not visible:
            if self._hover_instance_id == instance_id:
                self._clear_highlight(self._hover_highlight_np)
                self._hover_instance_id = None
            if self._selection_instance_id == instance_id:
                self._clear_highlight(self._selection_highlight_np)
                self._selection_instance_id = None

    # -- Picking -----------------------------------------------------------

    def pick(self, x: int, y: int, mode: PickMode) -> PickResult | None:
        """Perform a GPU pick at pixel coordinates *(x, y)*.

        Sets the pick mode uniform on all assembly geometry, renders the
        pick buffer, reads the pixel, and returns a :class:`PickResult`
        (or ``None`` if background was hit).
        """
        mode_int = {
            PickMode.INSTANCE: 0,
            PickMode.FACE: 1,
            PickMode.EDGE: 2,
            PickMode.VERTEX: 3,
        }[mode]

        self._assembly_container.setShaderInput("u_pick_mode", mode_int)

        self._pick_buffer.sync_camera_transform(self.camera)

        if mode == PickMode.EDGE:
            r, g, b = self._pick_buffer.render_and_read_most_frequent(x, y, radius=10)
        elif mode == PickMode.VERTEX:
            r, g, b = self._pick_buffer.render_and_read_closest(x, y, radius=14)
        else:
            r, g, b = self._pick_buffer.render_and_read(x, y)

        pick_id = PickRegistry.color_to_id(r, g, b)
        if pick_id == 0:
            return None
        return self._pick_registry.lookup(pick_id)

    def resolve_brep_edge_index(
        self, part: PartDefinition, boundary_edge_index: int,
    ) -> int | None:
        """Map a boundary-polyline edge index (from picking) to its B-Rep edge index."""
        brep_map = self._renderer.get_boundary_to_brep_map(part)
        if 0 <= boundary_edge_index < len(brep_map):
            return brep_map[boundary_edge_index]
        return None

    # -- Highlighting ------------------------------------------------------

    @property
    def _HOVER_FACE(self) -> Vec4:
        return Vec4(*self._config.highlight.hover_face)

    @property
    def _HOVER_LINE(self) -> Vec4:
        return Vec4(*self._config.highlight.hover_line)

    @property
    def _SEL_FACE(self) -> Vec4:
        return Vec4(*self._config.highlight.selection_face)

    @property
    def _SEL_LINE(self) -> Vec4:
        return Vec4(*self._config.highlight.selection_line)

    def set_hover_highlight(self, result: PickResult | None) -> None:
        self._clear_highlight(self._hover_highlight_np)
        self._hover_instance_id = result.instance_id if result else None
        if result is not None:
            self._build_highlight(result, self._hover_highlight_np, is_hover=True)

    def set_selection_highlight(self, result: PickResult | None) -> None:
        self._clear_highlight(self._selection_highlight_np)
        self._selection_instance_id = result.instance_id if result else None
        if result is not None:
            self._build_highlight(result, self._selection_highlight_np, is_hover=False)

    @staticmethod
    def _clear_highlight(parent: NodePath) -> None:
        while parent.getNumChildren() > 0:
            parent.getChild(0).removeNode()

    def _cache_instances(self, node: Assembly | ComponentInstance) -> None:
        if isinstance(node, ComponentInstance):
            self._instance_cache[node.id] = node
        else:
            for child in node.nodes:
                self._cache_instances(child)

    def _build_highlight(
        self, result: PickResult, parent: NodePath, *, is_hover: bool,
    ) -> None:
        instance = self._instance_cache.get(result.instance_id)
        if instance is None:
            return

        if result.mode == PickMode.INSTANCE:
            self._highlight_instance(instance, parent, is_hover=is_hover)
        elif result.mode == PickMode.FACE and result.face_index is not None:
            self._highlight_face(instance, result.face_index, parent, is_hover=is_hover)
        elif result.mode == PickMode.EDGE and result.edge_index is not None:
            self._highlight_edge(instance, result.edge_index, parent, is_hover=is_hover)
        elif result.mode == PickMode.VERTEX and result.vertex_index is not None:
            self._highlight_vertex(instance, result.vertex_index, parent, is_hover=is_hover)

    def _highlight_instance(
        self, instance: ComponentInstance, parent: NodePath, *, is_hover: bool,
    ) -> None:
        src_np = self._renderer.get_instance_np(instance.id)
        if src_np is None:
            return

        cache_key = (instance.part.id, "instance", 0)
        node = self._highlight_geom_cache.get(cache_key)
        if node is None:
            mesh = instance.part.mesh
            n = len(mesh.vertices)
            if n == 0:
                return
            vdata = GeomVertexData("inst_hl", GeomVertexFormat.getV3(), Geom.UHStatic)
            vdata.uncleanSetNumRows(n)
            buf = array.array("f")
            for v in mesh.vertices:
                buf.extend(v)
            memoryview(vdata.modifyArray(0)).cast("B")[:] = bytes(buf)
            prim = GeomTriangles(Geom.UHStatic)
            for a, b, c in mesh.triangles:
                prim.addVertices(a, b, c)
            geom = Geom(vdata)
            geom.addPrimitive(prim)
            node = GeomNode("inst_hl")
            node.addGeom(geom)
            self._highlight_geom_cache[cache_key] = node

        color = self._HOVER_FACE if is_hover else self._SEL_FACE
        inst_np = parent.attachNewNode(node.makeCopy())
        if src_np is not None:
            inst_np.setMat(src_np.getMat())
        inst_np.setShaderOff(2)
        inst_np.setLightOff(2)
        inst_np.setColor(color, 2)
        inst_np.setTransparency(TransparencyAttrib.MAlpha)
        inst_np.setBin("fixed", 100)
        inst_np.setDepthTest(True)
        inst_np.setDepthWrite(False)
        inst_np.setDepthOffset(self._config.highlight.depth_offset)
        inst_np.setTwoSided(True)

    def _build_face_geom(
        self, mesh: MeshRepresentation, face_index: int,
    ) -> GeomNode | None:
        if face_index >= len(mesh.face_triangle_ranges):
            return None
        tri_start, tri_end = mesh.face_triangle_ranges[face_index]
        face_tris = mesh.triangles[tri_start:tri_end]

        used = sorted({v for tri in face_tris for v in tri})
        remap = {old: new for new, old in enumerate(used)}

        n = len(used)
        vdata = GeomVertexData("face_hl", GeomVertexFormat.getV3(), Geom.UHStatic)
        vdata.uncleanSetNumRows(n)

        buf = array.array("f")
        for vi in used:
            buf.extend(mesh.vertices[vi])
        memoryview(vdata.modifyArray(0)).cast("B")[:] = bytes(buf)

        prim = GeomTriangles(Geom.UHStatic)
        for a, b, c in face_tris:
            prim.addVertices(remap[a], remap[b], remap[c])

        geom = Geom(vdata)
        geom.addPrimitive(prim)
        node = GeomNode("face_hl")
        node.addGeom(geom)
        return node

    def _highlight_face(
        self,
        instance: ComponentInstance,
        face_index: int,
        parent: NodePath,
        *,
        is_hover: bool,
    ) -> None:
        cache_key = (instance.part.id, "face", face_index)
        node = self._highlight_geom_cache.get(cache_key)
        if node is None:
            node = self._build_face_geom(instance.part.mesh, face_index)
            if node is None:
                return
            self._highlight_geom_cache[cache_key] = node

        color = self._HOVER_FACE if is_hover else self._SEL_FACE
        face_np = parent.attachNewNode(node.makeCopy())
        src_np = self._renderer.get_instance_np(instance.id)
        if src_np is not None:
            face_np.setMat(src_np.getMat())
        face_np.setShaderOff(2)
        face_np.setLightOff(2)
        face_np.setColor(color, 2)
        face_np.setTransparency(TransparencyAttrib.MAlpha)
        face_np.setBin("fixed", 100)
        face_np.setDepthTest(True)
        face_np.setDepthWrite(False)
        face_np.setDepthOffset(self._config.highlight.depth_offset)
        face_np.setTwoSided(True)

    def _highlight_edge(
        self,
        instance: ComponentInstance,
        edge_index: int,
        parent: NodePath,
        *,
        is_hover: bool,
    ) -> None:
        cache_key = (instance.part.id, "edge", edge_index)
        node = self._highlight_geom_cache.get(cache_key)
        if node is None:
            polys = self._renderer.get_boundary_polylines(instance.part)
            if edge_index >= len(polys):
                return
            polyline = polys[edge_index]
            if len(polyline) < 2:
                return
            node = build_edge_geom([polyline])
            if node is None:
                return
            self._highlight_geom_cache[cache_key] = node

        color = self._HOVER_LINE if is_hover else self._SEL_LINE
        edge_np = parent.attachNewNode(node.makeCopy())
        src_np = self._renderer.get_instance_np(instance.id)
        if src_np is not None:
            edge_np.setMat(src_np.getMat())
        hl = self._config.highlight
        self._apply_edge_shader(edge_np, hl.highlight_line_thickness, color)
        edge_np.setBin("fixed", 100)
        edge_np.setDepthTest(True)
        edge_np.setDepthWrite(False)
        edge_np.setDepthOffset(hl.depth_offset)

    def _highlight_vertex(
        self,
        instance: ComponentInstance,
        vertex_index: int,
        parent: NodePath,
        *,
        is_hover: bool,
    ) -> None:
        brep = instance.part.brep
        if vertex_index >= len(brep.vertices):
            return
        pos = brep.vertices[vertex_index].position

        arm = 1.5
        crosshairs: list[list[Pt3]] = [
            [(pos[0] - arm, pos[1], pos[2]), (pos[0] + arm, pos[1], pos[2])],
            [(pos[0], pos[1] - arm, pos[2]), (pos[0], pos[1] + arm, pos[2])],
            [(pos[0], pos[1], pos[2] - arm), (pos[0], pos[1], pos[2] + arm)],
        ]

        color = self._HOVER_LINE if is_hover else self._SEL_LINE
        node = build_edge_geom(crosshairs)
        if node is None:
            return

        vert_np = parent.attachNewNode(node)
        src_np = self._renderer.get_instance_np(instance.id)
        if src_np is not None:
            vert_np.setMat(src_np.getMat())
        self._apply_edge_shader(vert_np, 5.0, color)
        vert_np.setBin("fixed", 100)
        vert_np.setDepthTest(True)
        vert_np.setDepthWrite(False)
        vert_np.setDepthOffset(3)

    # -- Lifecycle ---------------------------------------------------------

    def shutdown(self) -> None:
        """Clean up Panda3D resources.

        Guard needed: ShowBase.__init__ calls shutdown() before our
        __init__ finishes assigning _pick_buffer.
        """
        self.taskMgr.stop()
        if hasattr(self, "_pick_buffer"):
            self._pick_buffer.destroy()
