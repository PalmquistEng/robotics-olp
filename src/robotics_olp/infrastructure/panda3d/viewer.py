"""Panda3D ShowBase viewer (config-driven)."""

from __future__ import annotations

import array
import math
from math import cos, pi, sin
from typing import Any

from direct.filter.CommonFilters import CommonFilters
from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AmbientLight,
    AntialiasAttrib,
    BillboardEffect,
    CompassEffect,
    DirectionalLight,
    Geom,
    GeomEnums,
    GeomNode,
    GeomTriangles,
    GeomVertexArrayFormat,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    InternalName,
    LVecBase2f,
    NodePath,
    OmniBoundingVolume,
    Point3,
    Shader,
    TransparencyAttrib,
    Vec3,
    Vec4,
)

from robotics_olp.app.config.models import ViewerConfig
from robotics_olp.domain.model.assembly import Assembly
from robotics_olp.domain.scene_model import EdgeData, MeshData
from robotics_olp.geometry.brep import shape_to_edges, shape_to_mesh
from robotics_olp.infrastructure.panda3d.assembly_renderer import (
    PandaAssemblyRenderer,
    build_edge_geom,
)
from robotics_olp.infrastructure.panda3d.shaders import EDGE_FRAG, EDGE_VERT, MESH_FRAG, MESH_VERT
from robotics_olp.core_types import Point3 as Pt3

MeshDataLike = MeshData | dict[str, Any]
EdgeDataLike = EdgeData | list[list[Pt3]]


class PandaViewer(ShowBase):
    """Panda3D viewer: single mesh + edges, or assembly with true instancing (shared geometry per part)."""

    def __init__(
        self,
        mesh_data: MeshDataLike | Any | None = None,
        edge_data: EdgeDataLike | None = None,
        assembly: Assembly | None = None,
        config: ViewerConfig | None = None,
        **kwargs: Any,
    ) -> None:
        self._config = config if config is not None else ViewerConfig()

        if assembly is not None:
            _mesh = None
            _edges = None
        else:
            if mesh_data is not None and edge_data is None and not isinstance(mesh_data, (dict, MeshData)):
                mesh_data, edge_data = shape_to_mesh(mesh_data), shape_to_edges(mesh_data)
            _mesh = (
                mesh_data.to_dict() if isinstance(mesh_data, MeshData)
                else (mesh_data or {"vertices": [], "normals": [], "triangles": []})
            )
            _edges = (
                edge_data.to_list() if isinstance(edge_data, EdgeData) else (edge_data or [])
            )

        ShowBase.__init__(self)

        c = self._config.camera
        self.camLens.setFov(c.fov)
        self.camLens.setNearFar(c.near, c.far)
        self.render.setAntialias(AntialiasAttrib.MAuto)
        vp_h = float(self.win.getYSize()) if self.win else 600.0
        vp_w = float(self.win.getXSize()) if self.win else 800.0
        self.render.setShaderInput("u_viewport_size", LVecBase2f(vp_w, vp_h))
        self.add_gradient_background()

        self.disableMouse()
        self.camera.setPos(*c.initial_pos)
        self.camera.lookAt(*c.look_at)

        if assembly is not None:
            container = self.render.attachNewNode("assembly")
            renderer = PandaAssemblyRenderer(config=self._config)
            renderer.set_viewport_size(vp_w, vp_h)
            renderer.render_assembly(assembly, container)
        else:
            self.render_mesh(_mesh, self.render)
            self.render_edges(_edges, self.render)

        self.cam_target = self.render.attachNewNode("cam_target")
        self.cam_target.setPos(0, 0, c.cam_target_z)
        self.cam_distance = c.cam_distance
        self.cam_pitch = c.cam_pitch
        self.cam_yaw = c.cam_yaw

        self._setup_lighting()
        self.add_grid()
        self.add_origin_axes()
        self._setup_graphics_enhancements()

        self.accept("w", self.toggle_wireframe)
        self.update_camera()
        self.action = None
        self.last_mouse_pos = None
        self.accept("wheel_up", self.zoom_in)
        self.accept("wheel_down", self.zoom_out)
        self.taskMgr.add(self.mouse_task, "mouse_task")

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
            self._filters = CommonFilters(self.win, self.cam)
            ao = self._config.ssao
            self._filters.setAmbientOcclusion(
                numsamples=ao.numsamples, radius=ao.radius, amount=ao.amount,
                strength=ao.strength, falloff=ao.falloff,
            )
            self._filters.setGammaAdjust(ao.gamma)

    def toggle_wireframe(self) -> None:
        self.toggleWireframe()

    def render_mesh(
        self, mesh_data: dict[str, Any], parent: NodePath | None = None
    ) -> NodePath | None:
        parent = parent if parent is not None else self.render
        vertices = mesh_data.get("vertices", [])
        normals = mesh_data.get("normals", [])
        triangles = mesh_data.get("triangles", [])
        if not vertices or not triangles:
            return None
        arr_fmt = GeomVertexArrayFormat()
        arr_fmt.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
        arr_fmt.addColumn(InternalName.getNormal(), 3, Geom.NTFloat32, Geom.CVector)
        arr_fmt.addColumn(InternalName.getColor(), 4, Geom.NTFloat32, Geom.CColor)
        fmt = GeomVertexFormat()
        fmt.addArray(arr_fmt)
        fmt = GeomVertexFormat.registerFormat(fmt)
        vdata = GeomVertexData("mesh", fmt, Geom.UHStatic)
        vertex_w = GeomVertexWriter(vdata, "vertex")
        normal_w = GeomVertexWriter(vdata, "normal")
        color_w = GeomVertexWriter(vdata, "color")
        mesh_cfg = self._config.mesh.diffuse_color
        resolved_normals = normals if len(normals) == len(vertices) else [(0.0, 0.0, 1.0)] * len(vertices)
        for i, v in enumerate(vertices):
            vertex_w.addData3(v[0], v[1], v[2])
            n = resolved_normals[i]
            normal_w.addData3(n[0], n[1], n[2])
            color_w.addData4(*mesh_cfg)
        prim = GeomTriangles(Geom.UHStatic)
        for a, b, c in triangles:
            prim.addVertices(a, b, c)
        geom = Geom(vdata)
        geom.addPrimitive(prim)
        node = GeomNode("mesh")
        node.addGeom(geom)
        nodepath = parent.attachNewNode(node)
        nodepath.setTransparency(TransparencyAttrib.MNone)
        nodepath.setTwoSided(False)
        nodepath.setShader(Shader.make(Shader.SL_GLSL, MESH_VERT, MESH_FRAG))
        return nodepath

    def _apply_edge_shader(
        self, np_: NodePath, thickness_px: float, color: tuple[float, ...],
    ) -> None:
        """Apply the GPU edge shader with all required uniforms set directly."""
        vp_h = float(self.win.getYSize()) if self.win else 600.0
        vp_w = float(self.win.getXSize()) if self.win else 800.0
        np_.setShader(Shader.make(Shader.SL_GLSL, EDGE_VERT, EDGE_FRAG), 2)
        np_.setShaderInput("u_thickness_px", thickness_px)
        np_.setShaderInput("u_color", Vec4(*color))
        np_.setShaderInput("u_viewport_size", LVecBase2f(vp_w, vp_h))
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

    def zoom_in(self) -> None:
        self.cam_distance *= 0.9
        self.update_camera()

    def zoom_out(self) -> None:
        self.cam_distance *= 1.1
        self.update_camera()

    def mouse_task(self, task: Any) -> Any:
        if not self.mouseWatcherNode.hasMouse():
            return task.cont
        m = self.mouseWatcherNode.getMouse()
        mouse = (m.getX(), m.getY())
        if self.mouseWatcherNode.isButtonDown("mouse1"):
            action = "orbit"
        elif self.mouseWatcherNode.isButtonDown("mouse3"):
            action = "pan"
        else:
            self.last_mouse_pos = None
            return task.cont
        if self.last_mouse_pos is not None:
            dx = mouse[0] - self.last_mouse_pos[0]
            dy = mouse[1] - self.last_mouse_pos[1]
            if action == "orbit":
                self.cam_yaw -= dx * 200
                self.cam_pitch -= dy * 200
                self.cam_pitch = max(-89, min(89, self.cam_pitch))
            elif action == "pan":
                mat = self.camera.getMat(self.render)
                right, up = mat.getRow3(0), mat.getRow3(2)
                scale = self.cam_distance * 0.2
                self.cam_target.setPos(self.cam_target.getPos() - right * dx * scale - up * dy * scale)
            self.update_camera()
        self.last_mouse_pos = mouse
        return task.cont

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

    def render_edges(
        self,
        edge_data: list[list[Pt3]],
        parent: NodePath | None = None,
    ) -> NodePath | None:
        parent = parent if parent is not None else self.render
        E = self._config.edges

        node = build_edge_geom(edge_data)
        if node is None:
            return None

        edge_np = parent.attachNewNode(node)
        self._apply_edge_shader(edge_np, E.thickness, E.color)
        edge_np.setDepthWrite(False)
        edge_np.setDepthOffset(E.depth_offset)
        edge_np.setBin(E.bin_name, E.bin_sort)
        return edge_np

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
        prism.setEffect(BillboardEffect.make(Vec3.up(), False, True, 0.0, NodePath(), Point3(0.0, -10.0, 0.0), False))
