from __future__ import annotations

import math
import os
from typing import Any

from panda3d.core import loadPrcFileData, AntialiasAttrib, LineSegs, TransparencyAttrib

# --- Graphics config (must be set before ShowBase) ---
# Default gl-version 4 1; set env OLP_GL_VERSION=3,2 if 4.1 fails on older hardware.
_load_gl: str = os.environ.get("OLP_GL_VERSION", "4,2").replace(",", " ")
loadPrcFileData("", "load-display pandagl")
loadPrcFileData("", "gl-version %s" % _load_gl)
loadPrcFileData("", "framebuffer-multisample 1")
loadPrcFileData("", "multisamples 4")
loadPrcFileData("", "antialias-type multisample")

from direct.showbase.ShowBase import ShowBase

from panda3d.core import Geom, GeomNode, GeomTriangles
from panda3d.core import GeomVertexFormat, GeomVertexData
from panda3d.core import GeomVertexWriter
from panda3d.core import DirectionalLight, AmbientLight, Vec4
from panda3d.core import Material, Shader
from panda3d.core import CompassEffect, BillboardEffect, OmniBoundingVolume
from panda3d.core import Point3, Vec3, NodePath, InternalName, GeomEnums
from panda3d.core import GeomVertexArrayFormat

from models import EdgeData, MeshData

# Types for viewer input (Pydantic models or legacy dict/list)
MeshDataLike = MeshData | dict[str, Any]
EdgeDataLike = EdgeData | list[list[tuple[float, float, float]]]

# ---------------------------------------------------------------------------
# Custom GLSL Blinn-Phong shader for per-pixel lighting on macOS core profile.
# Lights are defined in view space (camera-relative), which is standard for
# CAD headlight rigs and avoids per-frame uniform updates.
# ---------------------------------------------------------------------------
_MESH_VERT = """#version 150

uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelViewMatrix;
uniform mat3 p3d_NormalMatrix;

in vec4 p3d_Vertex;
in vec3 p3d_Normal;
in vec4 p3d_Color;

out vec3 vNormal;
out vec3 vPos;
out vec4 vColor;

void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    vPos = (p3d_ModelViewMatrix * p3d_Vertex).xyz;
    vNormal = normalize(p3d_NormalMatrix * p3d_Normal);
    vColor = p3d_Color;
}
"""

_MESH_FRAG = """#version 150

in vec3 vNormal;
in vec3 vPos;
in vec4 vColor;

out vec4 p3d_FragColor;

void main() {
    vec3 N = normalize(vNormal);
    vec3 V = normalize(-vPos);

    // === Three-point CAD lighting (view space) ===

    // Key light: upper-right-front, strong white
    vec3 L0 = normalize(vec3(0.8, 0.5, 0.9));
    vec3 C0 = vec3(1.0, 0.98, 0.95);

    // Fill light: left-lower, soft cool
    vec3 L1 = normalize(vec3(-0.6, -0.2, 0.5));
    vec3 C1 = vec3(0.30, 0.32, 0.36);

    // Rim light: behind-above, for silhouette separation
    vec3 L2 = normalize(vec3(0.0, -0.8, 0.4));
    vec3 C2 = vec3(0.35, 0.38, 0.42);

    // --- Ambient ---
    vec3 color = vColor.rgb * 0.12;

    // --- Key light: diffuse + Blinn-Phong specular ---
    float d0 = max(dot(N, L0), 0.0);
    color += vColor.rgb * C0 * d0;
    vec3 H0 = normalize(L0 + V);
    float s0 = pow(max(dot(N, H0), 0.0), 128.0) * step(0.001, d0);
    color += vec3(0.85, 0.88, 0.95) * s0;

    // --- Fill light: diffuse only ---
    float d1 = max(dot(N, L1), 0.0);
    color += vColor.rgb * C1 * d1;

    // --- Rim light: diffuse only ---
    float d2 = max(dot(N, L2), 0.0);
    color += vColor.rgb * C2 * d2;

    p3d_FragColor = vec4(color, vColor.a);
}
"""


class PandaViewer(ShowBase):
    """
    Panda3D-only viewer. Accepts MeshData or dict, EdgeData or list of polylines.
    Use brep_adapter.shape_to_mesh / shape_to_edges to convert OCC shapes.
    """
    def __init__(
        self,
        mesh_data: MeshDataLike | Any | None = None,
        edge_data: EdgeDataLike | None = None,
        **kwargs: Any,
    ) -> None:
        # Support legacy: shape passed as first positional arg (Any = OCC shape)
        if mesh_data is not None and edge_data is None and not isinstance(mesh_data, (dict, MeshData)):
            from brep_adapter import shape_to_mesh, shape_to_edges
            mesh_data, edge_data = shape_to_mesh(mesh_data), shape_to_edges(mesh_data)

        _mesh: dict[str, Any] = (
            mesh_data.to_dict() if isinstance(mesh_data, MeshData)
            else (mesh_data or {"vertices": [], "normals": [], "triangles": []})
        )
        _edges: list[list[tuple[float, float, float]]] = (
            edge_data.to_list() if isinstance(edge_data, EdgeData)
            else (edge_data or [])
        )

        ShowBase.__init__(self)

        # Camera lens: narrower FOV for technical look, tighter near/far for depth precision
        self.camLens.setFov(36)
        self.camLens.setNearFar(1, 500000)

        self.render.setAntialias(AntialiasAttrib.MAuto)
        self.add_gradient_background()

        self.disableMouse()
        self.camera.setPos(200, -300, 200)
        self.camera.lookAt(0, 0, 0)
        self.render_mesh(_mesh)
        self.render_edges(_edges)

        self.cam_target = self.render.attachNewNode("cam_target")
        self.cam_target.setPos(0, 0, 50)
        self.cam_distance = 600
        self.cam_pitch = -30
        self.cam_yaw = 45

        # --- Three-point style lighting (key / fill / rim + ambient) ---
        # Low ambient so directional lights sculpt curved surfaces
        ambient = AmbientLight("ambient")
        ambient.setColor((0.12, 0.13, 0.15, 1))
        self.render.setLight(self.render.attachNewNode(ambient))

        headlight = DirectionalLight("headlight")
        headlight.setColor(Vec4(0.10, 0.11, 0.13, 1))
        headlight_np = self.camera.attachNewNode(headlight)
        self.render.setLight(headlight_np)

        self.add_grid()
        self.add_origin_axes()

        # Key: main direction, strongest (front-top-right), casts shadows
        dlight = DirectionalLight("dlight")
        dlight.setColor(Vec4(1.0, 0.98, 0.95, 1))
        dlight_np = self.render.attachNewNode(dlight)
        dlight_np.setHpr(50, -35, 0)
        self.render.setLight(dlight_np)
        self._dlight_np = dlight_np

        # Fill: opposite side, softer (opens up shadow side)
        fill_light = DirectionalLight("fill")
        fill_light.setColor(Vec4(0.18, 0.20, 0.22, 1))
        fill_np = self.render.attachNewNode(fill_light)
        fill_np.setHpr(-130, -20, 0)
        self.render.setLight(fill_np)

        # Rim: from behind, separates part from background
        rim_light = DirectionalLight("rim")
        rim_light.setColor(Vec4(0.35, 0.38, 0.42, 1))
        rim_np = self.render.attachNewNode(rim_light)
        rim_np.setHpr(180, -10, 0)
        self.render.setLight(rim_np)

        # Shadow mapping + SSAO (may be disabled on macOS / Cg-less builds)
        self._setup_graphics_enhancements()

        self.accept("w", self.toggle_wireframe)

        self.update_camera()

        # Initialize interaction state
        self.action: str | None = None
        self.last_mouse_pos: tuple[float, float] | None = None

        self.accept("wheel_up", self.zoom_in)
        self.accept("wheel_down", self.zoom_out)

        self.taskMgr.add(self.mouse_task, "mouse_task")

    def toggle_wireframe(self) -> None:
        self.toggleWireframe()

    def _setup_graphics_enhancements(self) -> None:
        """Enable shadow mapping, SSAO, and gamma."""
        # ---- Shadow mapping: key light casts shadows ----
        dlight = self._dlight_np.node()
        dlight.setShadowCaster(True, 2048, 2048)
        lens = dlight.getLens()
        lens.setFilmSize(1400, 1400)
        lens.setNearFar(10, 3000)
        self._dlight_np.setPos(600, -600, 500)
        self._dlight_np.lookAt(self.cam_target)
        self.render.setShaderAuto()

        # ---- SSAO and gamma via CommonFilters ----
        from direct.filter.CommonFilters import CommonFilters
        self._filters = CommonFilters(self.win, self.cam)
        self._filters.setAmbientOcclusion(
            numsamples=12,
            radius=0.035,
            amount=1.4,
            strength=0.012,
            falloff=2e-06
        )
        self._filters.setGammaAdjust(1.05)

    def render_mesh(self, mesh_data: dict[str, Any]) -> None:
        """Render mesh from dict: vertices, normals, triangles (index triples)."""
        vertices: list[tuple[float, float, float]] = mesh_data.get("vertices", [])
        normals: list[tuple[float, float, float]] = mesh_data.get("normals", [])
        triangles: list[tuple[int, int, int]] = mesh_data.get("triangles", [])

        if not vertices or not triangles:
            return

        # Vertex format: position + normal + RGBA colour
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

        resolved_normals = normals if len(normals) == len(vertices) else [(0.0, 0.0, 1.0)] * len(vertices)

        for i, v in enumerate(vertices):
            vertex_w.addData3(v[0], v[1], v[2])
            n = resolved_normals[i]
            normal_w.addData3(n[0], n[1], n[2])
            color_w.addData4(0.35, 0.55, 0.88, 1.0)  # Blue base colour per vertex

        prim = GeomTriangles(Geom.UHStatic)
        for a, b, c in triangles:
            prim.addVertices(a, b, c)

        geom = Geom(vdata)
        geom.addPrimitive(prim)
        node = GeomNode("mesh")
        node.addGeom(geom)

        nodepath = self.render.attachNewNode(node)
        nodepath.setTransparency(TransparencyAttrib.MNone)
        nodepath.setTwoSided(False)

        # Custom GLSL Blinn-Phong shader for reliable per-pixel lighting on macOS
        shader = Shader.make(Shader.SL_GLSL, _MESH_VERT, _MESH_FRAG)
        nodepath.setShader(shader)

    def add_grid(
        self,
        size: int = 1000,
        step: int = 50,
        major_step: int = 200,
    ) -> None:
        lines = LineSegs()
        lines.setThickness(1.2)
        half = size // 2
        minor = Vec4(0.50, 0.52, 0.55, 0.85)
        major = Vec4(0.38, 0.40, 0.43, 0.95)

        for x in range(-half, half + step, step):
            lines.setColor(major if x % major_step == 0 else minor)
            lines.moveTo(x, -half, 0)
            lines.drawTo(x, half, 0)
        for y in range(-half, half + step, step):
            lines.setColor(major if y % major_step == 0 else minor)
            lines.moveTo(-half, y, 0)
            lines.drawTo(half, y, 0)

        node = lines.create()
        grid = self.render.attachNewNode(node)
        grid.setLightOff()
        grid.setDepthWrite(False)
        grid.setBin("fixed", 0)


    def update_camera(self) -> None:
        rad_pitch = math.radians(self.cam_pitch)
        rad_yaw = math.radians(self.cam_yaw)

        x = self.cam_distance * math.cos(rad_pitch) * math.sin(rad_yaw)
        y = -self.cam_distance * math.cos(rad_pitch) * math.cos(rad_yaw)
        z = self.cam_distance * math.sin(rad_pitch)

        self.camera.setPos(
            self.cam_target.getX() + x,
            self.cam_target.getY() + y,
            self.cam_target.getZ() + z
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

        # Determine action from button state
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
                right = mat.getRow3(0)
                up = mat.getRow3(2)
                scale = self.cam_distance * 0.2
                self.cam_target.setPos(
                    self.cam_target.getPos()
                    - right * dx * scale
                    - up * dy * scale
                )

            self.update_camera()

        self.last_mouse_pos = mouse

        return task.cont

    def add_origin_axes(self, length: float = 80.0, thickness: float = 2.0) -> None:
        """Draw XYZ origin triad (red=X, green=Y, blue=Z) like professional CAD software."""
        lines = LineSegs()
        lines.setThickness(thickness)

        # X axis - red
        lines.setColor(Vec4(0.85, 0.15, 0.15, 1))
        lines.moveTo(0, 0, 0)
        lines.drawTo(length, 0, 0)

        # Y axis - green
        lines.setColor(Vec4(0.15, 0.70, 0.15, 1))
        lines.moveTo(0, 0, 0)
        lines.drawTo(0, length, 0)

        # Z axis - blue
        lines.setColor(Vec4(0.15, 0.30, 0.85, 1))
        lines.moveTo(0, 0, 0)
        lines.drawTo(0, 0, length)

        node = lines.create()
        axes_np = self.render.attachNewNode(node)
        axes_np.setLightOff()
        axes_np.setDepthWrite(False)
        axes_np.setBin("fixed", 30)

    def render_edges(
        self,
        edge_data: list[list[tuple[float, float, float]]],
    ) -> None:
        """Render edges from list of polylines (each polyline is list of (x,y,z))."""
        lines = LineSegs()
        lines.setThickness(1.4)
        lines.setColor(Vec4(0.18, 0.20, 0.24, 1))

        for poly in edge_data:
            if len(poly) < 2:
                continue
            lines.moveTo(poly[0][0], poly[0][1], poly[0][2])
            for p in poly[1:]:
                lines.drawTo(p[0], p[1], p[2])

        node = lines.create()
        edge_np = self.render.attachNewNode(node)
        edge_np.setLightOff()
        edge_np.setDepthWrite(False)
        edge_np.setDepthOffset(1)
        edge_np.setBin("fixed", 20)

    def add_gradient_background(self) -> None:
        """Camera-relative gradient background (stays fixed as you orbit, like SolidWorks/Fusion 360)."""
        import array
        from math import pi, sin, cos

        sky_color: tuple[float, ...] = (0.92, 0.93, 0.96, 1.0)
        ground_color: tuple[float, ...] = (0.55, 0.58, 0.62, 1.0)

        # Build a horizontal prism with vertex colors: sky on top, ground on bottom
        subdiv = 2
        offset = 0.75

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
            y = -cos(angle) * 100.0
            z = sin(angle) * 100.0
            values.extend([-1000.0, y, z, 1000.0, y, z])
        values.extend([-1000.0, -50.0, -86.6, 1000.0, -50.0, -86.6])

        pos_array = vertex_data.modifyArray(0)
        memview = memoryview(pos_array).cast("B").cast("f")
        memview[:] = values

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

        color_array = vertex_data.modifyArray(1)
        memview_c = memoryview(color_array).cast("B")
        memview_c[:] = color_values

        tris = GeomTriangles(GeomEnums.UHStatic)
        indices = array.array("H", [0, 3, 1, 0, 2, 3])
        for i in range(subdiv + 1):
            j = i * 2
            indices.extend([j, 3 + j, 1 + j, j, 2 + j, 3 + j])
        j = (subdiv + 1) * 2
        indices.extend([j, 1, 1 + j, j, 0, 1])
        tris_array = tris.modifyVertices()
        tris_array.uncleanSetNumRows((subdiv + 3) * 6)
        memview_i = memoryview(tris_array).cast("B").cast("H")
        memview_i[:] = indices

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

        # Pivot follows camera position via CompassEffect
        pivot = self.render.attachNewNode("bg_pivot")
        effect = CompassEffect.make(self.camera, CompassEffect.PPos)
        pivot.setEffect(effect)
        prism.reparentTo(pivot)

        # Billboard: gradient follows camera heading but NOT pitch/roll
        bill = BillboardEffect.make(
            Vec3.up(),
            False,
            True,
            0.0,
            NodePath(),
            Point3(0.0, -10.0, 0.0),
            False,
        )
        prism.setEffect(bill)