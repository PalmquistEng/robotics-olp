"""View orientation gizmo rendered in a separate display region.

Displays a small XYZ triad (cylinder + cone arrows with text labels)
in a corner of the viewport.  The gizmo has its own scene graph and
camera so it is unaffected by model transforms, zoom, or pan.  Only
the main camera's *rotation* is mirrored.
"""

from __future__ import annotations

import math

from panda3d.core import (
    AmbientLight,
    AntialiasAttrib,
    Camera,
    DirectionalLight,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    GraphicsOutput,
    NodePath,
    OmniBoundingVolume,
    PerspectiveLens,
    Point3,
    Quat,
    TextNode,
    Vec3,
    Vec4,
)

from robotics_olp.config.models import ViewerGizmoConfig


class ViewGizmo:
    """Camera-tracking orientation gizmo in its own display region."""

    def __init__(
        self,
        buffer: GraphicsOutput,
        config: ViewerGizmoConfig,
        width: int,
        height: int,
    ) -> None:
        self._config = config
        self._width = width
        self._height = height
        self._dr: GraphicsOutput | None = None

        if not config.enabled:
            return

        self._root = NodePath("gizmo_root")

        cam_node = Camera("gizmo_cam")
        lens = PerspectiveLens()
        lens.setFov(config.fov)
        lens.setNearFar(0.1, 100.0)
        lens.setAspectRatio(1.0)
        cam_node.setLens(lens)
        self._cam = self._root.attachNewNode(cam_node)

        self._create_display_region(buffer)
        self._build_axes()

    # -- Public API --------------------------------------------------------

    def sync_rotation(self, yaw_deg: float, pitch_deg: float) -> None:
        """Orbit the gizmo camera to match the main camera's orientation.
        All transforms computed from trig to avoid any NodePath-relative
        operations that trigger 'Tried to invert singular LMatrix4'."""
        if self._dr is None:
            return
        d = self._config.camera_distance
        rad_y = math.radians(yaw_deg)
        rad_p = math.radians(pitch_deg)
        cos_p, sin_p = math.cos(rad_p), math.sin(rad_p)
        cos_y, sin_y = math.cos(rad_y), math.sin(rad_y)
        self._cam.setPos(d * cos_p * sin_y, -d * cos_p * cos_y, d * sin_p)
        self._cam.setHpr(yaw_deg, -pitch_deg, 0)

    def recreate_display_region(
        self, buffer: GraphicsOutput, width: int, height: int,
    ) -> None:
        """Recreate the gizmo display region after the buffer is rebuilt."""
        if not self._config.enabled:
            return
        self._width = width
        self._height = height
        self._create_display_region(buffer)

    # -- Internal ----------------------------------------------------------

    def _region_fracs(self) -> tuple[float, float, float, float]:
        """Compute display-region fractions for a fixed-pixel-size square."""
        G = self._config
        sx = G.size_px / max(self._width, 1)
        sy = G.size_px / max(self._height, 1)
        regions = {
            "bottom-left": (0.0, sx, 0.0, sy),
            "bottom-right": (1.0 - sx, 1.0, 0.0, sy),
            "top-left": (0.0, sx, 1.0 - sy, 1.0),
            "top-right": (1.0 - sx, 1.0, 1.0 - sy, 1.0),
        }
        return regions.get(G.position, regions["bottom-left"])

    def _create_display_region(self, buffer: GraphicsOutput) -> None:
        l, r, b, t = self._region_fracs()
        dr = buffer.makeDisplayRegion(l, r, b, t)
        dr.setSort(20)
        dr.setClearDepthActive(True)
        dr.setClearColorActive(False)
        dr.setCamera(self._cam)
        self._dr = dr

    def _build_axes(self) -> None:
        G = self._config
        axes_np = self._root.attachNewNode("gizmo_axes")

        for direction, color, label in [
            (Vec3(1, 0, 0), G.x_color, "X"),
            (Vec3(0, 1, 0), G.y_color, "Y"),
            (Vec3(0, 0, 1), G.z_color, "Z"),
        ]:
            axis_np = _build_axis(direction, color, label, G, axes_np)
            axis_np.reparentTo(axes_np)

        light = AmbientLight("gizmo_ambient")
        light.setColor(Vec4(0.6, 0.6, 0.6, 1.0))
        axes_np.setLight(axes_np.attachNewNode(light))

        key = DirectionalLight("gizmo_key")
        key.setColor(Vec4(0.8, 0.8, 0.8, 1.0))
        key_np = axes_np.attachNewNode(key)
        key_np.setHpr(45, -35, 0)
        axes_np.setLight(key_np)

        axes_np.setShaderAuto()
        axes_np.setDepthTest(True)
        axes_np.setDepthWrite(True)
        axes_np.setAntialias(AntialiasAttrib.MAuto)


# -- Axis geometry helpers (module-private) --------------------------------


def _quat_from_z_to(direction: Vec3) -> Quat:
    """Return a Quat that rotates local +Z to align with *direction*."""
    z = Vec3(0, 0, 1)
    if direction.almostEqual(z):
        return Quat.identQuat()
    if direction.almostEqual(-z):
        q = Quat()
        q.setFromAxisAngle(180, Vec3(1, 0, 0))
        return q
    cross = z.cross(direction)
    cross.normalize()
    dot = z.dot(direction)
    angle = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
    q = Quat()
    q.setFromAxisAngle(angle, cross)
    return q


def _build_axis(
    direction: Vec3,
    color: tuple[float, ...],
    label: str,
    cfg: ViewerGizmoConfig,
    label_parent: NodePath,
) -> NodePath:
    """Build one axis: cylinder shaft + cone arrowhead + text label."""
    axis_np = NodePath(f"axis_{label}")
    shaft_len = cfg.axis_length - cfg.cone_length
    col4 = Vec4(*color)

    shaft_geom = _make_cylinder_geom(cfg.shaft_radius, shaft_len, col4)
    axis_np.attachNewNode(shaft_geom)

    cone_geom = _make_cone_geom(cfg.cone_radius, cfg.cone_length, col4)
    cone_np = axis_np.attachNewNode(cone_geom)
    cone_np.setPos(0, 0, shaft_len)

    axis_np.setQuat(_quat_from_z_to(direction))

    tip = Point3(direction * (cfg.axis_length + 0.12))
    tn = TextNode(f"label_{label}")
    tn.setText(label)
    tn.setTextColor(col4)
    tn.setAlign(TextNode.ACenter)
    label_np = label_parent.attachNewNode(tn)
    label_np.setScale(cfg.label_scale)
    label_np.setPos(tip)
    # Avoid setBillboardPointEye: it triggers "Tried to invert singular LMatrix4"
    # at certain camera angles during orbit/zoom (Panda3D billboard edge case).
    label_np.setLightOff()
    label_np.setDepthTest(False)
    label_np.setDepthWrite(False)
    label_np.node().setBounds(OmniBoundingVolume())
    label_np.node().setFinal(True)

    return axis_np


def _make_cylinder_geom(
    radius: float, height: float, color: Vec4, segments: int = 12,
) -> GeomNode:
    """Procedural cylinder along +Z from 0 to *height*."""
    vformat = GeomVertexFormat.getV3n3c4()
    vdata = GeomVertexData("cyl", vformat, Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    cw = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    idx = 0
    for i in range(segments):
        a0 = 2 * math.pi * i / segments
        a1 = 2 * math.pi * ((i + 1) % segments) / segments
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)

        for (px, py, pz, nx, ny) in [
            (c0 * radius, s0 * radius, 0, c0, s0),
            (c1 * radius, s1 * radius, 0, c1, s1),
            (c1 * radius, s1 * radius, height, c1, s1),
            (c0 * radius, s0 * radius, height, c0, s0),
        ]:
            vw.addData3(px, py, pz)
            nw.addData3(nx, ny, 0)
            cw.addData4(color)

        tris.addVertices(idx, idx + 1, idx + 2)
        tris.addVertices(idx, idx + 2, idx + 3)
        idx += 4

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode("cylinder")
    node.addGeom(geom)
    return node


def _make_cone_geom(
    radius: float, height: float, color: Vec4, segments: int = 12,
) -> GeomNode:
    """Procedural cone along +Z from 0 to *height* with tip at top."""
    vformat = GeomVertexFormat.getV3n3c4()
    vdata = GeomVertexData("cone", vformat, Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    cw = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    slope = radius / height
    nz = slope
    nr = 1.0 / math.sqrt(1.0 + slope * slope)

    idx = 0
    for i in range(segments):
        a0 = 2 * math.pi * i / segments
        a1 = 2 * math.pi * ((i + 1) % segments) / segments
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)

        for (px, py, pz, nx, ny, nn) in [
            (c0 * radius, s0 * radius, 0, c0 * nr, s0 * nr, nz * nr),
            (c1 * radius, s1 * radius, 0, c1 * nr, s1 * nr, nz * nr),
            (0, 0, height, (c0 + c1) * 0.5 * nr, (s0 + s1) * 0.5 * nr, nz * nr),
        ]:
            vw.addData3(px, py, pz)
            nw.addData3(nx, ny, nn)
            cw.addData4(color)

        tris.addVertices(idx, idx + 1, idx + 2)
        idx += 3

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode("cone")
    node.addGeom(geom)
    return node
