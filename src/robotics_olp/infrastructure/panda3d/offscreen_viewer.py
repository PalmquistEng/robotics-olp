"""Offscreen Panda3D viewer: renders to a RAM-backed texture, no on-screen window.

Qt displays each frame as a QImage.  No Cocoa NSView, no embedding, no
window-system interaction — Panda only touches the GPU and copies pixels
back to RAM.
"""

from __future__ import annotations

import math
from math import cos, sin
from collections.abc import Callable
from typing import TYPE_CHECKING
from uuid import UUID

import numpy as np

if TYPE_CHECKING:
    from robotics_olp.domain.model.material import Material

from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AntialiasAttrib,
    FrameBufferProperties,
    GraphicsOutput,
    GraphicsPipe,
    LPoint3f,
    LVecBase2f,
    NodePath,
    OmniBoundingVolume,
    OrthographicLens,
    PerspectiveLens,
    Shader,
    Texture,
    Vec4,
    WindowProperties,
)
from PySide6.QtGui import QImage

from robotics_olp.config.models import ViewerConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.poi import POIGeometryCache, POIEntry
from robotics_olp.domain.services.poi_cache import get_or_build_pois
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.core_types import Point3
from robotics_olp.domain.model.selection import (
    InspectionMode,
    PickMode,
    PickResult,
    ProjectionMode,
    ViewMode,
    ViewPreset,
)
from robotics_olp.infrastructure.panda3d.assembly_renderer import PandaAssemblyRenderer
from robotics_olp.infrastructure.panda3d.highlight_manager import HighlightManager
from robotics_olp.infrastructure.panda3d.line_geom import build_vertex_marker_geom
from robotics_olp.infrastructure.panda3d.outline_buffer import OutlineBuffer
from robotics_olp.infrastructure.panda3d.pick_buffer import (
    MAIN_CAMERA_MASK,
    OUTLINE_CAMERA_MASK,
    PICK_CAMERA_MASK,
    PickBuffer,
)
from robotics_olp.infrastructure.panda3d.pick_registry import PickRegistry
from robotics_olp.infrastructure.panda3d.scene_environment import (
    add_gradient_background,
    add_grid,
    add_origin_axes,
    create_ground_shadow,
    setup_graphics_enhancements,
    setup_lighting,
)
from robotics_olp.infrastructure.panda3d.shaders import (
    EDGE_FRAG,
    EDGE_VERT,
    VERTEX_MARKER_FRAG,
    VERTEX_MARKER_VERT,
)
from robotics_olp.infrastructure.panda3d.view_gizmo import ViewGizmo


class OffscreenPandaViewer(ShowBase):
    """Panda3D viewer that renders to an offscreen buffer.

    Produces QImage frames on demand via :meth:`get_qimage`.  No on-screen
    window, so all Cocoa/X11/Win32 embedding issues are eliminated.

    Camera is controlled via :meth:`orbit`, :meth:`pan`, :meth:`zoom`
    (called by the Qt viewport widget in response to mouse events).
    """

    def __init__(
        self,
        width: int,
        height: int,
        config: ViewerConfig,
    ) -> None:
        self._config = config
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
        self._last_fit_radius: float | None = None

        # Scene environment (background, lights, grid, axes, ground shadow)
        add_gradient_background(self.render, self._config.background)
        self._dlight_np = setup_lighting(
            self.render, self.camera, self._config.lighting,
        )
        add_grid(self.render, self._config.grid, self._apply_edge_shader)
        add_origin_axes(self.render, self._config.origin_axes, self._apply_edge_shader)
        self._ground_shadow_np = create_ground_shadow(self.render)

        # View gizmo
        self._gizmo = ViewGizmo(
            self._buffer, self._config.gizmo, width, height,
        )

        # Graphics enhancements (shadows, shader-auto, SSAO)
        self._filters = setup_graphics_enhancements(
            self.render, self._buffer, self.cam, self.cam_target,
            self._dlight_np, self._config,
        )

        self.update_camera()

        self._assembly_container: NodePath = self.render.attachNewNode("assembly")
        self._assembly_container.setShaderInput("u_pick_mode", 0)
        self._assembly_container.setShaderInput("u_point_size", 1.0)
        self._assembly_container.setShaderInput("u_scene_depth_tex", self._depth_texture)

        self._env_cubemap = self._generate_env_cubemap(256)
        self._assembly_container.setShaderInput("u_env_map", self._env_cubemap)

        self._hover_highlight_np: NodePath = self.render.attachNewNode("hover_highlight")
        self._hover_highlight_np.show(MAIN_CAMERA_MASK)
        self._hover_highlight_np.hide(PICK_CAMERA_MASK)
        self._hover_highlight_np.hide(OUTLINE_CAMERA_MASK)
        self._hover_highlight_np.node().setBounds(OmniBoundingVolume())
        self._hover_highlight_np.node().setFinal(True)
        self._hover_instance_id: UUID | None = None

        self._selection_highlight_np: NodePath = self.render.attachNewNode("selection_highlight")
        self._selection_highlight_np.show(MAIN_CAMERA_MASK)
        self._selection_highlight_np.hide(PICK_CAMERA_MASK)
        self._selection_highlight_np.hide(OUTLINE_CAMERA_MASK)
        self._selection_highlight_np.node().setBounds(OmniBoundingVolume())
        self._selection_highlight_np.node().setFinal(True)
        self._selection_instance_id: UUID | None = None

        self._assembly_hover_np: NodePath = self.render.attachNewNode("assembly_hover")
        self._assembly_hover_np.show(MAIN_CAMERA_MASK)
        self._assembly_hover_np.hide(PICK_CAMERA_MASK)
        self._assembly_hover_np.hide(OUTLINE_CAMERA_MASK)
        self._assembly_hover_np.node().setBounds(OmniBoundingVolume())
        self._assembly_hover_np.node().setFinal(True)

        self._snap_markers_np: NodePath = self.render.attachNewNode("snap_markers")
        self._snap_markers_np.show(MAIN_CAMERA_MASK)
        self._snap_markers_np.hide(PICK_CAMERA_MASK)
        self._snap_markers_np.hide(OUTLINE_CAMERA_MASK)
        self._snap_markers_np.node().setBounds(OmniBoundingVolume())
        self._snap_markers_np.node().setFinal(True)

        self._assembly: Assembly | None = None
        self._poi_cache: POIGeometryCache = POIGeometryCache()

        self._pick_registry = PickRegistry()
        self._renderer = PandaAssemblyRenderer(config=self._config)
        self._renderer.set_pick_registry(self._pick_registry)
        self._renderer.set_hlr_depth_texture(self._depth_texture)

        self._highlight = HighlightManager(
            self._config.highlight,
            self._renderer,
            self._apply_edge_shader,
            self._apply_vertex_marker_shader,
        )

        self._pick_buffer = PickBuffer(
            engine=self.graphicsEngine,
            pipe=self.pipe,
            host=self._buffer,
            render=self.render,
            main_lens=self.camLens,
            width=width,
            height=height,
        )

        self._outline_buffer = OutlineBuffer(
            engine=self.graphicsEngine,
            pipe=self.pipe,
            host=self._buffer,
            render=self.render,
            main_lens=self.camLens,
            width=width,
            height=height,
            config=self._config.highlight,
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
        self._depth_texture = Texture()
        self._buffer.addRenderTexture(
            self._depth_texture,
            GraphicsOutput.RTMBindOrCopy,
            GraphicsOutput.RTPDepth,
        )

        dr = self._buffer.makeDisplayRegion()
        dr.setCamera(self.cam)
        for i in range(self.win.getNumDisplayRegions()):
            self.win.getDisplayRegion(i).setActive(False)

    @staticmethod
    def _studio_env_vec(dirs: np.ndarray) -> np.ndarray:
        """Vectorized CPU evaluation of studioEnv(dir, blur=0) for cubemap baking.

        Parameters
        ----------
        dirs : ndarray of shape (..., 3)
            Normalized direction vectors.

        Returns
        -------
        ndarray of shape (..., 3)
            Linear-space RGB values.
        """
        up = dirs[..., 1]
        floor_c = np.array([0.04, 0.04, 0.05], dtype=np.float32)
        ceil_c = np.array([0.55, 0.58, 0.65], dtype=np.float32)
        t = up * 0.5 + 0.5
        col = floor_c * (1.0 - t[..., None]) + ceil_c * t[..., None]

        def _ss(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
            v = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
            return v * v * (3.0 - 2.0 * v)

        sb1 = _ss(-0.1, 0.5, dirs[..., 0]) * _ss(-0.2, 0.6, up)
        sb1_sharp = sb1 * sb1 * sb1
        col += np.array([1.0, 1.0, 1.1]) * sb1_sharp[..., None]

        sb2 = _ss(-0.1, 0.4, -dirs[..., 0]) * _ss(-0.3, 0.2, up)
        col += np.array([0.15, 0.16, 0.19]) * sb2[..., None]

        overhead = np.maximum(up, 0.0) ** 3
        col += np.array([0.35, 0.35, 0.40]) * overhead[..., None]

        rear = _ss(-0.2, 0.5, -dirs[..., 2]) * _ss(-0.5, 0.1, up)
        col += np.array([0.10, 0.11, 0.14]) * rear[..., None]

        horiz_band = (1.0 - np.abs(up)) ** 6
        col += np.array([0.12, 0.12, 0.14]) * horiz_band[..., None]

        return col

    def _generate_env_cubemap(self, size: int = 128) -> Texture:
        """Bake the analytical studioEnv() into a cubemap with mipmaps for roughness LOD."""
        _FACE_AXES = [
            (np.array([1, 0, 0]), np.array([0, 0, -1]), np.array([0, -1, 0])),    # +X
            (np.array([-1, 0, 0]), np.array([0, 0, 1]), np.array([0, -1, 0])),    # -X
            (np.array([0, 1, 0]), np.array([1, 0, 0]), np.array([0, 0, 1])),      # +Y
            (np.array([0, -1, 0]), np.array([1, 0, 0]), np.array([0, 0, -1])),    # -Y
            (np.array([0, 0, 1]), np.array([1, 0, 0]), np.array([0, -1, 0])),     # +Z
            (np.array([0, 0, -1]), np.array([-1, 0, 0]), np.array([0, -1, 0])),   # -Z
        ]

        coords = (np.arange(size, dtype=np.float32) + 0.5) / size * 2.0 - 1.0
        u_grid, v_grid = np.meshgrid(coords, coords)

        all_faces = np.empty((6, size, size, 4), dtype=np.uint8)
        for fi, (fwd, right, up) in enumerate(_FACE_AXES):
            dirs = (
                fwd.astype(np.float32)[None, None, :]
                + right.astype(np.float32)[None, None, :] * u_grid[:, :, None]
                + up.astype(np.float32)[None, None, :] * v_grid[:, :, None]
            )
            dirs /= np.maximum(np.linalg.norm(dirs, axis=2, keepdims=True), 1e-8)
            rgb = self._studio_env_vec(dirs)
            all_faces[fi, :, :, :3] = np.clip(rgb * 255, 0, 255).astype(np.uint8)
            all_faces[fi, :, :, 3] = 255

        tex = Texture("env_cubemap")
        tex.setupCubeMap(size, Texture.TUnsignedByte, Texture.FRgba)
        tex.setRamImageAs(all_faces.tobytes(), "RGBA")
        tex.setMinfilter(Texture.FTLinear)
        tex.setMagfilter(Texture.FTLinear)
        tex.setWrapU(Texture.WMClamp)
        tex.setWrapV(Texture.WMClamp)
        return tex

    def resize_offscreen(self, width: int, height: int) -> None:
        """Recreate the offscreen buffer at a new size."""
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
        self._depth_texture = Texture()
        self._buffer.addRenderTexture(
            self._depth_texture,
            GraphicsOutput.RTMBindOrCopy,
            GraphicsOutput.RTPDepth,
        )

        dr = self._buffer.makeDisplayRegion()
        dr.setCamera(self.cam)

        if isinstance(self.camLens, OrthographicLens):
            self._apply_ortho_film_size()
        else:
            self.camLens.setAspectRatio(width / max(height, 1))
        self.render.setShaderInput("u_viewport_size", LVecBase2f(width, height))

        self._gizmo.recreate_display_region(self._buffer, width, height)
        self._pick_buffer.resize(self._buffer, width, height)
        self._outline_buffer.resize(self._buffer, width, height)
        self._assembly_container.setShaderInput("u_scene_depth_tex", self._depth_texture)
        if hasattr(self, "_renderer"):
            self._renderer.set_hlr_depth_texture(self._depth_texture)

    def get_qimage(self) -> QImage | None:
        """Render one frame and return it as a QImage (BGRA, top-to-bottom)."""
        self.taskMgr.step()
        self.graphicsEngine.renderFrame()

        ram = self._render_texture.getRamImage()
        if not ram:
            return None

        w = self._render_texture.getXSize()
        h = self._render_texture.getYSize()
        self._qimage_data = np.frombuffer(
            bytes(ram), dtype=np.uint8,
        ).reshape(h, w, 4)[::-1].tobytes()
        return QImage(self._qimage_data, w, h, w * 4, QImage.Format.Format_ARGB32)

    # -- Camera controls (driven by Qt mouse events) -----------------------

    def _ortho_film_height(self) -> float:
        """Compute ortho film height matching the perspective vertical extent at cam_distance.

        ``config.camera.fov`` is the *horizontal* FOV (Panda3D ``setFov``
        semantics).  The vertical extent at distance *d* is
        ``2 * d * tan(hfov/2) / aspect``, which is what we need for the
        ortho film *height*.
        """
        half_hfov = math.radians(self._config.camera.fov) / 2.0
        aspect = self._width / max(self._height, 1)
        return 2.0 * self.cam_distance * math.tan(half_hfov) / aspect

    def _apply_ortho_film_size(self) -> None:
        if isinstance(self.camLens, OrthographicLens):
            aspect = self._width / max(self._height, 1)
            film_h = self._ortho_film_height()
            self.camLens.setFilmSize(film_h * aspect, film_h)

    def _sync_hlr_view(self) -> None:
        if not hasattr(self, "_renderer"):
            return
        cam = self.camera.getPos(self.render)
        tgt = self.cam_target.getPos(self.render)
        view_dir = tgt - cam
        projection = ProjectionMode.ORTHOGRAPHIC if self.is_orthographic else ProjectionMode.PERSPECTIVE
        self._renderer.set_hlr_view(
            projection=projection,
            camera_position=(cam.getX(), cam.getY(), cam.getZ()),
            view_direction=(view_dir.getX(), view_dir.getY(), view_dir.getZ()),
        )

    def update_camera(self) -> None:
        rad_pitch = math.radians(self.cam_pitch)
        rad_yaw = math.radians(self.cam_yaw)
        x = self.cam_distance * cos(rad_pitch) * sin(rad_yaw)
        y = -self.cam_distance * cos(rad_pitch) * cos(rad_yaw)
        z = self.cam_distance * sin(rad_pitch)
        tx, ty, tz = (
            self.cam_target.getX(),
            self.cam_target.getY(),
            self.cam_target.getZ(),
        )
        self.camera.setPos(tx + x, ty + y, tz + z)
        # lookAt(Point3) computes orientation from world-space coordinates
        # without NodePath-relative transforms that could trigger singular-matrix warnings.
        self.camera.lookAt(LPoint3f(tx, ty, tz))
        self._apply_ortho_film_size()
        if self._last_fit_radius is not None:
            self._update_lens_near_far(self._last_fit_radius)
        self._gizmo.sync_rotation(self.cam_yaw, self.cam_pitch)
        self._sync_hlr_view()
        if hasattr(self, "_outline_buffer"):
            self._outline_buffer.sync_camera(self.cam)

    def orbit(self, dx: float, dy: float) -> None:
        """Rotate camera around target.  *dx*/*dy* are normalised deltas."""
        self.cam_yaw -= dx * 200
        self.cam_pitch = max(-89, min(89, self.cam_pitch - dy * 200))
        self.update_camera()

    def pan(self, dx: float, dy: float) -> None:
        """Translate camera target.  *dx*/*dy* are normalised deltas.
        Computes right/up from yaw/pitch to avoid getMat() singular matrix."""
        rad_pitch = math.radians(self.cam_pitch)
        rad_yaw = math.radians(self.cam_yaw)
        # Right = forward × world_up (Z), normalised
        right_x = cos(rad_yaw)
        right_y = sin(rad_yaw)
        right_z = 0.0
        # Up = right × forward
        up_x = -sin(rad_pitch) * sin(rad_yaw)
        up_y = sin(rad_pitch) * cos(rad_yaw)
        up_z = cos(rad_pitch)

        scale = self.cam_distance * 0.2
        pos = self.cam_target.getPos()
        self.cam_target.setPos(
            pos.getX() - right_x * dx * scale - up_x * dy * scale,
            pos.getY() - right_y * dx * scale - up_y * dy * scale,
            pos.getZ() - right_z * dx * scale - up_z * dy * scale,
        )
        self.update_camera()

    def zoom(self, factor: float) -> None:
        """Multiply camera distance by *factor* (< 1 zooms in)."""
        self.cam_distance *= factor
        self._clamp_cam_distance()
        if self._last_fit_radius is not None:
            self._update_lens_near_far(self._last_fit_radius)
        self.update_camera()

    def _clamp_cam_distance(self) -> None:
        """Keep camera distance within a safe range to preserve float precision."""
        if self._last_fit_radius is not None:
            r = self._last_fit_radius
            self.cam_distance = max(r * 1e-4, min(self.cam_distance, r * 200.0))
        else:
            self.cam_distance = max(1e-3, min(self.cam_distance, 1e7))

    # -- View commands (toolbar actions) ------------------------------------

    def _update_lens_near_far(self, radius: float) -> None:
        """Adapt the near/far planes to the current model size and camera distance.

        Must support models from < 1 mm to > 100 m without Z-fighting or
        clipping.

        Perspective — depth precision is non-linear (1/z), so keeping the
        far/near ratio small is critical.  The minimum near is proportional
        to *radius* so sub-millimetre objects are never clipped.

        Orthographic — depth is linear and unaffected by the far/near ratio,
        so a wider range is acceptable.  We still compute tight bounds to
        avoid clipping when zoomed into very small models.
        """
        dist = self.cam_distance
        if self.is_orthographic:
            near = max(dist * 0.001, (dist - radius) * 0.005)
            far = (dist + radius) * 3.0
        else:
            near = max(dist * 0.001, (dist - radius) * 0.005)
            far = (dist + radius) * 2.0
        near = max(near, 1e-6)
        far = max(far, near * 10.0)
        self.camLens.setNearFar(near, far)
        self._pick_buffer.update_lens(self.camLens)
        self._outline_buffer.update_lens(self.camLens)

    def _update_ground_shadow(self, min_pt, max_pt, radius: float) -> None:
        """Position and scale the ground shadow oval beneath the model."""
        cx = (min_pt.getX() + max_pt.getX()) * 0.5
        cy = (min_pt.getY() + max_pt.getY()) * 0.5
        z_bottom = min_pt.getZ()
        sx = (max_pt.getX() - min_pt.getX()) * 0.7
        sy = (max_pt.getY() - min_pt.getY()) * 0.7
        s = max(sx, sy, radius * 0.5)
        self._ground_shadow_np.setPos(cx, cy, z_bottom - radius * 0.01)
        self._ground_shadow_np.setScale(s, s, 1.0)
        self._ground_shadow_np.show()

    def fit_all(self) -> None:
        """Move the camera so the currently visible geometry fits in the viewport.

        In isolate mode, fits only the visible instances; otherwise fits the whole assembly.
        """
        padding = self._config.camera.fit_padding
        bounds = self._renderer.get_visible_bounds()
        if not bounds:
            bounds = self._assembly_container.getTightBounds()
        if not bounds:
            return

        min_pt, max_pt = bounds
        center = (min_pt + max_pt) * 0.5
        radius = (max_pt - center).length()
        if radius < 1e-6:
            return

        self.cam_target.setPos(center)

        half_fov = math.radians(self._config.camera.fov) / 2.0
        self.cam_distance = (radius / math.sin(half_fov)) * padding
        self._last_fit_radius = radius
        self._update_lens_near_far(radius)
        self.update_camera()
        self._update_ground_shadow(min_pt, max_pt, radius)

    def fit_to_selection(self, instance_ids: set[UUID]) -> None:
        """Move the camera so the given instances fit in the viewport (Zoom to Selection)."""
        padding = self._config.camera.fit_padding
        bounds = self._renderer.get_bounds_for_instance_ids(instance_ids)
        if not bounds:
            return
        min_pt, max_pt = bounds
        center = (min_pt + max_pt) * 0.5
        radius = (max_pt - center).length()
        if radius < 1e-6:
            return
        self.cam_target.setPos(center)
        half_fov = math.radians(self._config.camera.fov) / 2.0
        self.cam_distance = (radius / math.sin(half_fov)) * padding
        self._last_fit_radius = radius
        self._update_lens_near_far(radius)
        self.update_camera()

    @property
    def is_orthographic(self) -> bool:
        return isinstance(self.camLens, OrthographicLens)

    def set_orthographic(self, enabled: bool) -> None:
        """Switch between perspective and orthographic projection.

        Matches the visible vertical extent so objects stay the same
        screen size and position after the switch.
        """
        if enabled == self.is_orthographic:
            return

        c = self._config.camera
        aspect = self._width / max(self._height, 1)

        if enabled:
            lens = OrthographicLens()
            film_h = self._ortho_film_height()
            lens.setFilmSize(film_h * aspect, film_h)
        else:
            film_h = self.camLens.getFilmSize()[1]

            lens = PerspectiveLens()
            lens.setFov(c.fov)
            lens.setAspectRatio(aspect)

            vfov_rad = math.radians(lens.getVfov())
            self.cam_distance = film_h / (2.0 * math.tan(vfov_rad / 2.0))

        self.cam.node().setLens(lens)
        self.camLens = lens
        if self._last_fit_radius is not None:
            self._update_lens_near_far(self._last_fit_radius)
        else:
            lens.setNearFar(c.near, c.far)
            self._pick_buffer.update_lens(lens)
            self._outline_buffer.update_lens(lens)
        self.update_camera()

    _VIEW_PRESETS: dict[ViewPreset, tuple[float, float]] = {
        ViewPreset.FRONT: (0.0, 0.0),
        ViewPreset.BACK: (180.0, 0.0),
        ViewPreset.RIGHT: (90.0, 0.0),
        ViewPreset.LEFT: (-90.0, 0.0),
        ViewPreset.TOP: (0.0, 89.0),
        ViewPreset.BOTTOM: (0.0, -89.0),
        ViewPreset.ISOMETRIC: (45.0, 35.264),
    }

    def set_view_preset(self, preset: ViewPreset) -> None:
        """Set camera to a named standard view and fit the model."""
        yaw, pitch = self._VIEW_PRESETS[preset]
        self.cam_yaw = yaw
        self.cam_pitch = pitch
        self.fit_all()

    # -- Edge shader helper ------------------------------------------------

    def _apply_edge_shader(
        self, np_: NodePath, thickness_px: float, color: tuple[float, ...],
    ) -> None:
        """Apply the GPU edge shader with all required uniforms."""
        np_.setShader(Shader.make(Shader.SL_GLSL, EDGE_VERT, EDGE_FRAG), 2)
        np_.setShaderInput("u_thickness_px", thickness_px)
        np_.setShaderInput("u_color", Vec4(*color))
        np_.setShaderInput("u_viewport_size", LVecBase2f(self._width, self._height))
        np_.setLightOff(2)
        np_.setTwoSided(True)

    def _apply_vertex_marker_shader(
        self, np_: NodePath, radius_px: float, color: tuple[float, ...],
    ) -> None:
        """Apply the screen-space crosshair shader (constant pixel radius)."""
        np_.setShader(
            Shader.make(Shader.SL_GLSL, VERTEX_MARKER_VERT, VERTEX_MARKER_FRAG), 2
        )
        np_.setShaderInput("u_marker_radius_px", radius_px)
        np_.setShaderInput(
            "u_arm_width_px",
            float(self._config.highlight.vertex_marker_arm_width_px),
        )
        np_.setShaderInput("u_color", Vec4(*color))
        np_.setShaderInput("u_viewport_size", LVecBase2f(self._width, self._height))
        np_.setLightOff(2)
        np_.setTwoSided(True)

    # -- Assembly ----------------------------------------------------------

    def load_assembly(self, assembly: Assembly) -> None:
        """Clear existing geometry and render a new assembly."""
        self._last_fit_radius = None
        self._pick_registry.clear()
        self._highlight.clear_highlight(self._hover_highlight_np)
        self._highlight.clear_highlight(self._selection_highlight_np)
        self._highlight.clear_highlight(self._assembly_hover_np)
        self._clear_snap_children()
        self._assembly_container.removeNode()
        self._assembly_container = self.render.attachNewNode("assembly")
        self._assembly_container.setShaderInput("u_pick_mode", 0)
        self._assembly_container.setShaderInput("u_point_size", 1.0)
        self._assembly_container.setShaderInput("u_scene_depth_tex", self._depth_texture)
        self._assembly_container.setShaderInput("u_env_map", self._env_cubemap)
        self._renderer = PandaAssemblyRenderer(config=self._config)
        self._renderer.set_pick_registry(self._pick_registry)
        self._renderer.set_hlr_depth_texture(self._depth_texture)
        self._renderer.set_viewport_size(float(self._width), float(self._height))
        self._sync_hlr_view()
        self._renderer.render_assembly(assembly, self._assembly_container)
        # WORKAROUND: Panda3D frustum-culling bug with OrthographicLens.
        # When the ortho film size is large (models ≥ ~10 m), the bounding-
        # sphere vs. ortho-frustum test produces false negatives and entire
        # sub-trees are culled even though they are fully inside the view
        # volume.  Setting OmniBoundingVolume + setFinal bypasses per-node
        # culling for all assembly geometry.  The GPU still clips against the
        # near/far planes, so the only cost is a few extra draw calls for
        # nodes that would have been culled in perspective mode.
        self._assembly_container.node().setBounds(OmniBoundingVolume())
        self._assembly_container.node().setFinal(True)
        self._assembly = assembly
        self._poi_cache.clear()
        self._highlight.clear_cache()
        self._highlight.set_renderer(self._renderer)
        self._cache_instances(assembly)

    def update_visibility(self, instance_id: UUID, visible: bool) -> None:
        """Show/hide a single component instance by id."""
        self._renderer.update_visibility(instance_id, visible)
        if not visible:
            if self._hover_instance_id == instance_id:
                self._highlight.clear_highlight(self._hover_highlight_np)
                self._hover_instance_id = None
            if self._selection_instance_id == instance_id:
                self._highlight.clear_highlight(self._selection_highlight_np)
                self._selection_instance_id = None

    def set_ghosted_instances(self, ghosted_ids: set[UUID]) -> None:
        """Apply ghost mode: instances in *ghosted_ids* get reduced opacity; others normal."""
        self._renderer.set_ghosted_instances(ghosted_ids)
        self._outline_buffer.set_active(bool(ghosted_ids))

    def set_isolated_instances(self, visible_ids: set[UUID] | None) -> None:
        """Show only instances in *visible_ids*; hide the rest. None = clear isolate."""
        self._renderer.set_isolated_instances(visible_ids)
        self._outline_buffer.set_active(False)

    def set_inspection_mode(self, mode: InspectionMode, active_id: UUID | None) -> None:
        """Set inspection mode: active instance drawn transparent when ON (instance scope only)."""
        self._renderer.set_inspection_mode(mode, active_id)

    def set_snap_hover(self, world_pos: Point3 | None) -> None:
        """Show cyan crosshair at snap position (hover). None clears."""
        self._clear_snap_children()
        if world_pos is not None:
            self._add_snap_marker(world_pos, self._config.highlight.snap_marker_hover, is_hover=True)

    def set_snap_points(self, points: list[Point3]) -> None:
        """Show white crosshairs at clicked measurement points."""
        self._clear_snap_children()
        for pos in points:
            self._add_snap_marker(pos, self._config.highlight.snap_marker_clicked, is_hover=False)

    def set_snap_hover_and_points(
        self,
        hover_pos: Point3 | None,
        points: list[Point3],
        candidates: list[Point3] | None = None,
    ) -> None:
        """Set hover marker, clicked points, and optional candidate markers.

        All candidate POIs (including the snap target) are drawn at the same
        size and color.  Clicked points are drawn in white on top.
        """
        self._clear_snap_children()
        h = self._config.highlight
        radius = h.vertex_marker_radius_px
        shown: set[tuple[float, float, float]] = set()
        if candidates:
            for pos in candidates:
                self._add_snap_marker_custom(pos, h.snap_marker_hover, radius, bin_sort=90)
                shown.add(pos)
        if hover_pos is not None and hover_pos not in shown:
            self._add_snap_marker_custom(hover_pos, h.snap_marker_hover, radius, bin_sort=90)
        for pos in points:
            self._add_snap_marker_custom(pos, h.snap_marker_clicked, radius, bin_sort=100)

    def clear_snap(self) -> None:
        """Clear all snap markers (hover + clicked)."""
        self._clear_snap_children()

    def get_poi_cache(self) -> POIGeometryCache:
        """Return the POI cache for SnapResolver and measurement."""
        return self._poi_cache

    def _clear_snap_children(self) -> None:
        while self._snap_markers_np.getNumChildren() > 0:
            self._snap_markers_np.getChild(0).removeNode()

    def _add_snap_marker(
        self,
        world_pos: Point3,
        color: tuple[float, float, float, float],
        *,
        is_hover: bool,
    ) -> None:
        """Add a single snap crosshair at world position (same size for hover and clicked)."""
        radius_px = self._config.highlight.vertex_marker_radius_px
        self._add_snap_marker_custom(
            world_pos, color, radius_px, bin_sort=110 if is_hover else 100,
        )

    def _add_snap_marker_custom(
        self,
        world_pos: Point3,
        color: tuple[float, float, float, float],
        radius_px: float,
        bin_sort: int,
    ) -> None:
        """Add a snap crosshair with explicit radius and bin sort."""
        node = build_vertex_marker_geom(world_pos)
        np_ = self._snap_markers_np.attachNewNode(node)
        self._apply_vertex_marker_shader(np_, radius_px, color)
        np_.setBin("fixed", bin_sort)
        np_.setDepthWrite(False)
        np_.setDepthTest(True)
        np_.setDepthOffset(1)

    def set_view_mode(self, mode: ViewMode) -> None:
        """Set display mode: shaded, shaded with edges, or wireframe."""
        self._renderer.set_view_mode(mode)

    def set_user_transparency(self, instance_id: UUID, alpha: float | None) -> None:
        """Set or clear per-instance transparency (Make Transparent / Reset)."""
        self._renderer.set_user_transparency(instance_id, alpha)

    def apply_material_pbr(self, instance_id: UUID, material: Material | None) -> None:
        """Set PBR shader uniforms for *instance_id* from *material*."""
        self._renderer.apply_material_pbr(instance_id, material)

    # -- Projection -------------------------------------------------------

    def project_world_to_screen(self, world_pos: Point3) -> tuple[float, float] | None:
        """Project a world-space point to screen pixel coordinates.

        Returns (x, y) in buffer pixel space (origin bottom-left), or None if
        the projection fails (behind camera / degenerate lens).
        """
        pt = LPoint3f(world_pos[0], world_pos[1], world_pos[2])
        view_pt = self.camera.getRelativePoint(self.render, pt)
        ndc_out = LPoint3f()
        if not self.camLens.project(view_pt, ndc_out):
            return None
        ndc_x = ndc_out.getX()
        ndc_y = ndc_out.getY()
        px = (ndc_x + 1.0) * 0.5 * self._width
        py = (ndc_y + 1.0) * 0.5 * self._height
        return (px, py)

    # -- Picking -----------------------------------------------------------

    def pick(self, x: int, y: int, mode: PickMode) -> PickResult | None:
        """Perform a GPU pick at pixel coordinates *(x, y)*."""
        mode_int = {
            PickMode.INSTANCE: 0,
            PickMode.FACE: 1,
            PickMode.EDGE: 2,
            PickMode.VERTEX: 3,
        }[mode]

        self._assembly_container.setShaderInput("u_pick_mode", mode_int)
        cam_pos = self.camera.getPos()
        tgt = self.cam_target.getPos()
        self._pick_buffer.sync_camera_transform(
            cam_pos.getX(), cam_pos.getY(), cam_pos.getZ(),
            tgt.getX(), tgt.getY(), tgt.getZ(),
        )

        h = self._config.highlight
        if mode == PickMode.EDGE:
            r, g, b = self._pick_buffer.render_and_read_most_frequent(
                x, y, radius=h.pick_radius_edge,
            )
        elif mode == PickMode.VERTEX:
            r, g, b = self._pick_buffer.render_and_read_closest(
                x, y, radius=h.pick_radius_vertex,
            )
        else:
            r, g, b = self._pick_buffer.render_and_read(x, y)

        pick_id = PickRegistry.color_to_id(r, g, b)
        if pick_id == 0:
            return None
        return self._pick_registry.lookup(pick_id)

    def pick_topology_priority(
        self,
        x: int,
        y: int,
        cancelled: Callable[[], bool] | None = None,
    ) -> PickResult | None:
        """Pick with priority: vertex, then edge, then face. Returns first hit.

        *cancelled*, if provided, is called between GPU passes.  When it
        returns ``True`` the remaining picks are skipped (returns ``None``).
        """
        for mode in (PickMode.VERTEX, PickMode.EDGE, PickMode.FACE):
            if cancelled is not None and cancelled():
                return None
            result = self.pick(x, y, mode)
            if result is not None:
                return result
        return None

    def pick_hover_topology(
        self,
        x: int,
        y: int,
        face_result: PickResult | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> PickResult | None:
        """Fast hover pick: edge only, reusing a pre-computed face result.

        Skips the vertex pass (only useful on click) and avoids a
        redundant face GPU pass when the caller already has a face hit.
        """
        if cancelled is not None and cancelled():
            return None
        edge = self.pick(x, y, PickMode.EDGE)
        if edge is not None:
            return edge
        return face_result

    def pick_all(
        self,
        x: int,
        y: int,
        *,
        exclude_ghosted_from_topology: bool = False,
        active_instance_id: object | None = None,
    ) -> list[PickResult]:
        """Collect all pickable hits under cursor within radius, sorted by depth (closest first).

        Popup contents: ghosted instances + faces/edges/vertices of selected instance.
        When exclude_ghosted_from_topology is True (INSTANCE scope), ghosted instances are
        hidden from FACE/EDGE/VERTEX picks so the hit sees through to the selected instance.
        When active_instance_id is set, topology modes are skipped if no instance hits
        land on the active instance (avoids wasted GPU renders).
        """
        radius = self._config.highlight.pick_radius
        _MODE_INT = {PickMode.INSTANCE: 0, PickMode.FACE: 1, PickMode.EDGE: 2, PickMode.VERTEX: 3}
        _TOPOLOGY_MODES = (PickMode.VERTEX, PickMode.EDGE, PickMode.FACE)
        mode_priority = {m: i for i, m in enumerate((*_TOPOLOGY_MODES, PickMode.INSTANCE))}

        seen: set[tuple[object, ...]] = set()
        weighted: list[tuple[int, int, PickResult]] = []

        cam_pos = self.camera.getPos()
        tgt = self.cam_target.getPos()
        self._pick_buffer.sync_camera_transform(
            cam_pos.getX(), cam_pos.getY(), cam_pos.getZ(),
            tgt.getX(), tgt.getY(), tgt.getZ(),
        )

        def _collect_hits(mode: PickMode, hits: list[tuple[int, int]]) -> None:
            for pick_id, dist_sq in hits:
                result = self._pick_registry.lookup(pick_id)
                if result is None:
                    continue
                key = (result.mode, result.instance_id, result.face_index,
                       result.edge_index, result.vertex_index)
                if key in seen:
                    continue
                seen.add(key)
                weighted.append((dist_sq, mode_priority[mode], result))

        try:
            # Instance pass first (multi-pass occlusion for overlapping ghosted instances)
            occlusion_hidden: set[object] = set()
            for _ in range(12):
                self._renderer.set_occlusion_hidden(occlusion_hidden)
                self._assembly_container.setShaderInput("u_pick_mode", _MODE_INT[PickMode.INSTANCE])
                hits = self._pick_buffer.render_and_scan_all(x, y, radius=radius)
                new_ids: set[object] = set()
                for pick_id, dist_sq in hits:
                    result = self._pick_registry.lookup(pick_id)
                    if result is None or result.mode != PickMode.INSTANCE:
                        continue
                    key = (result.mode, result.instance_id, result.face_index,
                           result.edge_index, result.vertex_index)
                    if key in seen:
                        continue
                    seen.add(key)
                    weighted.append((dist_sq, mode_priority[PickMode.INSTANCE], result))
                    new_ids.add(result.instance_id)
                if not new_ids:
                    break
                occlusion_hidden |= new_ids

            # Topology passes: skip if active instance wasn't hit (no topology to show)
            has_active_hit = active_instance_id is None or any(
                r.instance_id == active_instance_id for _, _, r in weighted
            )
            self._renderer.set_occlusion_hidden(set())
            if has_active_hit:
                for mode in _TOPOLOGY_MODES:
                    if exclude_ghosted_from_topology:
                        self._renderer.set_ghosted_pickable(False)
                    self._assembly_container.setShaderInput("u_pick_mode", _MODE_INT[mode])
                    hits = self._pick_buffer.render_and_scan_all(x, y, radius=radius)
                    _collect_hits(mode, hits)
        finally:
            if exclude_ghosted_from_topology:
                self._renderer.set_ghosted_pickable(True)
            self._renderer.set_occlusion_hidden(set())

        weighted.sort(key=lambda t: (t[0], t[1]))
        return [r for _, _, r in weighted]

    def resolve_brep_edge_index(
        self, part: PartDefinition, boundary_edge_index: int,
    ) -> int | None:
        """Map a boundary-polyline edge index (from picking) to its B-Rep edge index."""
        brep_map = self._renderer.get_boundary_to_brep_map(part)
        if 0 <= boundary_edge_index < len(brep_map):
            return brep_map[boundary_edge_index]
        return None

    def get_boundary_polyline(
        self, part: PartDefinition, boundary_edge_index: int,
    ) -> list[Point3] | None:
        """Return the boundary polyline for a given edge pick index (part-local space)."""
        polys = self._renderer.get_boundary_polylines(part)
        if 0 <= boundary_edge_index < len(polys):
            return polys[boundary_edge_index]
        return None

    # -- Highlighting ------------------------------------------------------

    def set_hover_highlight(self, result: PickResult | None) -> None:
        self._highlight.clear_highlight(self._assembly_hover_np)
        self._highlight.clear_highlight(self._hover_highlight_np)
        self._hover_instance_id = result.instance_id if result else None
        if result is not None:
            self._highlight.build_highlight(result, self._hover_highlight_np, is_hover=True)

    def set_assembly_hover_instances(self, instance_ids: set[UUID] | None) -> None:
        """Highlight all instances in *instance_ids* with yellow boundary edges (e.g. assembly tree hover)."""
        self._highlight.clear_highlight(self._hover_highlight_np)
        self._hover_instance_id = None
        self._highlight.clear_highlight(self._assembly_hover_np)
        if instance_ids:
            self._highlight.build_assembly_hover(instance_ids, self._assembly_hover_np)

    def set_selection_highlight(self, result: PickResult | None) -> None:
        self._highlight.clear_highlight(self._selection_highlight_np)
        self._selection_instance_id = result.instance_id if result else None
        if result is not None:
            self._highlight.build_highlight(result, self._selection_highlight_np, is_hover=False)

    # -- POI cache (lazy, per-part) ----------------------------------------

    def get_pois_for_instance(self, instance_id: UUID) -> list[POIEntry]:
        """
        Get POI entries for an instance, building on demand if not yet cached.

        Returns entries in part-local space. Use entry.to_world(instance.transform)
        for world-space position.
        """
        instance = self._highlight.instance_cache.get(instance_id)
        if instance is None:
            return []
        return get_or_build_pois(self._poi_cache, instance.part)

    # -- Instance cache (for highlight lookup) -----------------------------

    def _cache_instances(self, node: Assembly | ComponentInstance) -> None:
        if isinstance(node, ComponentInstance):
            self._highlight.instance_cache[node.id] = node
        else:
            for child in node.nodes:
                self._cache_instances(child)

    # -- Lifecycle ---------------------------------------------------------

    def shutdown(self) -> None:
        """Stop rendering. Called before process exit."""
        self.taskMgr.stop()
        if hasattr(self, "_outline_buffer"):
            self._outline_buffer.destroy()
        if hasattr(self, "_pick_buffer"):
            self._pick_buffer.destroy()
