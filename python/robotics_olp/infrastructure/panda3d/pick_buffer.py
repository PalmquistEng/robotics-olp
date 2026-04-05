"""Offscreen pick buffer for GPU ID-buffer picking.

Renders the same scene graph through a separate camera that uses
``setTagStateKey("pick")`` so only tagged nodes (assembly instances) get
the flat-color pick shader.  Non-tagged helpers (grid, axes, background)
are excluded via ``BitMask32`` camera masks.

The buffer is rendered **on demand** (not every frame) and the pixel at
the requested coordinates is read back from RAM.
"""

from __future__ import annotations

import numpy as np
from panda3d.core import (
    AntialiasAttrib,
    BitMask32,
    Camera,
    ColorBlendAttrib,
    DepthTestAttrib,
    DepthWriteAttrib,
    FrameBufferProperties,
    GraphicsEngine,
    GraphicsOutput,
    GraphicsPipe,
    LColor,
    Lens,
    NodePath,
    RenderState,
    Shader,
    ShaderAttrib,
    Texture,
    TransparencyAttrib,
    WindowProperties,
)

from robotics_olp.infrastructure.panda3d.shaders import (
    PICK_FRAG,
    PICK_OVERLAY_FRAG,
    PICK_OVERLAY_VERT,
    PICK_VERT,
)

MAIN_CAMERA_MASK = BitMask32.bit(0)
PICK_CAMERA_MASK = BitMask32.bit(1)
OUTLINE_CAMERA_MASK = BitMask32.bit(2)
BOTH_CAMERA_MASK = MAIN_CAMERA_MASK | PICK_CAMERA_MASK


class PickBuffer:
    """GPU pick buffer that renders entity IDs as flat colors.

    Parameters
    ----------
    engine : GraphicsEngine
        The Panda3D graphics engine (``base.graphicsEngine``).
    pipe : GraphicsPipe
        The graphics pipe.
    host : GraphicsOutput
        An existing output to share the GSG with (the main render buffer).
    render : NodePath
        The scene-graph root.
    main_lens : Lens
        The main camera lens (shared so pick camera always matches).
    width, height : int
        Initial buffer dimensions.
    """

    def __init__(
        self,
        engine: GraphicsEngine,
        pipe: GraphicsPipe,
        host: GraphicsOutput,
        render: NodePath,
        main_lens: Lens,
        width: int,
        height: int,
    ) -> None:
        self._engine = engine
        self._pipe = pipe
        self._render = render

        self._lens = main_lens
        self._width = width
        self._height = height

        self._cam_np = self._make_pick_camera(render)
        self._buffer, self._texture = self._make_buffer(
            host, width, height,
        )

    # -- Construction helpers ----------------------------------------------

    def _make_pick_camera(self, render: NodePath) -> NodePath:
        cam_node = Camera("pick_cam")
        cam_node.setLens(self._lens)
        cam_node.setCameraMask(PICK_CAMERA_MASK)

        pick_shader = Shader.make(Shader.SL_GLSL, PICK_VERT, PICK_FRAG)
        shader_attrib = ShaderAttrib.make(pick_shader, 100)
        shader_attrib = shader_attrib.setFlag(ShaderAttrib.F_shader_point_size, True)
        pick_state = RenderState.makeEmpty()
        pick_state = pick_state.setAttrib(shader_attrib)
        pick_state = pick_state.setAttrib(TransparencyAttrib.make(TransparencyAttrib.MNone))
        pick_state = pick_state.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MNone))
        pick_state = pick_state.setAttrib(AntialiasAttrib.make(AntialiasAttrib.MNone))
        pick_state = pick_state.setAttrib(DepthTestAttrib.make(DepthTestAttrib.MLessEqual))
        pick_state = pick_state.setAttrib(DepthWriteAttrib.make(DepthWriteAttrib.MOn))
        cam_node.setTagStateKey("pick")
        cam_node.setTagState("on", pick_state)

        overlay_shader = Shader.make(
            Shader.SL_GLSL, PICK_OVERLAY_VERT, PICK_OVERLAY_FRAG
        )
        overlay_sa = ShaderAttrib.make(overlay_shader, 100)
        overlay_sa = overlay_sa.setFlag(ShaderAttrib.F_shader_point_size, True)
        overlay_state = RenderState.makeEmpty()
        overlay_state = overlay_state.setAttrib(overlay_sa)
        overlay_state = overlay_state.setAttrib(TransparencyAttrib.make(TransparencyAttrib.MNone))
        overlay_state = overlay_state.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MNone))
        overlay_state = overlay_state.setAttrib(AntialiasAttrib.make(AntialiasAttrib.MNone))
        overlay_state = overlay_state.setAttrib(DepthTestAttrib.make(DepthTestAttrib.MLessEqual))
        overlay_state = overlay_state.setAttrib(DepthWriteAttrib.make(DepthWriteAttrib.MOn))
        cam_node.setTagState("overlay", overlay_state)

        cam_np = render.attachNewNode(cam_node)
        return cam_np

    def _make_buffer(
        self,
        host: GraphicsOutput,
        width: int,
        height: int,
    ) -> tuple[GraphicsOutput, Texture]:
        fb = FrameBufferProperties()
        fb.setRgbColor(True)
        fb.setColorBits(24)
        fb.setAlphaBits(8)
        fb.setDepthBits(24)
        fb.setMultisamples(0)
        fb.setSrgbColor(False)

        buf: GraphicsOutput = self._engine.makeOutput(
            self._pipe,
            "pick_buffer",
            -100,
            fb,
            WindowProperties.size(width, height),
            GraphicsPipe.BFRefuseWindow,
            host.getGsg(),
            host,
        )
        buf.setClearColor(LColor(0, 0, 0, 1))
        buf.setClearColorActive(True)
        buf.setClearDepthActive(True)
        buf.setActive(False)

        tex = Texture("pick_texture")
        tex.setFormat(Texture.FRgba8)
        buf.addRenderTexture(tex, GraphicsOutput.RTMCopyRam, GraphicsOutput.RTPColor)

        dr = buf.makeDisplayRegion()
        dr.setCamera(self._cam_np)

        return buf, tex

    # -- Public API --------------------------------------------------------

    def sync_camera_transform(self, pos_x: float, pos_y: float, pos_z: float,
                              target_x: float, target_y: float, target_z: float) -> None:
        """Copy the main camera's world transform to the pick camera.
        Uses lookAt(Point3) to avoid NodePath-relative operations that
        trigger 'Tried to invert singular LMatrix4'."""
        from panda3d.core import LPoint3f
        self._cam_np.setPos(pos_x, pos_y, pos_z)
        self._cam_np.lookAt(LPoint3f(target_x, target_y, target_z))

    def _render_once(self) -> bytes | None:
        """Render one pick frame and return the raw BGRA pixel data."""
        self._buffer.setActive(True)
        self._engine.renderFrame()
        self._buffer.setActive(False)

        ram = self._texture.getRamImage()
        if not ram:
            return None
        return bytes(ram)

    @staticmethod
    def _read_pixel(
        data: bytes, x: int, y: int, w: int, h: int,
    ) -> tuple[int, int, int]:
        flip_y = (h - 1) - y
        if not (0 <= x < w and 0 <= flip_y < h):
            return (0, 0, 0)
        offset = flip_y * w * 4 + x * 4
        return (data[offset + 2], data[offset + 1], data[offset])

    def render_and_read(self, x: int, y: int) -> tuple[int, int, int]:
        """Render one pick frame and return the (R, G, B) at pixel *(x, y)*.

        Coordinates are in buffer-space (origin top-left, pixel units).
        Returns ``(0, 0, 0)`` if the coordinates are out of bounds.
        """
        data = self._render_once()
        if data is None:
            return (0, 0, 0)
        w = self._texture.getXSize()
        h = self._texture.getYSize()
        return self._read_pixel(data, x, y, w, h)

    def _scan_window(
        self, data: bytes, x: int, y: int, w: int, h: int, radius: int,
    ) -> list[tuple[tuple[int, int, int], int]]:
        """Scan a circular window and return ``[(rgb, dist_sq), ...]`` for non-background hits."""
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        x0, x1 = max(0, x - radius), min(w, x + radius + 1)
        if y0 >= y1 or x0 >= x1:
            return []

        arr = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 4)
        buf_y0, buf_y1 = h - y1, h - y0
        window = np.ascontiguousarray(arr[buf_y0:buf_y1, x0:x1][::-1])

        wy = np.arange(y0 - y, y1 - y)
        wx = np.arange(x0 - x, x1 - x)
        dy_grid, dx_grid = np.meshgrid(wy, wx, indexing="ij")
        dist_sq = (dy_grid * dy_grid + dx_grid * dx_grid).ravel()

        flat = window.reshape(-1, 4)
        nonzero = (flat[:, 0] != 0) | (flat[:, 1] != 0) | (flat[:, 2] != 0)
        valid = nonzero & (dist_sq <= radius * radius)
        if not valid.any():
            return []

        vp, vd = flat[valid], dist_sq[valid]
        return [
            ((int(vp[i, 2]), int(vp[i, 1]), int(vp[i, 0])), int(vd[i]))
            for i in range(len(vp))
        ]

    def render_and_read_closest(
        self, x: int, y: int, radius: int,
    ) -> tuple[int, int, int]:
        """Search a circular window and return the hit closest to centre.

        Best for vertex picking where we want the nearest point.
        """
        data = self._render_once()
        if data is None:
            return (0, 0, 0)
        w, h = self._texture.getXSize(), self._texture.getYSize()

        hits = self._scan_window(data, x, y, w, h, radius)
        if not hits:
            return (0, 0, 0)

        hits.sort(key=lambda t: t[1])
        return hits[0][0]

    def render_and_scan_all(
        self, x: int, y: int, radius: int,
    ) -> list[tuple[int, int]]:
        """Scan a circular window and return [(pick_id, min_dist_sq), ...] for unique hits.

        Sorted by min_dist_sq ascending (closest first). Pick ID 0 (background) excluded.
        """
        data = self._render_once()
        if data is None:
            return []
        w, h = self._texture.getXSize(), self._texture.getYSize()
        hits = self._scan_window(data, x, y, w, h, radius)

        # Dedupe by pick_id, keep minimum dist_sq
        from robotics_olp.infrastructure.panda3d.pick_registry import PickRegistry

        by_id: dict[int, int] = {}
        for rgb, dist_sq in hits:
            pick_id = PickRegistry.color_to_id(rgb[0], rgb[1], rgb[2])
            if pick_id == 0:
                continue
            if pick_id not in by_id or dist_sq < by_id[pick_id]:
                by_id[pick_id] = dist_sq

        result = [(pid, d) for pid, d in by_id.items()]
        result.sort(key=lambda t: t[1])
        return result

    def render_and_read_most_frequent(
        self, x: int, y: int, radius: int,
    ) -> tuple[int, int, int]:
        """Search a circular window and return the most frequent non-background hit.

        Best for edge picking where we want the edge with most pixel coverage.
        Ties broken by proximity to centre.
        """
        data = self._render_once()
        if data is None:
            return (0, 0, 0)
        w, h = self._texture.getXSize(), self._texture.getYSize()

        hits = self._scan_window(data, x, y, w, h, radius)
        if not hits:
            return (0, 0, 0)

        counts: dict[tuple[int, int, int], int] = {}
        min_dist: dict[tuple[int, int, int], int] = {}
        for rgb, dist_sq in hits:
            counts[rgb] = counts.get(rgb, 0) + 1
            prev = min_dist.get(rgb)
            if prev is None or dist_sq < prev:
                min_dist[rgb] = dist_sq

        best = max(counts, key=lambda c: (counts[c], -min_dist[c]))
        return best

    def update_lens(self, lens: Lens) -> None:
        """Update the pick camera to use a new lens (after perspective/ortho switch)."""
        self._lens = lens
        cam_node: Camera = self._cam_np.node()  # type: ignore[assignment]
        cam_node.setLens(lens)

    def resize(self, host: GraphicsOutput, width: int, height: int) -> None:
        """Recreate the pick buffer at a new size."""
        if width == self._width and height == self._height:
            return
        self._width = width
        self._height = height

        self._engine.removeWindow(self._buffer)
        self._buffer, self._texture = self._make_buffer(host, width, height)

    def destroy(self) -> None:
        """Clean up GPU resources."""
        if self._buffer is not None:
            self._engine.removeWindow(self._buffer)
            self._buffer = None
        if self._cam_np is not None:
            self._cam_np.removeNode()
            self._cam_np = None
