"""Procedural studio-style environment cubemap for PBR reflections.

Generates a 256x256-per-face cubemap that approximates an industrial
photography studio: bright top (area light / ceiling), dark warm floor,
gradient sides, and a bright softbox highlight on one side.

GPU-generated mipmaps give roughness-based LOD sampling via ``textureLod``.
"""

from __future__ import annotations

import numpy as np
from panda3d.core import PNMImage, Texture


_FACE_SIZE = 256


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    return np.clip(c, 0.0, 1.0) ** (1.0 / 2.2)


def _face_uv_grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (u, v) arrays in [-1, 1] for a cubemap face of *size*."""
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)
    return u, v


def _top_face(size: int) -> np.ndarray:
    """Bright ceiling with a soft area-light hotspot."""
    u, v = _face_uv_grid(size)
    base = np.stack([
        np.full((size, size), 0.85, dtype=np.float32),
        np.full((size, size), 0.88, dtype=np.float32),
        np.full((size, size), 0.95, dtype=np.float32),
    ], axis=-1)
    dist = np.sqrt(u ** 2 + v ** 2)
    hotspot = np.exp(-dist ** 2 * 1.8)[..., np.newaxis]
    base += hotspot * 0.5
    return np.clip(base, 0.0, 2.0)


def _bottom_face(size: int) -> np.ndarray:
    """Dark warm-grey floor."""
    return np.full((size, size, 3), [0.18, 0.16, 0.14], dtype=np.float32)


def _side_face(size: int, warm_bias: float = 0.0) -> np.ndarray:
    """Vertical gradient (floor colour at bottom, ceiling colour at top)."""
    _, v = _face_uv_grid(size)
    t = (v * 0.5 + 0.5)  # 0 = bottom, 1 = top
    floor = np.array([0.22, 0.20, 0.18], dtype=np.float32) + warm_bias
    ceiling = np.array([0.55, 0.58, 0.65], dtype=np.float32)
    return floor[np.newaxis, np.newaxis, :] * (1 - t)[..., np.newaxis] + \
           ceiling[np.newaxis, np.newaxis, :] * t[..., np.newaxis]


def _softbox_face(size: int) -> np.ndarray:
    """Side face with a rectangular softbox highlight for specular kicks."""
    base = _side_face(size, warm_bias=0.01)
    u, v = _face_uv_grid(size)
    rect = (np.abs(u) < 0.4) & (v > 0.0) & (v < 0.7)
    falloff = np.exp(-((np.abs(u) / 0.4) ** 4 + ((v - 0.35) / 0.35) ** 4))
    highlight = np.where(rect, 1.0, falloff * 0.3)[..., np.newaxis]
    base += highlight * np.array([0.9, 0.9, 0.95], dtype=np.float32) * 0.6
    return np.clip(base, 0.0, 2.0)


def _numpy_to_pnm(data: np.ndarray) -> PNMImage:
    """Convert float32 HxWx3 array to a PNMImage (8-bit sRGB-encoded)."""
    h, w = data.shape[:2]
    srgb = _linear_to_srgb(data)
    img = PNMImage(w, h, 3)
    for y in range(h):
        for x in range(w):
            r, g, b = srgb[y, x]
            img.setXel(x, y, float(r), float(g), float(b))
    return img


# Panda3D cubemap face order: +X, -X, +Y, -Y, +Z, -Z
_FACE_BUILDERS = [
    lambda s: _softbox_face(s),          # +X  (right — softbox)
    lambda s: _side_face(s, 0.02),       # -X  (left)
    lambda s: _top_face(s),              # +Y  (top)
    lambda s: _bottom_face(s),           # -Y  (bottom)
    lambda s: _side_face(s, -0.01),      # +Z  (front)
    lambda s: _side_face(s, 0.0),        # -Z  (back)
]


def generate_environment_cubemap() -> Texture:
    """Build a Panda3D cubemap ``Texture`` for use as ``u_env_map``.

    Uses no-args ``setupCubeMap()`` followed by ``load()`` per face, which
    is the API path documented for PNMImage-based cubemap construction.
    GPU-generated mipmaps provide blurry lookups for rougher materials.
    """
    tex = Texture("env_cubemap")
    tex.setupCubeMap()

    for fi, builder in enumerate(_FACE_BUILDERS):
        face_data = builder(_FACE_SIZE)
        pnm = _numpy_to_pnm(face_data)
        tex.load(pnm, fi, 0)

    tex.setMinfilter(Texture.FT_linear_mipmap_linear)
    tex.setMagfilter(Texture.FT_linear)
    tex.setWrapU(Texture.WM_clamp)
    tex.setWrapV(Texture.WM_clamp)

    return tex
