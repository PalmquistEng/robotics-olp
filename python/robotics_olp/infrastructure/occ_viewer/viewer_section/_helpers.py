"""Module-level helpers shared across the section sub-package: vector math, env-var feature flags, and small utilities. Originally inlined at the top of viewer_section.py."""

from __future__ import annotations

import os
from typing import Any

from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB

from robotics_olp.core_types import Point3


# Env-var flags (originally module-level in viewer_section.py).
# Diagnostic: set ``ROBOTICS_OLP_NO_PREVIEW=1`` to skip creating the
# translucent plane gizmo. Useful when investigating cap rendering
# in isolation from the preview-pose / preview-material code paths.
_SKIP_PREVIEW = os.environ.get("ROBOTICS_OLP_NO_PREVIEW", "").lower() in {"1", "true", "yes"}


# Cap rendering: pure-geometry. We compute real cap faces via
# ``BRepAlgoAPI_Common(big_planar_face, world_shape)`` and
# display the result as ``AIS_Shape``. That gives correct
# geometry that works with picking and measurement, and is
# stable across OpenGL backends — OCCT's stencil-based cap
# (``Graphic3d_ClipPlane.SetCapping(True)``) is silently broken
# on macOS Core-profile GL and we don't use it. A wire-stitch
# pipeline (``BRepAlgoAPI_Section`` → connect-edges → classify)
# is kept as a fallback for the rare case where Common refuses
# the operation, e.g. degenerate solids or non-manifold shells.

# Diagnostic: visualise the raw section edges (the curves
# ``BRepAlgoAPI_Section`` produces) as a red ``AIS_Shape``.
# Helps diagnose cap-fill failures by showing whether the
# intersection step found anything — if red edges are present
# but the cap face isn't, the cap pipeline is at fault.
#
# Default off because computing edges runs a second boolean op
# (``BRepAlgoAPI_Section``) on top of the ``BRepAlgoAPI_Common``
# we already do for the cap, roughly doubling rebuild cost on
# large assemblies. Set ``ROBOTICS_OLP_SECTION_DEBUG=1`` to
# enable when investigating cap issues.
_DEBUG_SECTION_EDGES = os.environ.get(
    "ROBOTICS_OLP_SECTION_DEBUG", "0",
).lower() in {"1", "true", "yes"}

# Cross-hatching of cap faces in the engineering-drawing
# convention (45° / 135° per part instance). The hatch is
# rendered as real line geometry — parallel hatch lines
# intersected analytically with each cap edge's 2D pcurve in
# plane UV, then emitted as 3D edges (see
# :meth:`_build_hatch_compound`). The result is shown as a
# thin black wireframe ``AIS_Shape`` on a higher Z-layer than
# the cap fill so it always wins draw order without relying on
# depth-test fudging.
#
# We don't use OCCT's ``Aspect_IS_HATCH`` interior style
# because it leaves the inter-line gaps transparent (so you
# can see straight through the cap), and on macOS Core-profile
# GL the stipple rendering is unreliable anyway. Set
# ``ROBOTICS_OLP_CAP_HATCH=0`` to skip the overlay entirely at
# the process-env level — per-project default is ``ViewerSectionConfig.cap_hatch_on``.
_CAP_HATCH_ENABLED = os.environ.get(
    "ROBOTICS_OLP_CAP_HATCH", "1",
).lower() in {"1", "true", "yes"}


def _occ_algo_parallel_best_effort(algo: Any) -> None:
    """Turn on OCCT internal threading for a boolean/split algo when exposed.

    OCCT builders (e.g. ``BRepAlgoAPI_Common``, ``BRepAlgoAPI_Splitter``)
    may implement ``SetParallel`` / ``SetParallelMode`` / ``SetRunParallel``.
    Best-effort only — missing or failing calls are ignored.
    """
    if algo is None:
        return
    for name in ("SetParallel", "SetParallelMode", "SetRunParallel"):
        fn = getattr(algo, name, None)
        if callable(fn):
            try:
                fn(True)
                return
            except (RuntimeError, TypeError, AttributeError):
                continue


def cap_geom_max_workers_requested() -> int | None:
    """Optional cap from ``ROBOTICS_OLP_CAP_GEOM_MAX_WORKERS`` (integer ≥ 1).

    When unset, the pool uses ``os.cpu_count()`` (bounded by work size),
    not a hardcoded small limit.
    """
    raw = os.environ.get(
        "ROBOTICS_OLP_CAP_GEOM_MAX_WORKERS",
        "",
    ).strip()
    if not raw:
        return None
    try:
        return max(1, int(raw, 10))
    except ValueError:
        return None


def _rgba_to_quantity(rgba: tuple[float, float, float, float]) -> Quantity_Color:
    r, g, b, _a = rgba
    return Quantity_Color(float(r), float(g), float(b), Quantity_TOC_RGB)


def _normalize_vec3(v: Point3) -> tuple[float, float, float]:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    n = (x * x + y * y + z * z) ** 0.5
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    return (x / n, y / n, z / n)


def _v3_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v3_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v3_scale(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v3_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v3_cross(
    a: tuple[float, float, float], b: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v3_norm(a: tuple[float, float, float]) -> float:
    return (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) ** 0.5


def _v3_unit(a: tuple[float, float, float]) -> tuple[float, float, float]:
    n = _v3_norm(a)
    if n < 1e-12:
        return (1.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def _closest_param_on_axis_to_ray(
    axis_origin: tuple[float, float, float],
    axis_dir: tuple[float, float, float],
    ray_origin: tuple[float, float, float],
    ray_dir: tuple[float, float, float],
) -> float | None:
    """Closest-point parameter ``t`` along ``axis_origin + t * axis_dir``.

    Returns the ``t`` value of the point on the axis nearest to the
    parametric ray ``ray_origin + s * ray_dir`` (closest two-line
    skew-segments formula). Returns ``None`` when the axis and ray
    are nearly parallel — the cursor doesn't constrain ``t`` in
    that case and the caller should keep the previous value.
    """
    a = _v3_dot(axis_dir, axis_dir)
    b = _v3_dot(axis_dir, ray_dir)
    c = _v3_dot(ray_dir, ray_dir)
    w = _v3_sub(axis_origin, ray_origin)
    d = _v3_dot(axis_dir, w)
    e = _v3_dot(ray_dir, w)
    denom = a * c - b * b
    # Squared sine between axis and ray, normalised: 1 - cos²θ.
    # Below this threshold the two are within ~3° of parallel and
    # the closest-point becomes ill-conditioned.
    if a < 1e-18 or c < 1e-18 or denom < 1e-9 * a * c:
        return None
    return (b * e - c * d) / denom


def _segment_distance_px(
    px: float, py: float,
    sx: float, sy: float,
    ex: float, ey: float,
) -> float:
    """Distance in screen pixels from ``(px, py)`` to segment ``(sx,sy)-(ex,ey)``."""
    dx = ex - sx
    dy = ey - sy
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-12:
        return ((px - sx) ** 2 + (py - sy) ** 2) ** 0.5
    t = ((px - sx) * dx + (py - sy) * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    cx = sx + t * dx
    cy = sy + t * dy
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


# Gizmo cosmetics — wireframe arrow along the plane normal. Blue
# matches the OCCT trihedron / Blender convention for "Z" so users
# associate the colour with "axis of the plane".
_GIZMO_TRANSLATE_RGBA = (0.10, 0.40, 0.95, 1.0)
# Pixel tolerance for the screen-space hit-test against the handle
# segment. Generous enough to grab the thin wireframe at typical
# zoom levels without snagging unrelated geometry.
_GIZMO_HIT_TOLERANCE_PX = 8.0


def _count_explorer(explorer: Any) -> int:
    """Count visits of a ``TopExp_Explorer`` (no-op fallback returns -1)."""
    try:
        n = 0
        while explorer.More():
            n += 1
            explorer.Next()
        return n
    except (AttributeError, RuntimeError, TypeError):
        return -1

