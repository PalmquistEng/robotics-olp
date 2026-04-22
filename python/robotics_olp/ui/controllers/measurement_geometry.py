"""Tiny pure-geometry helpers shared by the measurement mixin modules.

These are *module-level* (no ``self``) so any of the per-concern
mixins — hover / anchors / commit — can import them without pulling
the rest of the measurement stack.
"""

from __future__ import annotations

import numpy as np

from robotics_olp.core_types import Point3


def transform_point(pt: Point3, mat: np.ndarray) -> Point3:
    """Apply a 4×4 row-major homogeneous matrix to *pt*."""
    v = mat @ np.array([pt[0], pt[1], pt[2], 1.0])
    return (float(v[0]), float(v[1]), float(v[2]))


def transform_direction(vec: Point3, mat: np.ndarray) -> Point3:
    """Transform a direction by the 3×3 rotation/scale block of *mat* and renormalise.

    Uses ``w = 0`` so the translation component is dropped (directions
    are invariant under translation). The result is unit-length when
    the input direction was non-zero; a zero input is returned
    unchanged.
    """
    v = mat @ np.array([vec[0], vec[1], vec[2], 0.0])
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    n = (x * x + y * y + z * z) ** 0.5
    if n <= 0.0:
        return (x, y, z)
    return (x / n, y / n, z / n)


def screen_dist(ax: float, ay: float, bx: float, by: float) -> float:
    dx = ax - bx
    dy = ay - by
    return (dx * dx + dy * dy) ** 0.5


def polyline_midpoint_local(poly: list[Point3]) -> Point3 | None:
    """Arc-length midpoint of a polyline (world- or local-space tuples).

    For two-point polylines this is the geometric midpoint. For longer
    polylines we walk the cumulative segment lengths and linearly
    interpolate inside the segment that straddles the half-length
    mark. This is robust regardless of how the polyline was sampled —
    a plain ``poly[n // 2]`` fallback picks the middle *index*, which
    for a non-uniformly parameterised freeform curve can be far from
    the visual midpoint.
    """
    n = len(poly)
    if n < 2:
        return None
    if n == 2:
        a, b = poly[0], poly[1]
        return (
            0.5 * (float(a[0]) + float(b[0])),
            0.5 * (float(a[1]) + float(b[1])),
            0.5 * (float(a[2]) + float(b[2])),
        )
    lengths: list[float] = []
    total = 0.0
    for i in range(1, n):
        ax, ay, az = poly[i - 1]
        bx, by, bz = poly[i]
        seg = ((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2) ** 0.5
        lengths.append(seg)
        total += seg
    if total <= 0.0:
        return poly[n // 2]
    target = total / 2.0
    acc = 0.0
    for i, seg in enumerate(lengths, start=1):
        if acc + seg >= target and seg > 0.0:
            t = (target - acc) / seg
            ax, ay, az = poly[i - 1]
            bx, by, bz = poly[i]
            return (
                float(ax) + t * (float(bx) - float(ax)),
                float(ay) + t * (float(by) - float(ay)),
                float(az) + t * (float(bz) - float(az)),
            )
        acc += seg
    return poly[-1]
