"""Shared type aliases used across the codebase.

Centralises commonly repeated tuple types so every module speaks the
same vocabulary and changes propagate from one place.
"""

from __future__ import annotations

# -- 2-D geometry ----------------------------------------------------------

Point2 = tuple[float, float]
"""2-D point (x, y)."""

Vector2 = tuple[float, float]
"""2-D direction or displacement (dx, dy)."""

Size2 = tuple[int, int]
"""Integer width/height pair (pixels, grid cells, etc.)."""

# -- 3-D geometry ----------------------------------------------------------

Point3 = tuple[float, float, float]
"""3-D point in world space (x, y, z), typically millimetres."""

Vector3 = tuple[float, float, float]
"""3-D direction or displacement (dx, dy, dz)."""

EulerAngles = tuple[float, float, float]
"""Heading, pitch, roll orientation in degrees."""

Dimensions3 = tuple[float, float, float]
"""Width, depth, height extents of a bounding box or primitive."""

# -- Rendering / colour ----------------------------------------------------

ColorRGBA = tuple[float, float, float, float]
"""Colour with alpha, each channel in [0, 1]."""

# -- Scalar pairs ----------------------------------------------------------

NearFar = tuple[float, float]
"""Near/far clipping plane distances."""

MinMax = tuple[float, float]
"""Generic minimum/maximum bound."""
