"""Edge and vertex GPU geometry: screen-space edge quads, vertex markers, pick overlays."""

from __future__ import annotations

import numpy as np
from panda3d.core import (
    Geom,
    GeomNode,
    GeomPoints,
    GeomTriangles,
    GeomVertexArrayFormat,
    GeomVertexData,
    GeomVertexFormat,
    InternalName,
    LineSegs,
    Vec4,
)

from robotics_olp.core_types import ColorRGBA, Point3


_EDGE_FORMAT: GeomVertexFormat | None = None


def _get_edge_format() -> GeomVertexFormat:
    """Cached vertex format for GPU edge quads: position(3f) + prev(3f) + next(3f) + side(1f)."""
    global _EDGE_FORMAT  # noqa: PLW0603
    if _EDGE_FORMAT is None:
        arr = GeomVertexArrayFormat()
        arr.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
        arr.addColumn(InternalName.make("prev_pos"), 3, Geom.NTFloat32, Geom.COther)
        arr.addColumn(InternalName.make("next_pos"), 3, Geom.NTFloat32, Geom.COther)
        arr.addColumn(InternalName.make("side"), 1, Geom.NTFloat32, Geom.COther)
        fmt = GeomVertexFormat()
        fmt.addArray(arr)
        _EDGE_FORMAT = GeomVertexFormat.registerFormat(fmt)
    return _EDGE_FORMAT


_VERTEX_MARKER_FORMAT: GeomVertexFormat | None = None


def _get_vertex_marker_format() -> GeomVertexFormat:
    """Cached vertex format for screen-space vertex marker: position(3f) + corner(2f)."""
    global _VERTEX_MARKER_FORMAT  # noqa: PLW0603
    if _VERTEX_MARKER_FORMAT is None:
        arr = GeomVertexArrayFormat()
        arr.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
        arr.addColumn(InternalName.make("corner"), 2, Geom.NTFloat32, Geom.COther)
        fmt = GeomVertexFormat()
        fmt.addArray(arr)
        _VERTEX_MARKER_FORMAT = GeomVertexFormat.registerFormat(fmt)
    return _VERTEX_MARKER_FORMAT


def build_vertex_marker_geom(position: Point3) -> GeomNode:
    """Build a quad at *position* for GPU screen-space vertex marker.

    Emits 4 vertices (same world position, corner offsets -1/-1, 1/-1, 1/1, -1/1).
    The vertex shader expands the quad to constant pixel radius (u_marker_radius_px).
    """
    corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    packed = np.array(
        [[position[0], position[1], position[2], c[0], c[1]] for c in corners],
        dtype=np.float32,
    )
    tri_indices = [(0, 1, 2), (0, 2, 3)]

    fmt = _get_vertex_marker_format()
    vdata = GeomVertexData("vertex_marker", fmt, Geom.UHStatic)
    vdata.uncleanSetNumRows(4)
    memoryview(vdata.modifyArray(0)).cast("B")[:] = packed.tobytes()

    prim = GeomTriangles(Geom.UHStatic)
    for a, b, c in tri_indices:
        prim.addVertices(a, b, c)

    geom = Geom(vdata)
    geom.addPrimitive(prim)
    node = GeomNode("vertex_marker")
    node.addGeom(geom)
    return node


def build_edge_geom(
    polylines: list[list[Point3]],
) -> GeomNode | None:
    """Build edge quad geometry for GPU screen-space expansion with miter joins.

    Each polyline point produces 2 vertices (side = -1 / +1) carrying the
    point's position, its previous neighbour, and its next neighbour.  The
    vertex shader computes a smooth miter direction from the two adjacent
    segments in screen space, giving consistent thickness without CPU
    rebuilds and without zigzag artefacts at segment junctions.

    Returns ``None`` when *polylines* contains no renderable points.
    """
    n_pts = sum(len(p) for p in polylines if len(p) >= 2)
    if n_pts == 0:
        return None

    packed = np.empty((n_pts * 2, 10), dtype=np.float32)
    tri_indices: list[tuple[int, int, int]] = []
    vi = 0

    for poly in polylines:
        n = len(poly)
        if n < 2:
            continue
        base = vi
        for i in range(n):
            cur = poly[i]
            prev = poly[i - 1] if i > 0 else cur
            nxt = poly[i + 1] if i < n - 1 else cur
            packed[vi] = (*cur, *prev, *nxt, -1.0)
            packed[vi + 1] = (*cur, *prev, *nxt, 1.0)
            vi += 2
        for i in range(n - 1):
            v = base + i * 2
            tri_indices.append((v, v + 1, v + 2))
            tri_indices.append((v + 1, v + 3, v + 2))

    if vi == 0:
        return None

    packed = packed[:vi]
    fmt = _get_edge_format()
    vdata = GeomVertexData("edge_quads", fmt, Geom.UHStatic)
    vdata.uncleanSetNumRows(vi)
    memoryview(vdata.modifyArray(0)).cast("B")[:] = packed.tobytes()

    prim = GeomTriangles(Geom.UHStatic)
    for a, b, c in tri_indices:
        prim.addVertices(a, b, c)

    geom = Geom(vdata)
    geom.addPrimitive(prim)
    node = GeomNode("edge_quads")
    node.addGeom(geom)
    return node


def build_edge_pick_geom(
    polylines: list[list[Point3]],
    edge_colors: list[ColorRGBA],
    thickness: float = 3.0,
) -> GeomNode:
    """Build edge geometry for the pick buffer with one unique color per edge."""
    lines = LineSegs()
    lines.setThickness(thickness)
    for poly, color in zip(polylines, edge_colors, strict=False):
        if len(poly) < 2:
            continue
        lines.setColor(Vec4(*color))
        lines.moveTo(poly[0][0], poly[0][1], poly[0][2])
        for p in poly[1:]:
            lines.drawTo(p[0], p[1], p[2])
    np_result = lines.create()
    return np_result.node() if hasattr(np_result, "node") else np_result


_VERTEX_PICK_FORMAT: GeomVertexFormat | None = None


def _get_vertex_pick_format() -> GeomVertexFormat:
    """Simple position(3f) + color(4f) format for point-sprite pick geometry."""
    global _VERTEX_PICK_FORMAT  # noqa: PLW0603
    if _VERTEX_PICK_FORMAT is None:
        arr = GeomVertexArrayFormat()
        arr.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
        arr.addColumn(InternalName.getColor(), 4, Geom.NTFloat32, Geom.CColor)
        fmt = GeomVertexFormat()
        fmt.addArray(arr)
        _VERTEX_PICK_FORMAT = GeomVertexFormat.registerFormat(fmt)
    return _VERTEX_PICK_FORMAT


def build_vertex_point_geom(
    positions: list[Point3],
    colors: list[ColorRGBA],
) -> GeomNode:
    """Build a GeomNode with one point per BRep vertex, each with a unique pick color."""
    n = len(positions)
    fmt = _get_vertex_pick_format()
    vdata = GeomVertexData("vert_pick", fmt, Geom.UHStatic)
    vdata.uncleanSetNumRows(n)

    packed = np.empty((n, 7), dtype=np.float32)
    for i, (pos, col) in enumerate(zip(positions, colors, strict=False)):
        packed[i, 0:3] = pos
        packed[i, 3:7] = col

    memoryview(vdata.modifyArray(0)).cast("B")[:] = packed.tobytes()

    prim = GeomPoints(Geom.UHStatic)
    for i in range(n):
        prim.addVertex(i)

    geom = Geom(vdata)
    geom.addPrimitive(prim)
    node = GeomNode("vertex_pick")
    node.addGeom(geom)
    return node
