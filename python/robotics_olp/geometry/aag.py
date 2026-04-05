"""
Adjacency Attribute Graph (AAG) for face-level topology analysis of B-Rep shapes.

Provides:
  - Per-face attributes (normals, areas, surface types, centroids) in dense arrays
  - Edge-based adjacency with dihedral angles and edge lengths
  - Connected component detection via BFS

Primary use: cluster IGES faces into independent bodies before per-cluster
sewing, preventing cross-part sewing of geometrically touching faces.

Future use: feature recognition (chamfer, fillet, hole detection),
planar surface clustering, small-feature suppression.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

from pydantic import ConfigDict

from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepTools import breptools
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopTools import (
    TopTools_IndexedDataMapOfShapeListOfShape,
    TopTools_IndexedMapOfShape,
    TopTools_ListIteratorOfListOfShape,  # type: ignore[attr-defined]
)
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.gp import gp_Pnt, gp_Vec

from robotics_olp.core_types import Point3, Vector3
from robotics_olp.domain.model.base import StrictBaseModel

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# AAG data structure
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class FaceIndex:
    """Maps 0-based face IDs to OCC ``TopoDS_Face`` shapes.

    Kept separate from :class:`AAG` so the graph is a pure data structure
    with no OCC coupling.
    """

    _map: TopTools_IndexedMapOfShape = field(repr=False)

    def __len__(self) -> int:
        return self._map.Size()

    def face_shape(self, f: int) -> TopoDS_Shape:
        """Retrieve the OCC face for a 0-based face ID."""
        return self._map(f + 1)


class AAG(StrictBaseModel):
    """Adjacency Attribute Graph — lightweight face-level topology + geometry.

    All arrays are indexed by 0-based face ID (0 .. face_count-1).
    Adjacency lists are parallel: ``adjacency[f][i]``, ``adj_angle[f][i]``,
    and ``adj_length[f][i]`` refer to the same edge between face *f* and
    its *i*-th neighbour.

    Pure data — no OCC handles.  Use :class:`FaceIndex` returned alongside
    the AAG to map face IDs back to OCC shapes.
    """

    model_config = ConfigDict(strict=True, arbitrary_types_allowed=True, frozen=True)

    normals: list[Vector3]
    areas: list[float]
    surface_types: list[int]
    centroids: list[Point3]

    adjacency: list[list[int]]
    adj_angle: list[list[float]]
    adj_length: list[list[float]]

    @property
    def face_count(self) -> int:
        return len(self.normals)

    def neighbors(self, f: int) -> list[int]:
        """Return 0-based face IDs adjacent to face *f*."""
        return self.adjacency[f]


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def build_aag(
    shape: TopoDS_Shape,
    *,
    proximity_tolerance: float = 0.0,
) -> tuple[AAG, FaceIndex]:
    """Build an AAG from all faces in *shape*.

    Returns ``(aag, face_index)`` where *face_index* maps 0-based IDs back
    to OCC ``TopoDS_Face`` shapes.

    Pass 1 — **Topological**: ``TopExp::MapShapesAndAncestors`` finds faces
    that share a common ``TopoDS_Edge`` (fast, works when topology is intact).

    Pass 2 — **Geometric proximity** (enabled when *proximity_tolerance* > 0):
    finds faces whose boundary vertices are within *proximity_tolerance*.
    Essential for IGES loose surfaces that have coincident boundary curves
    without shared topology.
    """
    face_map = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, face_map)
    n = face_map.Size()
    face_index = FaceIndex(_map=face_map)

    if n == 0:
        return AAG(
            normals=[], areas=[], surface_types=[], centroids=[],
            adjacency=[], adj_angle=[], adj_length=[],
        ), face_index

    # -- Per-face attributes --------------------------------------------------
    normals: list[Vector3] = []
    areas: list[float] = []
    surface_types: list[int] = []
    centroids: list[Point3] = []

    for i in range(1, n + 1):
        face = topods.Face(face_map(i))
        normals.append(_face_normal(face))
        areas.append(_face_area(face))
        surface_types.append(_surface_type_code(face))
        centroids.append(_face_centroid(face))

    # -- Pass 1: Topological adjacency (shared edges) -------------------------
    adjacency: list[list[int]] = [[] for _ in range(n)]
    adj_angle: list[list[float]] = [[] for _ in range(n)]
    adj_length: list[list[float]] = [[] for _ in range(n)]

    existing_pairs: set[tuple[int, int]] = set()

    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, edge_face_map)

    for eidx in range(1, edge_face_map.Size() + 1):
        edge = topods.Edge(edge_face_map.FindKey(eidx))
        faces_list = edge_face_map.FindFromIndex(eidx)

        fids: list[int] = []
        it = TopTools_ListIteratorOfListOfShape(faces_list)
        while it.More():
            fid = face_map.FindIndex(it.Value())
            if fid > 0:
                fids.append(fid - 1)
            it.Next()

        unique_fids = sorted(set(fids))
        if len(unique_fids) < 2:
            continue

        edge_len = _edge_length(edge)

        for a in range(len(unique_fids)):
            for b in range(a + 1, len(unique_fids)):
                fa, fb = unique_fids[a], unique_fids[b]
                pair = (fa, fb)
                if pair in existing_pairs:
                    continue
                existing_pairs.add(pair)

                angle = _signed_dihedral_angle(normals[fa], normals[fb], edge)
                adjacency[fa].append(fb)
                adjacency[fb].append(fa)
                adj_angle[fa].append(angle)
                adj_angle[fb].append(angle)
                adj_length[fa].append(edge_len)
                adj_length[fb].append(edge_len)

    topo_edges = len(existing_pairs)

    # -- Pass 2: Geometric proximity (coincident boundary vertices) -----------
    if proximity_tolerance > 0:
        _add_proximity_edges(
            face_map, n, adjacency, adj_angle, adj_length,
            normals, existing_pairs, proximity_tolerance,
        )

    prox_edges = len(existing_pairs) - topo_edges
    _log.debug(
        "AAG built: %d faces, %d topo edges, %d proximity edges",
        n, topo_edges, prox_edges,
    )

    return AAG(
        normals=normals,
        areas=areas,
        surface_types=surface_types,
        centroids=centroids,
        adjacency=adjacency,
        adj_angle=adj_angle,
        adj_length=adj_length,
    ), face_index


# ---------------------------------------------------------------------------
# Geometric proximity pass (for loose IGES surfaces)
# ---------------------------------------------------------------------------

_EDGE_SAMPLES = 5  # sample count along each boundary edge for proximity


def _sample_edge_points(edge: TopoDS_Shape, n_samples: int = _EDGE_SAMPLES) -> list[Point3]:
    """Sample *n_samples* evenly spaced 3-D points along a boundary edge.

    Includes both endpoints and interior points so that curves with matching
    geometry are detected even when their topological vertices differ.
    """
    pts: list[Point3] = []
    try:
        curve = BRepAdaptor_Curve(topods.Edge(edge))
        u0 = curve.FirstParameter()
        u1 = curve.LastParameter()
        if abs(u1 - u0) < 1e-12:
            pnt = curve.Value(u0)
            return [(pnt.X(), pnt.Y(), pnt.Z())]
        for i in range(n_samples):
            u = u0 + (u1 - u0) * i / max(n_samples - 1, 1)
            pnt = curve.Value(u)
            pts.append((pnt.X(), pnt.Y(), pnt.Z()))
    except RuntimeError:
        pass
    return pts


def _add_proximity_edges(
    face_map: TopTools_IndexedMapOfShape,
    n: int,
    adjacency: list[list[int]],
    adj_angle: list[list[float]],
    adj_length: list[list[float]],
    normals: list[Vector3],
    existing_pairs: set[tuple[int, int]],
    tolerance: float,
) -> None:
    """Augment adjacency with edges from coincident boundary curves.

    For each face, sample points along boundary EDGES (not just vertices).
    This catches IGES loose surfaces that have coincident boundary curves
    but no shared topology and whose vertex positions don't coincide.

    A spatial hash (grid cell size = tolerance) narrows down candidate pairs.
    Each candidate pair is verified with a true Euclidean distance check.
    """
    inv_tol = 1.0 / tolerance
    tol_sq = tolerance * tolerance

    face_pts: list[list[Point3]] = [[] for _ in range(n)]
    grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)

    for i in range(1, n + 1):
        fid = i - 1
        face = topods.Face(face_map(i))
        seen_cells: set[tuple[int, int, int]] = set()

        exp = TopExp_Explorer(face, TopAbs_EDGE)
        while exp.More():
            for x, y, z in _sample_edge_points(exp.Current()):
                face_pts[fid].append((x, y, z))
                cell = (int(math.floor(x * inv_tol)),
                        int(math.floor(y * inv_tol)),
                        int(math.floor(z * inv_tol)))
                if cell not in seen_cells:
                    seen_cells.add(cell)
                    grid[cell].append(fid)
            exp.Next()

        # Also include vertices as a fallback for degenerate edges
        exp = TopExp_Explorer(face, TopAbs_VERTEX)
        while exp.More():
            pnt = BRep_Tool.Pnt(topods.Vertex(exp.Current()))
            x, y, z = pnt.X(), pnt.Y(), pnt.Z()
            face_pts[fid].append((x, y, z))
            cell = (int(math.floor(x * inv_tol)),
                    int(math.floor(y * inv_tol)),
                    int(math.floor(z * inv_tol)))
            if cell not in seen_cells:
                seen_cells.add(cell)
                grid[cell].append(fid)
            exp.Next()

    # Build candidate pairs from 3x3x3 neighbourhoods, then verify distance.
    for (cx, cy, cz) in list(grid.keys()):
        neighbourhood_fids: list[int] = grid[(cx, cy, cz)][:]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nb = (cx + dx, cy + dy, cz + dz)
                    nb_list = grid.get(nb)
                    if nb_list:
                        neighbourhood_fids.extend(nb_list)

        if len(neighbourhood_fids) < 2:
            continue

        unique_fids = sorted(set(neighbourhood_fids))
        if len(unique_fids) < 2:
            continue

        for a in range(len(unique_fids)):
            for b in range(a + 1, len(unique_fids)):
                fa, fb = unique_fids[a], unique_fids[b]
                pair = (fa, fb)
                if pair in existing_pairs:
                    continue

                if not _points_within_tolerance(face_pts[fa], face_pts[fb], tol_sq):
                    continue

                existing_pairs.add(pair)
                angle = _unsigned_dihedral_angle(normals[fa], normals[fb])
                adjacency[fa].append(fb)
                adjacency[fb].append(fa)
                adj_angle[fa].append(angle)
                adj_angle[fb].append(angle)
                adj_length[fa].append(0.0)
                adj_length[fb].append(0.0)


def _points_within_tolerance(
    pts_a: list[Point3],
    pts_b: list[Point3],
    tol_sq: float,
) -> bool:
    """Return True if any point pair from the two faces is within tolerance."""
    for ax, ay, az in pts_a:
        for bx, by, bz in pts_b:
            dx, dy, dz = ax - bx, ay - by, az - bz
            if dx * dx + dy * dy + dz * dz <= tol_sq:
                return True
    return False


# ---------------------------------------------------------------------------
# Connected components (BFS)
# ---------------------------------------------------------------------------

def connected_components(aag: AAG) -> list[list[int]]:
    """Partition faces into connected clusters via BFS on the adjacency graph.

    Returns a list of clusters, each cluster being a list of 0-based face IDs.
    """
    n = aag.face_count
    visited = [False] * n
    components: list[list[int]] = []

    for start in range(n):
        if visited[start]:
            continue
        component: list[int] = []
        queue = deque([start])
        visited[start] = True
        while queue:
            node = queue.popleft()
            component.append(node)
            for neighbor in aag.adjacency[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    queue.append(neighbor)
        components.append(component)

    return components


# ---------------------------------------------------------------------------
# Face attribute helpers
# ---------------------------------------------------------------------------

def _face_normal(face: TopoDS_Shape) -> Vector3:
    """Compute outward normal at the UV centre of a face via surface derivatives.

    Uses ``BRepTools::UVBounds`` for the trimmed UV domain so the midpoint
    is guaranteed to lie inside the actual face boundary (as opposed to the
    full surface parameter range which can fall outside trimmed regions).
    """
    try:
        f = topods.Face(face)
        umin, umax, vmin, vmax = breptools.UVBounds(f)
        u = (umin + umax) / 2
        v = (vmin + vmax) / 2
        surf = BRepAdaptor_Surface(f)
        p = gp_Pnt()
        du = gp_Vec()
        dv = gp_Vec()
        surf.D1(u, v, p, du, dv)
        normal = du.Crossed(dv)
        if normal.Magnitude() > 1e-10:
            normal.Normalize()
            nx, ny, nz = normal.X(), normal.Y(), normal.Z()
            if face.Orientation() == TopAbs_REVERSED:
                return (-nx, -ny, -nz)
            return (nx, ny, nz)
    except RuntimeError:
        pass
    return (0.0, 0.0, 1.0)


def _face_area(face: TopoDS_Shape) -> float:
    """Compute surface area of a face."""
    try:
        props = GProp_GProps()
        brepgprop.SurfaceProperties(face, props)
        return props.Mass()
    except RuntimeError:
        return 0.0


def _face_centroid(face: TopoDS_Shape) -> Point3:
    """Compute the mass centroid of a face."""
    try:
        props = GProp_GProps()
        brepgprop.SurfaceProperties(face, props)
        c = props.CentreOfMass()
        return (c.X(), c.Y(), c.Z())
    except RuntimeError:
        return (0.0, 0.0, 0.0)


def _surface_type_code(face: TopoDS_Shape) -> int:
    """Return ``GeomAbs_SurfaceType`` enum value as int."""
    try:
        surf = BRepAdaptor_Surface(topods.Face(face))
        return int(surf.GetType())
    except RuntimeError:
        return -1


def _edge_length(edge: TopoDS_Shape) -> float:
    """Compute the arc length of an edge."""
    try:
        props = GProp_GProps()
        brepgprop.LinearProperties(edge, props)
        return props.Mass()
    except RuntimeError:
        return 0.0


def _signed_dihedral_angle(
    n1: Vector3,
    n2: Vector3,
    edge: TopoDS_Shape,
) -> float:
    """Signed dihedral angle between two faces at a shared edge.

    Uses ``atan2((n1 x n2) . e, n1 . n2)`` where *e* is the normalised edge
    tangent at its midpoint.  Positive = convex, negative = concave (relative
    to the edge orientation determined by OCC).

    Falls back to unsigned angle if the edge tangent cannot be evaluated.
    """
    try:
        curve = BRepAdaptor_Curve(topods.Edge(edge))
        u_mid = (curve.FirstParameter() + curve.LastParameter()) / 2
        pnt = gp_Pnt()
        tangent = gp_Vec()
        curve.D1(u_mid, pnt, tangent)
        if tangent.Magnitude() < 1e-10:
            return _unsigned_dihedral_angle(n1, n2)
        tangent.Normalize()

        n1v = gp_Vec(n1[0], n1[1], n1[2])
        n2v = gp_Vec(n2[0], n2[1], n2[2])
        cross = n1v.Crossed(n2v)

        sin_val = cross.Dot(tangent)
        cos_val = n1v.Dot(n2v)
        return math.atan2(sin_val, cos_val)
    except RuntimeError:
        return _unsigned_dihedral_angle(n1, n2)


def _unsigned_dihedral_angle(
    n1: Vector3,
    n2: Vector3,
) -> float:
    """Unsigned angle (radians) between two face normals."""
    dot = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
    return math.acos(max(-1.0, min(1.0, dot)))
