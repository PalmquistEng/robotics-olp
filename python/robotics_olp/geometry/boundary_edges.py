"""Extract boundary polylines from mesh triangles and map them to B-Rep edges."""

from __future__ import annotations

from collections import defaultdict

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import BRepModel, SurfaceType
from robotics_olp.domain.model.mesh_model import MeshRepresentation

_PERIODIC_SEAM_SURFACES: set[SurfaceType] = {
    SurfaceType.CYLINDER,
    SurfaceType.CONE,
    SurfaceType.TORUS,
    SurfaceType.SPHERE,
}


def _round_pos(v: Point3, precision: int = 6) -> Point3:
    return (round(v[0], precision), round(v[1], precision), round(v[2], precision))


def boundary_polylines(
    mesh: MeshRepresentation,
    brep_vertex_positions: list[Point3],
) -> list[list[Point3]]:
    """Extract boundary edges from mesh triangles, chained into B-Rep-edge polylines.

    Vertices are merged by geometric position so that edges shared between
    faces are correctly identified.  Chains are split at B-Rep vertex
    positions so that each resulting polyline corresponds to one topological
    B-Rep edge.
    """
    # -- 1. Find per-face boundary edges (count == 1 within index space) ------
    edge_count: dict[tuple[int, int], int] = {}
    for a, b, c in mesh.triangles:
        for i, j in ((a, b), (b, c), (c, a)):
            key = (min(i, j), max(i, j))
            edge_count[key] = edge_count.get(key, 0) + 1

    boundary_idx = [(a, b) for (a, b), cnt in edge_count.items() if cnt == 1]
    if not boundary_idx:
        return []

    # -- 2. Merge vertices by rounded position --------------------------------
    pk_of: dict[int, Point3] = {}
    coord_of: dict[Point3, Point3] = {}
    for a, b in boundary_idx:
        for idx in (a, b):
            if idx not in pk_of:
                raw = mesh.vertices[idx]
                pk = _round_pos(raw)
                pk_of[idx] = pk
                coord_of.setdefault(pk, raw)

    # -- 3. Build adjacency on position keys, dedup geometric edges -----------
    adj: dict[tuple, set[tuple]] = defaultdict(set)
    seen_geo: set[tuple[tuple, tuple]] = set()
    for a, b in boundary_idx:
        pa, pb = pk_of[a], pk_of[b]
        geo = (min(pa, pb), max(pa, pb))
        if geo in seen_geo:
            continue
        seen_geo.add(geo)
        adj[pa].add(pb)
        adj[pb].add(pa)

    if not adj:
        return []

    # -- 4. Identify B-Rep vertex keys as mandatory split points --------------
    brep_keys: set[Point3] = {_round_pos(p) for p in brep_vertex_positions}

    def _is_split(pk: Point3) -> bool:
        return pk in brep_keys or len(adj.get(pk, ())) != 2

    # -- 5. Chain-walk, splitting at B-Rep vertices ---------------------------
    used: set[tuple[tuple, tuple]] = set()
    chains: list[list[Point3]] = []

    def _walk(start: tuple, second: tuple) -> list[tuple]:
        chain = [start]
        prev, cur = start, second
        while True:
            ek = (min(prev, cur), max(prev, cur))
            if ek in used:
                break
            used.add(ek)
            chain.append(cur)
            if _is_split(cur):
                break
            nbs = adj[cur] - {prev}
            if not nbs:
                break
            prev, cur = cur, next(iter(nbs))
        return chain

    for pk in list(adj):
        if not _is_split(pk):
            continue
        for nb in adj[pk]:
            ek = (min(pk, nb), max(pk, nb))
            if ek not in used:
                chains.append(_walk(pk, nb))

    for geo in seen_geo:
        if geo not in used:
            a, b = geo
            chains.append(_walk(a, b))

    return [
        [coord_of[pk] for pk in chain]
        for chain in chains
        if len(chain) >= 2
    ]


def face_boundary_polylines(mesh: MeshRepresentation, face_index: int) -> list[list[Point3]]:
    """Boundary edges of a single face as polylines (one or more closed loops).

    Uses face_triangle_ranges to restrict to the face's triangles, then
    chains boundary edges (count == 1 within the face) by shared vertices.
    """
    if face_index < 0 or face_index >= len(mesh.face_triangle_ranges):
        return []
    tri_start, tri_end = mesh.face_triangle_ranges[face_index]
    face_tris = mesh.triangles[tri_start:tri_end]
    if not face_tris:
        return []

    edge_count: dict[tuple[int, int], int] = {}
    for a, b, c in face_tris:
        for i, j in ((a, b), (b, c), (c, a)):
            key = (min(i, j), max(i, j))
            edge_count[key] = edge_count.get(key, 0) + 1
    boundary_idx = [(a, b) for (a, b), cnt in edge_count.items() if cnt == 1]
    if not boundary_idx:
        return []

    adj: dict[int, list[int]] = defaultdict(list)
    for a, b in boundary_idx:
        adj[a].append(b)
        adj[b].append(a)

    used_edges: set[tuple[int, int]] = set()
    chains: list[list[int]] = []

    def walk(start: int, second: int) -> list[int]:
        chain = [start]
        prev, cur = start, second
        while True:
            ek = (min(prev, cur), max(prev, cur))
            if ek in used_edges:
                break
            used_edges.add(ek)
            chain.append(cur)
            nbs = [n for n in adj[cur] if n != prev]
            if not nbs:
                break
            prev, cur = cur, nbs[0]
        return chain

    for a, b in boundary_idx:
        ek = (min(a, b), max(a, b))
        if ek not in used_edges:
            chains.append(walk(a, b))

    verts = mesh.vertices
    return [
        [verts[i] for i in chain]
        for chain in chains
        if len(chain) >= 2
    ]


def build_boundary_to_brep_map(
    polys: list[list[Point3]],
    brep: BRepModel,
) -> list[int | None]:
    """Map each boundary polyline index to a B-Rep edge index by endpoint matching.

    Both boundary polylines and B-Rep edge polylines share B-Rep vertex
    positions at their endpoints, so rounding to a common precision and
    comparing as a frozenset (order-independent) gives a reliable match.
    """
    precision = 4

    def _rnd(p: Point3) -> Point3:
        return (round(p[0], precision), round(p[1], precision), round(p[2], precision))

    # Build lookup: frozenset(start, end) → brep edge index
    ep_lookup: dict[frozenset[Point3], list[int]] = {}
    for i, edge in enumerate(brep.edges):
        if len(edge.polyline) < 2:
            continue
        key = frozenset((_rnd(edge.polyline[0]), _rnd(edge.polyline[-1])))
        ep_lookup.setdefault(key, []).append(i)

    mapping: list[int | None] = []
    for poly in polys:
        if len(poly) < 2:
            mapping.append(None)
            continue
        key = frozenset((_rnd(poly[0]), _rnd(poly[-1])))
        candidates = ep_lookup.get(key)
        if candidates and len(candidates) == 1:
            mapping.append(candidates[0])
        elif candidates:
            # Multiple B-Rep edges share the same endpoints (e.g. two arcs);
            # disambiguate by midpoint proximity.
            mid_poly = poly[len(poly) // 2]
            best_idx = None
            best_dist = float("inf")
            for ci in candidates:
                mid_brep = brep.edges[ci].polyline[len(brep.edges[ci].polyline) // 2]
                d = sum((a - b) ** 2 for a, b in zip(mid_poly, mid_brep))
                if d < best_dist:
                    best_dist = d
                    best_idx = ci
            mapping.append(best_idx)
        else:
            mapping.append(None)
    return mapping


def _is_parametric_seam_edge(brep: BRepModel, brep_edge_index: int) -> bool:
    """True when a B-Rep edge is a same-face seam on periodic analytic surfaces."""
    if brep_edge_index < 0 or brep_edge_index >= len(brep.edges):
        return False
    edge = brep.edges[brep_edge_index]
    if len(edge.adjacent_face_indices) < 2:
        return False

    face_hits: dict[int, int] = defaultdict(int)
    for face_idx in edge.adjacent_face_indices:
        if 0 <= face_idx < len(brep.faces):
            face_hits[face_idx] += 1

    for face_idx, count in face_hits.items():
        if count >= 2 and brep.faces[face_idx].surface_type in _PERIODIC_SEAM_SURFACES:
            return True
    return False


def filter_parametric_seam_polylines(
    polys: list[list[Point3]],
    brep_map: list[int | None],
    brep: BRepModel,
) -> tuple[list[list[Point3]], list[int | None]]:
    """Filter out seam polylines using B-Rep edge-face incidence + face surface type."""
    filtered_polys: list[list[Point3]] = []
    filtered_map: list[int | None] = []
    for poly, brep_edge_index in zip(polys, brep_map, strict=False):
        if brep_edge_index is not None and _is_parametric_seam_edge(brep, brep_edge_index):
            continue
        filtered_polys.append(poly)
        filtered_map.append(brep_edge_index)
    return filtered_polys, filtered_map
