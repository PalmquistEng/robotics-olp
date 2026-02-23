"""
Render Assembly with true instancing: one geometry cache per PartDefinition,
one NodePath per ComponentInstance with transform.

Edges are stored as GPU edge-quad geometry (position + other endpoint + side
flag).  The edge vertex shader expands each quad to constant-pixel-width in
screen space — no CPU rebuild on zoom or orbit.

Color pipeline (all via vertex data — setColor() does NOT affect p3d_Color
in custom GLSL shaders):
  1. Per-face vertex colors (from part.face_colors) baked into geometry
  2. Faces without explicit color fall back to part.visual.color
  3. Instance color_override (rare) → per-instance geometry with override baked in
  4. Alpha < 1 → enable TransparencyAttrib.MAlpha

GPU picking: each instance node is tagged ``"pick" = "on"`` and receives
shader inputs (``u_instance_color``, ``u_face_id_offset``) so the pick
camera's tag-state shader can output the correct flat color.  Edge/vertex
overlay nodes use ``"pick" = "overlay"`` with a simpler shader that does
not require the ``face_id`` vertex attribute.
"""

from __future__ import annotations

from uuid import UUID

import numpy as np
from panda3d.core import (
    ColorAttrib,
    Geom,
    GeomNode,
    GeomPoints,
    GeomTriangles,
    GeomVertexArrayFormat,
    GeomVertexData,
    GeomVertexFormat,
    InternalName,
    LMatrix3f,
    LVecBase2f,
    LineSegs,
    NodePath,
    Quat,
    Shader,
    TransparencyAttrib,
    Vec4,
)

from robotics_olp.app.config.models import ViewerConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.brep_model import BRepModel
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.core_types import ColorRGBA, Point2, Point3
from robotics_olp.geometry.transform import rigid_safe_4x4
from robotics_olp.infrastructure.panda3d.pick_buffer import (
    BOTH_CAMERA_MASK,
    MAIN_CAMERA_MASK,
    PICK_CAMERA_MASK,
)
from robotics_olp.infrastructure.panda3d.pick_registry import PickRegistry
from robotics_olp.infrastructure.panda3d.shaders import EDGE_FRAG, EDGE_VERT, MESH_FRAG, MESH_VERT


def _apply_instance_transform(instance_np: NodePath, tr: np.ndarray) -> None:
    """Set instance node transform from 4x4. Uses setPos+setQuat to avoid singular invert.
    OCC rotation layout differs from Panda3D setFromMatrix: pass R.T for correct orientation."""
    tr = rigid_safe_4x4(tr)
    tx, ty, tz = float(tr[0, 3]), float(tr[1, 3]), float(tr[2, 3])
    instance_np.setPos(tx, ty, tz)
    r = tr[0:3, 0:3].T
    if np.allclose(r, np.eye(3)):
        instance_np.setQuat(Quat.identQuat())
    else:
        rot = LMatrix3f()
        for i in range(3):
            for j in range(3):
                rot.setCell(i, j, float(r[i, j]))
        quat = Quat()
        quat.setFromMatrix(rot)
        instance_np.setQuat(quat)


def _build_vertex_color_array(
    mesh: MeshRepresentation,
    face_colors: list[ColorRGBA | None],
    fallback_color: ColorRGBA,
) -> np.ndarray:
    """Build (n_verts, 4) float32 RGBA array from per-face colors using numpy fancy indexing."""
    n_verts = len(mesh.vertices)
    colors = np.empty((n_verts, 4), dtype=np.float32)
    colors[:] = fallback_color

    tris = np.array(mesh.triangles, dtype=np.intp)

    for face_idx, (tri_start, tri_end) in enumerate(mesh.face_triangle_ranges):
        fc = face_colors[face_idx] if face_idx < len(face_colors) else None
        if fc is None:
            continue
        vert_indices = tris[tri_start:tri_end].ravel()
        colors[vert_indices] = np.array(fc, dtype=np.float32)

    return colors


def _has_transparency(face_colors: list[ColorRGBA | None] | None, default_color: ColorRGBA) -> bool:
    """Check if any color in the part has alpha < 1."""
    if default_color[3] < 1.0:
        return True
    if face_colors is not None:
        for fc in face_colors:
            if fc is not None and fc[3] < 1.0:
                return True
    return False


_GEOM_VERTEX_FORMAT: GeomVertexFormat | None = None


def _get_vertex_format() -> GeomVertexFormat:
    """Cached interleaved vertex format: position(3f) + normal(3f) + color(4f) + face_id(1f)."""
    global _GEOM_VERTEX_FORMAT  # noqa: PLW0603
    if _GEOM_VERTEX_FORMAT is None:
        arr_fmt = GeomVertexArrayFormat()
        arr_fmt.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
        arr_fmt.addColumn(InternalName.getNormal(), 3, Geom.NTFloat32, Geom.CVector)
        arr_fmt.addColumn(InternalName.getColor(), 4, Geom.NTFloat32, Geom.CColor)
        arr_fmt.addColumn(InternalName.make("face_id"), 1, Geom.NTFloat32, Geom.COther)
        fmt = GeomVertexFormat()
        fmt.addArray(arr_fmt)
        _GEOM_VERTEX_FORMAT = GeomVertexFormat.registerFormat(fmt)
    return _GEOM_VERTEX_FORMAT


def _build_face_id_array(mesh: MeshRepresentation) -> np.ndarray:
    """Build (n_verts,) float32 array mapping each vertex to its face index.

    Uses ``face_triangle_ranges`` + triangle indices to assign face IDs.
    """
    n_verts = len(mesh.vertices)
    face_ids = np.full(n_verts, -1.0, dtype=np.float32)

    tris = np.array(mesh.triangles, dtype=np.intp)
    for face_idx, (tri_start, tri_end) in enumerate(mesh.face_triangle_ranges):
        vert_indices = tris[tri_start:tri_end].ravel()
        face_ids[vert_indices] = float(face_idx)

    return face_ids


def build_geom_node_from_mesh(
    mesh: MeshRepresentation,
    name: str = "part_geom",
    face_colors: list[ColorRGBA | None] | None = None,
    default_color: ColorRGBA = (1.0, 1.0, 1.0, 1.0),
) -> GeomNode:
    """
    Build a Panda3D GeomNode from MeshRepresentation.

    Uses numpy bulk writes to GeomVertexData for speed:
    all vertex positions, normals, colors, and face_id are packed into a
    single interleaved float32 array and written via memoryview.
    """
    vertices = mesh.vertices
    normals = mesh.normals
    triangles = mesh.triangles
    if not vertices or not triangles:
        return GeomNode(name)

    n_verts = len(vertices)

    verts_np = np.array(vertices, dtype=np.float32)

    if len(normals) == n_verts:
        norms_np = np.array(normals, dtype=np.float32)
    else:
        norms_np = np.zeros((n_verts, 3), dtype=np.float32)
        norms_np[:, 2] = 1.0
    lengths = np.linalg.norm(norms_np, axis=1, keepdims=True)
    np.maximum(lengths, 1e-9, out=lengths)
    norms_np /= lengths

    if face_colors is not None:
        colors_np = _build_vertex_color_array(mesh, face_colors, default_color)
    else:
        colors_np = np.empty((n_verts, 4), dtype=np.float32)
        colors_np[:] = default_color

    face_ids = _build_face_id_array(mesh)

    # 11 floats per vertex: pos(3) + normal(3) + color(4) + face_id(1)
    packed = np.empty((n_verts, 11), dtype=np.float32)
    packed[:, 0:3] = verts_np
    packed[:, 3:6] = norms_np
    packed[:, 6:10] = colors_np
    packed[:, 10] = face_ids

    fmt = _get_vertex_format()
    vdata = GeomVertexData("mesh", fmt, Geom.UHStatic)
    vdata.uncleanSetNumRows(n_verts)
    memoryview(vdata.modifyArray(0)).cast("B")[:] = packed.tobytes()

    prim = GeomTriangles(Geom.UHStatic)
    for a, b, c in triangles:
        prim.addVertices(a, b, c)

    geom = Geom(vdata)
    geom.addPrimitive(prim)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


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
    from collections import defaultdict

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
    from collections import defaultdict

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
    chains: list[list[Point3]] = []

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

    # 10 floats per vertex: position(3) + prev(3) + next(3) + side(1)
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
            packed[vi]     = (*cur, *prev, *nxt, -1.0)
            packed[vi + 1] = (*cur, *prev, *nxt,  1.0)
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


def _build_vertex_point_geom(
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


class PandaAssemblyRenderer:
    """
    Renders an Assembly: one geometry cache per PartDefinition, one NodePath per
    ComponentInstance with transform. Geometry is built once per part and reused.

    Color strategy (all colors baked into vertex data — setColor() is NOT used
    because it does not affect p3d_Color in custom GLSL shaders):
      - Part geometry: per-face vertex colors from part.face_colors,
        falling back to part.visual.color for faces without explicit color.
        When no face_colors exist, all vertices get part.visual.color.
      - Instance color_override (rare): per-instance geometry with override
        color baked into all vertices.
      - Transparency: enabled per-node when alpha < 1.
    """

    def __init__(self, config: ViewerConfig | None = None) -> None:
        self.config = config or ViewerConfig()
        self._part_geom_cache: dict[
            UUID,
            tuple[GeomNode, GeomNode | None, list[list[Point3]], list[int | None]],
        ] = {}
        self._instance_nodes: dict[UUID, NodePath] = {}
        self._instance_mesh_needs_transparency: dict[UUID, bool] = {}
        self._pick_registry: PickRegistry | None = None
        self._viewport_size: Point2 = (800.0, 600.0)

    def _get_or_build_part_geometry(
        self, part: PartDefinition,
    ) -> tuple[GeomNode, GeomNode | None]:
        """
        Return (color_geom, edge_geom) for this part.

        color_geom has all colors baked into vertex data.
        edge_geom is the GPU edge-quad geometry (expanded to screen-space
        width by the edge vertex shader).  Cached per part — no camera
        dependency.
        """
        part_id = part.id
        if part_id in self._part_geom_cache:
            color_node, edges_node, _, _ = self._part_geom_cache[part_id]
            return (
                color_node.makeCopy(),
                edges_node.makeCopy() if edges_node else None,
            )

        geom_name = f"part_{part_id.hex[:8]}"

        color_node = build_geom_node_from_mesh(
            part.mesh,
            name=geom_name,
            face_colors=part.face_colors,
            default_color=part.visual.color,
        )

        brep_verts = [v.position for v in part.brep.vertices]
        polys = boundary_polylines(part.mesh, brep_verts)
        edges_node = build_edge_geom(polys)
        brep_map = build_boundary_to_brep_map(polys, part.brep)

        self._part_geom_cache[part_id] = (color_node, edges_node, polys, brep_map)
        return (
            color_node.makeCopy(),
            edges_node.makeCopy() if edges_node else None,
        )

    def _render_instance(self, instance: ComponentInstance, parent_np: NodePath, index: int) -> None:
        """
        One NodePath per instance: transform + geometry from cache.

        All colors are baked into vertex data (p3d_Color in custom shaders reads
        vertex data only, not ColorAttrib from setColor).

        Color logic:
          - If instance.color_override: build per-instance geometry with override
            color baked into all vertices (rare path, not cached).
          - Else: use cached part geometry (face colors or uniform default).
        """
        instance_np = parent_np.attachNewNode(f"instance_{index}")
        inst_tr = np.asarray(instance.transform, dtype=np.float64)
        _apply_instance_transform(instance_np, inst_tr)
        self._instance_nodes[instance.id] = instance_np

        has_override = instance.color_override is not None

        if has_override:
            override_geom = build_geom_node_from_mesh(
                instance.part.mesh,
                name=f"override_{index}",
                face_colors=None,
                default_color=instance.color_override,
            )
            color_geom = override_geom
            _, edges_geom = self._get_or_build_part_geometry(instance.part)
            r, g, b, a = instance.color_override
            needs_transparency = a < 1.0
        else:
            color_geom, edges_geom = self._get_or_build_part_geometry(instance.part)
            needs_transparency = _has_transparency(
                instance.part.face_colors, instance.part.visual.color,
            )

        mesh_np = instance_np.attachNewNode(color_geom)
        mesh_np.setAttrib(ColorAttrib.makeVertex())  # Use vertex colors from geometry

        self._instance_mesh_needs_transparency[instance.id] = needs_transparency
        if needs_transparency:
            mesh_np.setTransparency(TransparencyAttrib.MAlpha)
        else:
            mesh_np.setTransparency(TransparencyAttrib.MNone)

        mesh_np.setTwoSided(True)
        mesh_np.setShader(Shader.make(Shader.SL_GLSL, MESH_VERT, MESH_FRAG))
        mesh_np.setShaderInput("u_ghost_alpha", 1.0)
        mesh_np.setShaderInput("u_ghost_color", Vec4(0.48, 0.48, 0.5, 1.0))

        # -- GPU picking tags & shader inputs ------------------------------
        instance_np.show(BOTH_CAMERA_MASK)
        instance_np.setTag("pick", "on")

        reg = self._pick_registry
        if reg is not None:
            inst_pick_id = reg.assign_instance(instance.id)
            inst_color = Vec4(*PickRegistry.id_to_color(inst_pick_id))
            instance_np.setShaderInput("u_instance_color", inst_color)

            n_faces = len(instance.part.mesh.face_triangle_ranges)
            if n_faces > 0:
                face_ids = reg.assign_faces(instance.id, n_faces)
                instance_np.setShaderInput("u_face_id_offset", face_ids[0])
            else:
                instance_np.setShaderInput("u_face_id_offset", 0)

        if not instance.visible:
            mesh_np.hide()

        # -- Edge quads (GPU-expanded, cached per part) --------------------
        if edges_geom is not None:
            E = self.config.edges
            edge_np = instance_np.attachNewNode(edges_geom)
            edge_np.setShader(Shader.make(Shader.SL_GLSL, EDGE_VERT, EDGE_FRAG), 2)
            edge_np.setShaderInput("u_thickness_px", E.thickness)
            edge_np.setShaderInput("u_color", Vec4(*E.color))
            edge_np.setShaderInput("u_viewport_size", LVecBase2f(*self._viewport_size))
            edge_np.setLightOff(2)
            edge_np.setTwoSided(True)
            edge_np.setTransparency(TransparencyAttrib.MAlpha)
            edge_np.setDepthWrite(False)
            edge_np.setDepthOffset(E.depth_offset)
            edge_np.setBin(E.bin_name, E.bin_sort)
            edge_np.show(MAIN_CAMERA_MASK)
            edge_np.hide(PICK_CAMERA_MASK)
            if not instance.visible:
                edge_np.hide()

        if reg is not None:
            self._build_edge_pick_geom(
                instance, instance_np,
                self.get_boundary_polylines(instance.part),
            )
            self._build_vertex_pick_geom(instance, instance_np)

    def _build_edge_pick_geom(
        self,
        instance: ComponentInstance,
        instance_np: NodePath,
        polylines: list[list[Point3]],
    ) -> None:
        """Create pick-only edge geometry with one unique color per edge."""
        reg = self._pick_registry
        if reg is None:
            return
        if not polylines:
            return

        n_edges = len(polylines)
        edge_ids = reg.assign_edges(instance.id, n_edges)
        edge_colors = [PickRegistry.id_to_color(eid) for eid in edge_ids]

        pick_geom = build_edge_pick_geom(polylines, edge_colors, thickness=3.0)
        pick_np = instance_np.attachNewNode(pick_geom)
        pick_np.setLightOff()
        pick_np.setDepthOffset(1)
        pick_np.setTag("pick", "overlay")
        pick_np.setShaderInput("u_is_pick_overlay", 2)
        pick_np.show(PICK_CAMERA_MASK)
        pick_np.hide(BOTH_CAMERA_MASK & ~PICK_CAMERA_MASK)

    def _build_vertex_pick_geom(
        self, instance: ComponentInstance, instance_np: NodePath,
    ) -> None:
        """Create pick-only point-sprite geometry at BRep vertex positions."""
        reg = self._pick_registry
        if reg is None:
            return

        if not instance.part.brep.vertices:
            return

        brep_vert_positions = [bv.position for bv in instance.part.brep.vertices]
        n_verts = len(brep_vert_positions)
        vert_ids = reg.assign_vertices(instance.id, n_verts)
        vert_colors = [PickRegistry.id_to_color(vid) for vid in vert_ids]

        pick_geom = _build_vertex_point_geom(brep_vert_positions, vert_colors)
        pick_np = instance_np.attachNewNode(pick_geom)
        pick_np.setLightOff()
        pick_np.setRenderModeThickness(16.0)
        pick_np.setDepthOffset(2)
        pick_np.setTag("pick", "overlay")
        pick_np.setShaderInput("u_is_pick_overlay", 3)
        pick_np.setShaderInput("u_point_size", 16.0)
        pick_np.show(PICK_CAMERA_MASK)
        pick_np.hide(BOTH_CAMERA_MASK & ~PICK_CAMERA_MASK)

    def get_instance_np(self, instance_id: UUID) -> NodePath | None:
        """Look up the rendered NodePath for a component instance."""
        return self._instance_nodes.get(instance_id)

    def update_visibility(self, instance_id: UUID, visible: bool) -> None:
        """Show or hide a single instance by id — no scene rebuild."""
        node = self._instance_nodes.get(instance_id)
        if node is None:
            return
        if visible:
            node.show()
        else:
            node.hide()

    def set_ghosted_instances(self, ghosted_ids: set[UUID]) -> None:
        """Ghost: uniform grey, alpha ~0.12, depth test on, depth write off; edges slightly dimmed."""
        H = self.config.highlight
        ghost_alpha = float(H.ghost_alpha)
        ghost_color = Vec4(*H.ghost_color)
        ghost_edge_color = Vec4(*H.ghost_edge_color)
        ghost_edge_thickness = float(H.ghost_edge_thickness)
        default_edge_color = Vec4(*self.config.edges.color)
        default_edge_thickness = float(self.config.edges.thickness)
        for instance_id, np in self._instance_nodes.items():
            if np.getNumChildren() == 0:
                continue
            mesh_np = np.getChild(0)
            if instance_id in ghosted_ids:
                mesh_np.setTransparency(TransparencyAttrib.MAlpha)
                mesh_np.setDepthTest(True)
                mesh_np.setDepthWrite(False)
                mesh_np.setShaderInput("u_ghost_alpha", ghost_alpha)
                mesh_np.setShaderInput("u_ghost_color", ghost_color.getXyz())
            else:
                needs_transparency = self._instance_mesh_needs_transparency.get(instance_id, False)
                mesh_np.setTransparency(TransparencyAttrib.MAlpha if needs_transparency else TransparencyAttrib.MNone)
                mesh_np.setDepthTest(True)
                mesh_np.setDepthWrite(True)
                mesh_np.setShaderInput("u_ghost_alpha", 1.0)
                mesh_np.setShaderInput("u_ghost_color", ghost_color.getXyz())
            if np.getNumChildren() > 1:
                edge_np = np.getChild(1)
                if instance_id in ghosted_ids:
                    if H.ghost_edges:
                        edge_np.setShaderInput("u_color", ghost_edge_color)
                        edge_np.setShaderInput("u_thickness_px", ghost_edge_thickness)
                        edge_np.show(MAIN_CAMERA_MASK)
                    else:
                        edge_np.hide(MAIN_CAMERA_MASK)
                else:
                    edge_np.setShaderInput("u_color", default_edge_color)
                    edge_np.setShaderInput("u_thickness_px", default_edge_thickness)
                    edge_np.show(MAIN_CAMERA_MASK)

    def set_pick_registry(self, registry: PickRegistry | None) -> None:
        """Attach a pick registry for GPU ID-buffer picking."""
        self._pick_registry = registry

    def get_boundary_polylines(
        self, part: PartDefinition,
    ) -> list[list[Point3]]:
        """Return cached boundary polylines for a part, computing if needed."""
        part_id = part.id
        if part_id not in self._part_geom_cache:
            self._get_or_build_part_geometry(part)
        return self._part_geom_cache[part_id][2]

    def get_boundary_to_brep_map(
        self, part: PartDefinition,
    ) -> list[int | None]:
        """Return cached boundary-polyline-index → B-Rep-edge-index mapping."""
        part_id = part.id
        if part_id not in self._part_geom_cache:
            self._get_or_build_part_geometry(part)
        return self._part_geom_cache[part_id][3]

    def set_viewport_size(self, width: float, height: float) -> None:
        """Store viewport dimensions for the edge shader ``u_viewport_size`` uniform."""
        self._viewport_size = (width, height)

    def render_assembly(self, assembly: Assembly, parent_np: NodePath, depth: int = 0) -> None:
        """Recursively render assembly tree: instances get transform + shared geom; sub-assemblies get a container node."""
        for i, node in enumerate(assembly.nodes):
            if isinstance(node, ComponentInstance):
                self._render_instance(node, parent_np, depth * 1000 + i)
            else:
                sub_np = parent_np.attachNewNode(f"subassembly_{depth}_{i}")
                self.render_assembly(node, sub_np, depth + 1)
