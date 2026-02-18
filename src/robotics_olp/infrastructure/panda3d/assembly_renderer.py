"""
Render Assembly with true instancing: one geometry cache per PartDefinition,
one NodePath per ComponentInstance with transform. Never build geometry per instance.

Color pipeline (all via vertex data — setColor() does NOT affect p3d_Color
in custom GLSL shaders):
  1. Per-face vertex colors (from part.face_colors) baked into geometry
  2. Faces without explicit color fall back to part.visual.color
  3. Instance color_override (rare) → per-instance geometry with override baked in
  4. Alpha < 1 → enable TransparencyAttrib.MAlpha
"""

from __future__ import annotations

from uuid import UUID

import numpy as np
from pydantic import Field, PrivateAttr
from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexArrayFormat,
    GeomVertexData,
    GeomVertexFormat,
    InternalName,
    LineSegs,
    LMatrix3f,
    NodePath,
    Quat,
    Shader,
    TransparencyAttrib,
    Vec4,
)

from robotics_olp.app.config.models import ViewerConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.model.visual import Color
from robotics_olp.domain.scene_model import MeshData
from robotics_olp.geometry import mesh_to_boundary_edges
from robotics_olp.geometry.build_assembly import _rigid_safe_4x4
from robotics_olp.infrastructure.panda3d.shaders import MESH_FRAG, MESH_VERT


def _apply_instance_transform(instance_np: NodePath, tr: np.ndarray) -> None:
    """Set instance node transform from 4x4. Uses setPos+setQuat to avoid singular invert.
    OCC rotation layout differs from Panda3D setFromMatrix: pass R.T for correct orientation."""
    tr = _rigid_safe_4x4(tr)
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
    face_colors: list[Color | None],
    fallback_color: Color,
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


def _has_transparency(face_colors: list[Color | None] | None, default_color: Color) -> bool:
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
    """Return a cached interleaved vertex format: position(3f) + normal(3f) + color(4f)."""
    global _GEOM_VERTEX_FORMAT  # noqa: PLW0603
    if _GEOM_VERTEX_FORMAT is None:
        arr_fmt = GeomVertexArrayFormat()
        arr_fmt.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
        arr_fmt.addColumn(InternalName.getNormal(), 3, Geom.NTFloat32, Geom.CVector)
        arr_fmt.addColumn(InternalName.getColor(), 4, Geom.NTFloat32, Geom.CColor)
        fmt = GeomVertexFormat()
        fmt.addArray(arr_fmt)
        _GEOM_VERTEX_FORMAT = GeomVertexFormat.registerFormat(fmt)
    return _GEOM_VERTEX_FORMAT


def build_geom_node_from_mesh(
    mesh: MeshRepresentation,
    name: str = "part_geom",
    face_colors: list[Color | None] | None = None,
    default_color: Color = (1.0, 1.0, 1.0, 1.0),
) -> GeomNode:
    """
    Build a Panda3D GeomNode from MeshRepresentation.

    Uses numpy bulk writes to GeomVertexData for speed:
    all vertex positions, normals, and colors are packed into a single
    interleaved float32 array and written via memoryview in one operation.
    """
    vertices = mesh.vertices
    normals = mesh.normals
    triangles = mesh.triangles
    if not vertices or not triangles:
        return GeomNode(name)

    n_verts = len(vertices)

    # --- Vertex positions (n, 3) float32 ---
    verts_np = np.array(vertices, dtype=np.float32)

    # --- Normals: vectorized normalization (n, 3) float32 ---
    if len(normals) == n_verts:
        norms_np = np.array(normals, dtype=np.float32)
    else:
        norms_np = np.zeros((n_verts, 3), dtype=np.float32)
        norms_np[:, 2] = 1.0
    lengths = np.linalg.norm(norms_np, axis=1, keepdims=True)
    np.maximum(lengths, 1e-9, out=lengths)
    norms_np /= lengths

    # --- Per-vertex colors (n, 4) float32 ---
    if face_colors is not None:
        colors_np = _build_vertex_color_array(mesh, face_colors, default_color)
    else:
        colors_np = np.empty((n_verts, 4), dtype=np.float32)
        colors_np[:] = default_color

    # --- Pack interleaved: [vx,vy,vz, nx,ny,nz, r,g,b,a] per vertex ---
    packed = np.empty((n_verts, 10), dtype=np.float32)
    packed[:, 0:3] = verts_np
    packed[:, 3:6] = norms_np
    packed[:, 6:10] = colors_np

    # --- Write to Panda3D GeomVertexData in one bulk operation ---
    fmt = _get_vertex_format()
    vdata = GeomVertexData("mesh", fmt, Geom.UHStatic)
    vdata.uncleanSetNumRows(n_verts)
    memoryview(vdata.modifyArray(0)).cast("B")[:] = packed.tobytes()

    # --- Triangle indices ---
    prim = GeomTriangles(Geom.UHStatic)
    for a, b, c in triangles:
        prim.addVertices(a, b, c)

    geom = Geom(vdata)
    geom.addPrimitive(prim)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


def build_geom_node_from_edges(
    polylines: list[list[tuple[float, float, float]]],
    thickness: float = 1.4,
    color: tuple[float, float, float, float] = (0.18, 0.20, 0.24, 1.0),
) -> GeomNode:
    """Build a GeomNode for edge polylines (e.g. boundary edges). Returns the node from LineSegs."""
    lines = LineSegs()
    lines.setThickness(thickness)
    lines.setColor(Vec4(*color))
    for poly in polylines:
        if len(poly) < 2:
            continue
        lines.moveTo(poly[0][0], poly[0][1], poly[0][2])
        for p in poly[1:]:
            lines.drawTo(p[0], p[1], p[2])
    np_result = lines.create()
    return np_result.node() if hasattr(np_result, "node") else np_result


class PandaAssemblyRenderer(StrictBaseModel):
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

    config: ViewerConfig = Field(default_factory=ViewerConfig, description="Viewer appearance and mesh/edge settings")
    _part_geom_cache: dict[UUID, tuple[GeomNode, GeomNode | None]] = PrivateAttr(default_factory=dict)
    _instance_nodes: dict[UUID, NodePath] = PrivateAttr(default_factory=dict)

    def _get_or_build_part_geometry(
        self, part: PartDefinition,
    ) -> tuple[GeomNode, GeomNode | None]:
        """
        Return (color_geom, edges_geom) for this part.

        color_geom has all colors baked into vertex data:
          - If part.face_colors: per-face vertex colors, with part.visual.color
            as fallback for faces without explicit color.
          - If no face_colors: uniform part.visual.color on all vertices.

        Builds once, caches by part.id. Returns copies for each instance.
        """
        part_id = part.id
        if part_id in self._part_geom_cache:
            color_node, edges_node = self._part_geom_cache[part_id]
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

        part_mesh_data = MeshData(
            vertices=list(part.mesh.vertices),
            normals=list(part.mesh.normals),
            triangles=list(part.mesh.triangles),
        )
        edge_data = mesh_to_boundary_edges(part_mesh_data)
        E = self.config.edges
        edges_node = build_geom_node_from_edges(
            edge_data.polylines,
            thickness=E.thickness,
            color=E.color,
        )

        self._part_geom_cache[part_id] = (color_node, edges_node)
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
        _apply_instance_transform(instance_np, np.asarray(instance.transform, dtype=np.float64))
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

        if needs_transparency:
            mesh_np.setTransparency(TransparencyAttrib.MAlpha)
        else:
            mesh_np.setTransparency(TransparencyAttrib.MNone)

        mesh_np.setTwoSided(False)
        mesh_np.setShader(Shader.make(Shader.SL_GLSL, MESH_VERT, MESH_FRAG))

        if not instance.visible:
            mesh_np.hide()

        if edges_geom is not None:
            edge_np = instance_np.attachNewNode(edges_geom)
            edge_np.setLightOff()
            edge_np.setDepthWrite(False)
            edge_np.setDepthOffset(self.config.edges.depth_offset)
            edge_np.setBin(self.config.edges.bin_name, self.config.edges.bin_sort)
            if not instance.visible:
                edge_np.hide()

    def update_visibility(self, instance_id: UUID, visible: bool) -> None:
        """Show or hide a single instance by id — no scene rebuild."""
        node = self._instance_nodes.get(instance_id)
        if node is None:
            return
        if visible:
            node.show()
        else:
            node.hide()

    def render_assembly(self, assembly: Assembly, parent_np: NodePath, depth: int = 0) -> None:
        """Recursively render assembly tree: instances get transform + shared geom; sub-assemblies get a container node."""
        for i, node in enumerate(assembly.nodes):
            if isinstance(node, ComponentInstance):
                self._render_instance(node, parent_np, depth * 1000 + i)
            else:
                sub_np = parent_np.attachNewNode(f"subassembly_{depth}_{i}")
                self.render_assembly(node, sub_np, depth + 1)
