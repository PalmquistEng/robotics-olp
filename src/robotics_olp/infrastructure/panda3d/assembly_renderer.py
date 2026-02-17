"""
Render Assembly with true instancing: one geometry cache per PartDefinition,
one NodePath per ComponentInstance with transform. Never build geometry per instance.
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
    GeomVertexWriter,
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
from robotics_olp.domain.scene_model import MeshData
from robotics_olp.geometry import mesh_to_boundary_edges
from robotics_olp.infrastructure.panda3d.shaders import MESH_FRAG, MESH_VERT


def _rigid_safe_4x4(tr: np.ndarray) -> np.ndarray:
    """Return tr if valid rigid (|det| ~ 1), else identity."""
    if tr.size != 16:
        return np.eye(4, dtype=np.float64)
    tr = np.asarray(tr, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(tr)):
        return np.eye(4, dtype=np.float64)
    try:
        det = np.linalg.det(tr)
        if not np.isfinite(det) or abs(det) < 0.5 or abs(det) > 1.5:
            return np.eye(4, dtype=np.float64)
    except Exception:
        return np.eye(4, dtype=np.float64)
    return tr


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


def build_geom_node_from_mesh(
    mesh: MeshRepresentation,
    name: str = "part_geom",
    default_vertex_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> GeomNode:
    """Build a single Panda3D GeomNode from MeshRepresentation. Geometry in OCC coordinates (Z-up)."""
    vertices = list(mesh.vertices)
    normals = list(mesh.normals)
    triangles = list(mesh.triangles)
    if not vertices or not triangles:
        node = GeomNode(name)
        return node

    n_verts = len(vertices)
    resolved_normals = normals if len(normals) == n_verts else [(0.0, 0.0, 1.0)] * n_verts
    normals_normalized = []
    for n in resolved_normals:
        n2 = np.array(n, dtype=np.float64)
        length = float(np.linalg.norm(n2))
        if length > 1e-9:
            normals_normalized.append(tuple(n2 / length))
        else:
            normals_normalized.append((0.0, 0.0, 1.0))

    arr_fmt = GeomVertexArrayFormat()
    arr_fmt.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
    arr_fmt.addColumn(InternalName.getNormal(), 3, Geom.NTFloat32, Geom.CVector)
    arr_fmt.addColumn(InternalName.getColor(), 4, Geom.NTFloat32, Geom.CColor)
    fmt = GeomVertexFormat()
    fmt.addArray(arr_fmt)
    fmt = GeomVertexFormat.registerFormat(fmt)
    vdata = GeomVertexData("mesh", fmt, Geom.UHStatic)
    vertex_w = GeomVertexWriter(vdata, "vertex")
    normal_w = GeomVertexWriter(vdata, "normal")
    color_w = GeomVertexWriter(vdata, "color")
    for i, v in enumerate(vertices):
        vertex_w.addData3(v[0], v[1], v[2])
        n = normals_normalized[i]
        normal_w.addData3(n[0], n[1], n[2])
        color_w.addData4(*default_vertex_color)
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
    """

    config: ViewerConfig = Field(default_factory=ViewerConfig, description="Viewer appearance and mesh/edge settings")
    _part_geom_cache: dict[UUID, tuple[GeomNode, GeomNode | None]] = PrivateAttr(default_factory=dict)

    def _get_or_build_part_geometry(self, part: PartDefinition) -> tuple[GeomNode, GeomNode | None]:
        """Return (mesh_geom_node, edges_geom_node) for this part. Build once, cache by part.id."""
        part_id = part.id
        if part_id in self._part_geom_cache:
            mesh_node, edges_node = self._part_geom_cache[part_id]
            return mesh_node.makeCopy(), (edges_node.makeCopy() if edges_node else None)

        mesh_cfg = self.config.mesh.diffuse_color
        mesh_node = build_geom_node_from_mesh(
            part.mesh,
            name=f"part_{part_id.hex[:8]}",
            default_vertex_color=mesh_cfg,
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
        self._part_geom_cache[part_id] = (mesh_node, edges_node)
        return mesh_node.makeCopy(), edges_node.makeCopy() if edges_node else None

    def _render_instance(self, instance: ComponentInstance, parent_np: NodePath, index: int) -> None:
        """One NodePath per instance: transform + shared geometry (copied from cache)."""
        instance_np = parent_np.attachNewNode(f"instance_{index}")
        _apply_instance_transform(instance_np, np.asarray(instance.transform, dtype=np.float64))

        mesh_geom, edges_geom = self._get_or_build_part_geometry(instance.part)
        mesh_np = instance_np.attachNewNode(mesh_geom)
        mesh_np.setTransparency(TransparencyAttrib.MNone)
        mesh_np.setTwoSided(False)
        mesh_np.setShader(Shader.make(Shader.SL_GLSL, MESH_VERT, MESH_FRAG))
        visual = instance.effective_visual()
        mesh_np.setColor(*visual.color)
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

    def render_assembly(self, assembly: Assembly, parent_np: NodePath, depth: int = 0) -> None:
        """Recursively render assembly tree: instances get transform + shared geom; sub-assemblies get a container node."""
        for i, node in enumerate(assembly.nodes):
            if isinstance(node, ComponentInstance):
                self._render_instance(node, parent_np, depth * 1000 + i)
            else:
                sub_np = parent_np.attachNewNode(f"subassembly_{depth}_{i}")
                self.render_assembly(node, sub_np, depth + 1)
