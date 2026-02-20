"""Highlight rendering for hover and selection feedback.

Builds semi-transparent overlay geometry (faces, edges, vertices) on top
of the assembly to visualise the current hover or selection state.
Geometry is cached per part to avoid rebuilding on repeated hovers.
"""

from __future__ import annotations

import array
from typing import TYPE_CHECKING, Callable
from uuid import UUID

from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    NodePath,
    TransparencyAttrib,
    Vec4,
)

from robotics_olp.app.config.models import ViewerHighlightConfig
from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.infrastructure.panda3d.assembly_renderer import (
    PandaAssemblyRenderer,
    build_edge_geom,
)

if TYPE_CHECKING:
    ApplyEdgeShaderFn = Callable[[NodePath, float, tuple[float, ...]], None]


class HighlightManager:
    """Manages hover and selection highlight overlays.

    Parameters
    ----------
    config:
        Highlight colour / thickness settings.
    renderer:
        The assembly renderer (used for instance transforms and polylines).
    apply_edge_shader:
        Callback that applies the GPU edge shader + uniforms to a NodePath.
    """

    def __init__(
        self,
        config: ViewerHighlightConfig,
        renderer: PandaAssemblyRenderer,
        apply_edge_shader: ApplyEdgeShaderFn,
    ) -> None:
        self._config = config
        self._renderer = renderer
        self._apply_edge_shader = apply_edge_shader
        self._geom_cache: dict[tuple[UUID, str, int], GeomNode] = {}
        self._instance_cache: dict[UUID, ComponentInstance] = {}

    # -- Public API --------------------------------------------------------

    @property
    def instance_cache(self) -> dict[UUID, ComponentInstance]:
        return self._instance_cache

    def clear_cache(self) -> None:
        self._geom_cache.clear()
        self._instance_cache.clear()

    def set_renderer(self, renderer: PandaAssemblyRenderer) -> None:
        self._renderer = renderer

    def build_highlight(
        self,
        result: PickResult,
        parent: NodePath,
        *,
        is_hover: bool,
    ) -> None:
        """Build highlight geometry for *result* under *parent*."""
        instance = self._instance_cache.get(result.instance_id)
        if instance is None:
            return

        if result.mode == PickMode.INSTANCE:
            self._highlight_instance(instance, parent, is_hover=is_hover)
        elif result.mode == PickMode.FACE and result.face_index is not None:
            self._highlight_face(instance, result.face_index, parent, is_hover=is_hover)
        elif result.mode == PickMode.EDGE and result.edge_index is not None:
            self._highlight_edge(instance, result.edge_index, parent, is_hover=is_hover)
        elif result.mode == PickMode.VERTEX and result.vertex_index is not None:
            self._highlight_vertex(instance, result.vertex_index, parent, is_hover=is_hover)

    @staticmethod
    def clear_highlight(parent: NodePath) -> None:
        while parent.getNumChildren() > 0:
            parent.getChild(0).removeNode()

    # -- Colour helpers ----------------------------------------------------

    @property
    def _hover_face(self) -> Vec4:
        return Vec4(*self._config.hover_face)

    @property
    def _hover_line(self) -> Vec4:
        return Vec4(*self._config.hover_line)

    @property
    def _sel_face(self) -> Vec4:
        return Vec4(*self._config.selection_face)

    @property
    def _sel_line(self) -> Vec4:
        return Vec4(*self._config.selection_line)

    # -- Instance ----------------------------------------------------------

    def _highlight_instance(
        self, instance: ComponentInstance, parent: NodePath, *, is_hover: bool,
    ) -> None:
        src_np = self._renderer.get_instance_np(instance.id)
        if src_np is None:
            return

        cache_key = (instance.part.id, "instance", 0)
        node = self._geom_cache.get(cache_key)
        if node is None:
            mesh = instance.part.mesh
            n = len(mesh.vertices)
            if n == 0:
                return
            vdata = GeomVertexData("inst_hl", GeomVertexFormat.getV3(), Geom.UHStatic)
            vdata.uncleanSetNumRows(n)
            buf = array.array("f")
            for v in mesh.vertices:
                buf.extend(v)
            memoryview(vdata.modifyArray(0)).cast("B")[:] = bytes(buf)
            prim = GeomTriangles(Geom.UHStatic)
            for a, b, c in mesh.triangles:
                prim.addVertices(a, b, c)
            geom = Geom(vdata)
            geom.addPrimitive(prim)
            node = GeomNode("inst_hl")
            node.addGeom(geom)
            self._geom_cache[cache_key] = node

        color = self._hover_face if is_hover else self._sel_face
        inst_np = parent.attachNewNode(node.makeCopy())
        if src_np is not None:
            inst_np.setMat(src_np.getMat())
        self._apply_face_attribs(inst_np, color)

    # -- Face --------------------------------------------------------------

    @staticmethod
    def _build_face_geom(mesh: MeshRepresentation, face_index: int) -> GeomNode | None:
        if face_index >= len(mesh.face_triangle_ranges):
            return None
        tri_start, tri_end = mesh.face_triangle_ranges[face_index]
        face_tris = mesh.triangles[tri_start:tri_end]

        used = sorted({v for tri in face_tris for v in tri})
        remap = {old: new for new, old in enumerate(used)}

        n = len(used)
        vdata = GeomVertexData("face_hl", GeomVertexFormat.getV3(), Geom.UHStatic)
        vdata.uncleanSetNumRows(n)
        buf = array.array("f")
        for vi in used:
            buf.extend(mesh.vertices[vi])
        memoryview(vdata.modifyArray(0)).cast("B")[:] = bytes(buf)

        prim = GeomTriangles(Geom.UHStatic)
        for a, b, c in face_tris:
            prim.addVertices(remap[a], remap[b], remap[c])

        geom = Geom(vdata)
        geom.addPrimitive(prim)
        node = GeomNode("face_hl")
        node.addGeom(geom)
        return node

    def _highlight_face(
        self,
        instance: ComponentInstance,
        face_index: int,
        parent: NodePath,
        *,
        is_hover: bool,
    ) -> None:
        cache_key = (instance.part.id, "face", face_index)
        node = self._geom_cache.get(cache_key)
        if node is None:
            node = self._build_face_geom(instance.part.mesh, face_index)
            if node is None:
                return
            self._geom_cache[cache_key] = node

        color = self._hover_face if is_hover else self._sel_face
        face_np = parent.attachNewNode(node.makeCopy())
        src_np = self._renderer.get_instance_np(instance.id)
        if src_np is not None:
            face_np.setMat(src_np.getMat())
        self._apply_face_attribs(face_np, color)

    # -- Edge --------------------------------------------------------------

    def _highlight_edge(
        self,
        instance: ComponentInstance,
        edge_index: int,
        parent: NodePath,
        *,
        is_hover: bool,
    ) -> None:
        cache_key = (instance.part.id, "edge", edge_index)
        node = self._geom_cache.get(cache_key)
        if node is None:
            polys = self._renderer.get_boundary_polylines(instance.part)
            if edge_index >= len(polys):
                return
            polyline = polys[edge_index]
            if len(polyline) < 2:
                return
            node = build_edge_geom([polyline])
            if node is None:
                return
            self._geom_cache[cache_key] = node

        color = self._hover_line if is_hover else self._sel_line
        edge_np = parent.attachNewNode(node.makeCopy())
        src_np = self._renderer.get_instance_np(instance.id)
        if src_np is not None:
            edge_np.setMat(src_np.getMat())
        self._apply_edge_shader(edge_np, self._config.highlight_line_thickness, color)
        edge_np.setBin("fixed", 100)
        edge_np.setDepthTest(True)
        edge_np.setDepthWrite(False)
        edge_np.setDepthOffset(self._config.depth_offset)

    # -- Vertex ------------------------------------------------------------

    def _highlight_vertex(
        self,
        instance: ComponentInstance,
        vertex_index: int,
        parent: NodePath,
        *,
        is_hover: bool,
    ) -> None:
        brep = instance.part.brep
        if vertex_index >= len(brep.vertices):
            return
        pos = brep.vertices[vertex_index].position

        arm = 1.5
        crosshairs: list[list[Point3]] = [
            [(pos[0] - arm, pos[1], pos[2]), (pos[0] + arm, pos[1], pos[2])],
            [(pos[0], pos[1] - arm, pos[2]), (pos[0], pos[1] + arm, pos[2])],
            [(pos[0], pos[1], pos[2] - arm), (pos[0], pos[1], pos[2] + arm)],
        ]

        color = self._hover_line if is_hover else self._sel_line
        node = build_edge_geom(crosshairs)
        if node is None:
            return

        vert_np = parent.attachNewNode(node)
        src_np = self._renderer.get_instance_np(instance.id)
        if src_np is not None:
            vert_np.setMat(src_np.getMat())
        self._apply_edge_shader(vert_np, 5.0, color)
        vert_np.setBin("fixed", 100)
        vert_np.setDepthTest(True)
        vert_np.setDepthWrite(False)
        vert_np.setDepthOffset(3)

    # -- Shared attrib helper ----------------------------------------------

    def _apply_face_attribs(self, np_: NodePath, color: Vec4) -> None:
        np_.setShaderOff(2)
        np_.setLightOff(2)
        np_.setColor(color, 2)
        np_.setTransparency(TransparencyAttrib.MAlpha)
        np_.setBin("fixed", 100)
        np_.setDepthTest(True)
        np_.setDepthWrite(False)
        np_.setDepthOffset(self._config.depth_offset)
        np_.setTwoSided(True)
