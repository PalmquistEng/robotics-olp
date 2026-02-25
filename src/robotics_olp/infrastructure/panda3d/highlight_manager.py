"""Highlight rendering for hover and selection feedback.

Builds overlay geometry (faces, edges, vertices) for topology hover/selection.
Instance selection has no overlay (geometry stays as-is). Geometry is cached
per part to avoid rebuilding on repeated hovers.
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

from robotics_olp.config.models import ViewerHighlightConfig
from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.domain.model.selection import PickMode, PickResult, ViewMode
from robotics_olp.infrastructure.panda3d.assembly_renderer import (
    PandaAssemblyRenderer,
    build_edge_geom,
    build_vertex_marker_geom,
    face_boundary_polylines,
)
from robotics_olp.infrastructure.panda3d.pick_buffer import (
    MAIN_CAMERA_MASK,
    PICK_CAMERA_MASK,
)

if TYPE_CHECKING:
    ApplyEdgeShaderFn = Callable[[NodePath, float, tuple[float, ...]], None]
    ApplyVertexMarkerShaderFn = Callable[[NodePath, float, tuple[float, ...]], None]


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
    apply_vertex_marker_shader:
        Callback that applies the screen-space vertex marker shader + uniforms.
    """

    def __init__(
        self,
        config: ViewerHighlightConfig,
        renderer: PandaAssemblyRenderer,
        apply_edge_shader: ApplyEdgeShaderFn,
        apply_vertex_marker_shader: ApplyVertexMarkerShaderFn,
    ) -> None:
        self._config = config
        self._renderer = renderer
        self._apply_edge_shader = apply_edge_shader
        self._apply_vertex_marker_shader = apply_vertex_marker_shader
        self._geom_cache: dict[tuple[UUID, str, int], GeomNode] = {}
        self._instance_cache: dict[UUID, ComponentInstance] = {}
        self._live_highlights: dict[int, list[NodePath]] = {}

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

    def build_assembly_hover(
        self,
        instance_ids: set[UUID],
        parent: NodePath,
    ) -> None:
        """Build yellow boundary-edge highlight for all given instances (e.g. assembly subtree hover)."""
        self.clear_highlight(parent)
        for iid in instance_ids:
            instance = self._instance_cache.get(iid)
            if instance is None:
                continue
            polylines = self._renderer.get_boundary_polylines(instance.part)
            self._attach_boundary_edges(instance, parent, polylines, is_hover=True)

    def clear_highlight(self, parent: NodePath) -> None:
        """Remove highlights belonging to *parent* only."""
        key = id(parent)
        for np_ in self._live_highlights.pop(key, []):
            if not np_.isEmpty():
                np_.removeNode()
        while parent.getNumChildren() > 0:
            parent.getChild(0).removeNode()

    def _track(self, parent: NodePath, np_: NodePath) -> None:
        """Register *np_* as belonging to *parent* for targeted cleanup."""
        self._live_highlights.setdefault(id(parent), []).append(np_)

    # -- Colour helpers ----------------------------------------------------

    @property
    def _hover_line(self) -> Vec4:
        return Vec4(*self._config.hover_line)

    @property
    def _sel_face(self) -> Vec4:
        return Vec4(*self._config.selection_face)

    @property
    def _sel_line(self) -> Vec4:
        return Vec4(*self._config.selection_line)

    def _attach_boundary_edges(
        self,
        instance: ComponentInstance,
        parent: NodePath,
        polylines: list[list[Point3]],
        *,
        is_hover: bool,
    ) -> None:
        """Draw boundary polylines as highlighted edges (3px, hover or selection boundary color)."""
        if not polylines:
            return
        node = build_edge_geom(polylines)
        if node is None:
            return
        color = self._config.hover_line if is_hover else self._config.selection_boundary_line
        edge_np = parent.attachNewNode(node.makeCopy())
        src_np = self._renderer.get_instance_np(instance.id)
        if src_np is not None:
            edge_np.reparentTo(src_np)
            edge_np.show(MAIN_CAMERA_MASK)
            edge_np.hide(PICK_CAMERA_MASK)
            self._track(parent, edge_np)
        self._apply_edge_shader(edge_np, self._config.highlight_boundary_thickness, color)
        edge_np.setBin("fixed", 100)
        edge_np.setDepthWrite(False)
        edge_np.setDepthOffset(0)
        # HLR: depth test on so highlight respects hidden line removal
        edge_np.setDepthTest(self._renderer.get_view_mode() == ViewMode.HLR)

    # -- Instance ----------------------------------------------------------

    def _highlight_instance(
        self, instance: ComponentInstance, parent: NodePath, *, is_hover: bool,
    ) -> None:
        """Hover: yellow boundary edges only. Selection: no overlay (instance stays as-is)."""
        if not is_hover:
            return
        src_np = self._renderer.get_instance_np(instance.id)
        if src_np is None:
            return
        polylines = self._renderer.get_boundary_polylines(instance.part)
        self._attach_boundary_edges(instance, parent, polylines, is_hover=True)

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
        if is_hover:
            polylines = face_boundary_polylines(instance.part.mesh, face_index)
            self._attach_boundary_edges(instance, parent, polylines, is_hover=True)
            return
        # HLR mode: edge highlight only, no face overlay
        if self._renderer.get_view_mode() == ViewMode.HLR:
            polylines = face_boundary_polylines(instance.part.mesh, face_index)
            self._attach_boundary_edges(instance, parent, polylines, is_hover=False)
            return

        cache_key = (instance.part.id, "face", face_index)
        node = self._geom_cache.get(cache_key)
        if node is None:
            node = self._build_face_geom(instance.part.mesh, face_index)
            if node is None:
                return
            self._geom_cache[cache_key] = node

        face_np = parent.attachNewNode(node.makeCopy())
        src_np = self._renderer.get_instance_np(instance.id)
        if src_np is not None:
            face_np.reparentTo(src_np)
            face_np.show(MAIN_CAMERA_MASK)
            face_np.hide(PICK_CAMERA_MASK)
            self._track(parent, face_np)
        self._apply_face_attribs(face_np, self._sel_face)
        polylines = face_boundary_polylines(instance.part.mesh, face_index)
        self._attach_boundary_edges(instance, parent, polylines, is_hover=False)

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
            edge_np.reparentTo(src_np)
            edge_np.show(MAIN_CAMERA_MASK)
            edge_np.hide(PICK_CAMERA_MASK)
            self._track(parent, edge_np)
        self._apply_edge_shader(edge_np, self._config.highlight_line_thickness, color)
        edge_np.setBin("fixed", 100)
        edge_np.setDepthWrite(False)
        edge_np.setDepthOffset(0)
        # HLR: depth test on so highlight respects hidden line removal
        edge_np.setDepthTest(self._renderer.get_view_mode() == ViewMode.HLR)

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

        radius_px = (
            self._config.vertex_marker_radius_hover_px
            if is_hover
            else self._config.vertex_marker_radius_px
        )
        color: tuple[float, ...] = (
            self._config.hover_line if is_hover else self._config.selection_line
        )
        node = build_vertex_marker_geom(pos)

        vert_np = parent.attachNewNode(node)
        src_np = self._renderer.get_instance_np(instance.id)
        if src_np is not None:
            vert_np.reparentTo(src_np)
            vert_np.show(MAIN_CAMERA_MASK)
            vert_np.hide(PICK_CAMERA_MASK)
            self._track(parent, vert_np)
        self._apply_vertex_marker_shader(vert_np, radius_px, color)
        vert_np.setBin("fixed", 100)
        vert_np.setDepthWrite(False)
        vert_np.setDepthOffset(0)
        # HLR: depth test on so vertex marker respects hidden line removal
        vert_np.setDepthTest(self._renderer.get_view_mode() == ViewMode.HLR)

    # -- Shared attrib helper ----------------------------------------------

    def _apply_face_attribs(self, np_: NodePath, color: Vec4) -> None:
        """Semi-transparent face overlay; depth test on so it does not show through other geometry."""
        np_.setShaderOff(2)
        np_.setLightOff(2)
        np_.setColor(color, 2)
        np_.setTransparency(TransparencyAttrib.MAlpha)
        np_.setBin("transparent", 10)
        np_.setDepthTest(True)
        np_.setDepthWrite(False)
        np_.setDepthOffset(self._config.depth_offset)
        np_.setTwoSided(True)
