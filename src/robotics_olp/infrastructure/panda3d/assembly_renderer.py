"""
Render Assembly with true instancing: one geometry cache per PartDefinition,
one NodePath per ComponentInstance with transform.

See part_geometry, boundary_edges, and line_geom for mesh/edge/vertex geometry
building. This module provides PandaAssemblyRenderer and re-exports the public
API used by highlight_manager and scene_environment.
"""

from __future__ import annotations

from uuid import UUID

import numpy as np
from panda3d.core import (
    ColorAttrib,
    ColorWriteAttrib,
    CullBinAttrib,
    GeomNode,
    LVecBase2f,
    LPoint3,
    NodePath,
    Shader,
    Texture,
    TransparencyAttrib,
    Vec3,
    Vec4,
)

from robotics_olp.config.models import ViewerConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.material import Material
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.model.selection import InspectionMode, ProjectionMode, ViewMode
from robotics_olp.core_types import Point2, Point3
from robotics_olp.infrastructure.panda3d.boundary_edges import (
    boundary_polylines,
    build_boundary_to_brep_map,
    face_boundary_polylines,
    filter_parametric_seam_polylines,
)
from robotics_olp.infrastructure.panda3d.line_geom import (
    build_edge_geom,
    build_edge_pick_geom,
    build_vertex_marker_geom,
    build_vertex_point_geom,
)
from robotics_olp.infrastructure.panda3d.part_geometry import (
    apply_instance_transform,
    build_geom_node_from_mesh,
    has_transparency,
)
from robotics_olp.infrastructure.panda3d.pick_buffer import (
    BOTH_CAMERA_MASK,
    MAIN_CAMERA_MASK,
    OUTLINE_CAMERA_MASK,
    PICK_CAMERA_MASK,
)
from robotics_olp.infrastructure.panda3d.pick_registry import PickRegistry
from robotics_olp.infrastructure.panda3d.shaders import (
    EDGE_FRAG,
    EDGE_HIDDEN_FRAG,
    EDGE_VERT,
    MESH_FRAG,
    MESH_VERT,
)

# Re-export for callers that import from assembly_renderer
__all__ = [
    "PandaAssemblyRenderer",
    "build_edge_geom",
    "build_vertex_marker_geom",
    "face_boundary_polylines",
]


class PandaAssemblyRenderer:
    """
    Renders an Assembly: one geometry cache per PartDefinition, one NodePath per
    ComponentInstance with transform. Geometry is built once per part and reused.
    """

    def __init__(self, config: ViewerConfig) -> None:
        self.config = config
        self._part_geom_cache: dict[
            UUID,
            tuple[GeomNode, GeomNode | None, list[list[Point3]], list[int | None]],
        ] = {}
        self._instance_nodes: dict[UUID, NodePath] = {}
        self._instance_parts: dict[UUID, PartDefinition] = {}
        self._instance_transforms: dict[UUID, np.ndarray] = {}
        self._instance_mesh_needs_transparency: dict[UUID, bool] = {}
        self._pick_registry: PickRegistry | None = None
        self._viewport_size: Point2 = (800.0, 600.0)
        self._isolated_ids: set[UUID] | None = None
        self._ghosted_ids: set[UUID] = set()
        self._ghosted_pickable: bool = True
        self._occlusion_hidden: set[UUID] = set()
        self._user_transparency: dict[UUID, float] = {}
        self._inspection_mode: InspectionMode = InspectionMode.OFF
        self._active_node_id: UUID | None = None
        self._view_mode: ViewMode = ViewMode.SHADED_WITH_EDGES
        self._hlr_depth_texture: Texture | None = None
        self._hlr_projection: ProjectionMode = ProjectionMode.PERSPECTIVE
        self._hlr_camera_position: Point3 = (0.0, 0.0, 1000.0)
        self._hlr_view_direction: Point3 = (0.0, 1.0, 0.0)

    def _get_or_build_part_geometry(
        self, part: PartDefinition,
    ) -> tuple[GeomNode, GeomNode | None]:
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
        all_polys = boundary_polylines(part.mesh, brep_verts)
        all_brep_map = build_boundary_to_brep_map(all_polys, part.brep)
        polys, brep_map = filter_parametric_seam_polylines(
            all_polys,
            all_brep_map,
            part.brep,
        )
        edges_node = build_edge_geom(polys)

        self._part_geom_cache[part_id] = (color_node, edges_node, polys, brep_map)
        return (
            color_node.makeCopy(),
            edges_node.makeCopy() if edges_node else None,
        )

    def _render_instance(self, instance: ComponentInstance, parent_np: NodePath, index: int) -> None:
        instance_np = parent_np.attachNewNode(f"instance_{index}")
        inst_tr = np.asarray(instance.transform, dtype=np.float64)
        apply_instance_transform(instance_np, inst_tr)
        self._instance_nodes[instance.id] = instance_np
        self._instance_parts[instance.id] = instance.part
        self._instance_transforms[instance.id] = inst_tr
        instance_np.setPythonTag("instance_id", instance.id)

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
            needs_transparency = has_transparency(
                instance.part.face_colors, instance.part.visual.color,
            )

        mesh_np = instance_np.attachNewNode(color_geom)
        mesh_np.setAttrib(ColorAttrib.makeVertex())

        self._instance_mesh_needs_transparency[instance.id] = needs_transparency
        if instance.visual_override and instance.visual_override.transparent:
            self._user_transparency[instance.id] = float(instance.visual_override.alpha)
            needs_transparency = True
        if needs_transparency:
            mesh_np.setTransparency(TransparencyAttrib.MAlpha)
        else:
            mesh_np.setTransparency(TransparencyAttrib.MNone)
        if instance.visual_override and instance.visual_override.transparent:
            mesh_np.setColorScale(1.0, 1.0, 1.0, instance.visual_override.alpha)

        mesh_np.setTwoSided(True)
        mesh_np.setShader(Shader.make(Shader.SL_GLSL, MESH_VERT, MESH_FRAG))
        mesh_np.setShaderInput("u_ghost_alpha", 1.0)
        mesh_np.setShaderInput("u_ghost_color", Vec4(0.48, 0.48, 0.5, 1.0))
        mesh_np.setShaderInput("u_metallic", 0.0)
        mesh_np.setShaderInput("u_roughness", 0.5)
        mesh_np.setShaderInput("u_base_color_override", Vec3(0, 0, 0))
        mesh_np.setShaderInput("u_use_base_color_override", 0.0)
        mesh_np.setShaderInput("u_env_intensity", 0.5)
        user_alpha_init = instance.visual_override.alpha if (instance.visual_override and instance.visual_override.transparent) else 1.0
        mesh_np.setShaderInput("u_user_alpha", user_alpha_init)

        if instance.material_override is not None:
            mat = instance.material_override
            mesh_np.setShaderInput("u_metallic", float(mat.metallic))
            mesh_np.setShaderInput("u_roughness", float(mat.roughness))
            if mat.color is not None:
                mesh_np.setShaderInput(
                    "u_base_color_override",
                    Vec3(mat.color[0], mat.color[1], mat.color[2]),
                )
                mesh_np.setShaderInput("u_use_base_color_override", 1.0)

        instance_np.show(BOTH_CAMERA_MASK)
        instance_np.hide(OUTLINE_CAMERA_MASK)
        instance_np.setTag("pick", "on")
        mesh_np.setTag("outline", "on")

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

        E = self.config.edges
        if edges_geom is not None:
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
            edge_np.hide(PICK_CAMERA_MASK)
        self._apply_view_mode_to_instance(instance_np, instance.visible)

        if reg is not None:
            self._build_edge_pick_geom(
                instance, instance_np,
                self.get_boundary_polylines(instance.part),
            )
            self._build_vertex_pick_geom(instance, instance_np)

    def _apply_view_mode_to_instance(
        self,
        instance_np: NodePath,
        instance_visible: bool,
        *,
        mesh_visible_from_state: bool = True,
        edge_visible_from_state: bool = True,
    ) -> None:
        """Apply view mode to mesh and edge visibility. Combines with ghost/isolate state."""
        if instance_np.getNumChildren() == 0:
            return
        mesh_np = instance_np.getChild(0)
        if self._view_mode == ViewMode.HLR:
            self._apply_hlr_to_instance(instance_np, instance_visible)
            return
        self._clear_hlr_overlays(instance_np)
        # Restore color write and bin when not in HLR (mesh may have been depth-only)
        mesh_np.clearAttrib(ColorWriteAttrib.getClassType())
        mesh_np.clearAttrib(CullBinAttrib.getClassType())
        mesh_visible = instance_visible and mesh_visible_from_state
        if mesh_visible and self._view_mode == ViewMode.WIREFRAME:
            mesh_np.show()
            mesh_np.hide(MAIN_CAMERA_MASK)
        elif mesh_visible:
            mesh_np.show()
            mesh_np.show(MAIN_CAMERA_MASK)
        else:
            mesh_np.hide()
        if instance_np.getNumChildren() > 1:
            edge_np = instance_np.getChild(1)
            E = self.config.edges
            # Restore edge state that HLR may have changed
            edge_np.setBin(E.bin_name, E.bin_sort)
            edge_np.setDepthOffset(E.depth_offset)
            edge_np.setTransparency(TransparencyAttrib.MAlpha)
            edge_np.setDepthTest(self._view_mode == ViewMode.SHADED_WITH_EDGES)
            show_edge = (
                instance_visible
                and edge_visible_from_state
                and self._view_mode != ViewMode.SHADED
            )
            if show_edge:
                edge_np.show(MAIN_CAMERA_MASK)
            else:
                edge_np.hide(MAIN_CAMERA_MASK)

    def _apply_hlr_to_all(self) -> None:
        """Apply HLR rendering to all instances. Ignores ghost; respects isolate."""
        for instance_id, np in self._instance_nodes.items():
            if self._isolated_ids is not None and instance_id not in self._isolated_ids:
                np.hide(BOTH_CAMERA_MASK)
                continue
            np.show(BOTH_CAMERA_MASK)
            self._apply_hlr_to_instance(np, True)
        self._apply_pick_visibility()

    def _clear_hlr_overlays(self, instance_np: NodePath) -> None:
        i = instance_np.getNumChildren() - 1
        while i >= 0:
            child = instance_np.getChild(i)
            if child.getTag("hlr") == "on":
                child.removeNode()
            i -= 1

    def _instance_id_from_node(self, instance_np: NodePath) -> UUID | None:
        value = instance_np.getPythonTag("instance_id")
        return value if isinstance(value, UUID) else None

    def _silhouette_polylines(self, instance_id: UUID) -> list[list[Point3]]:
        part = self._instance_parts.get(instance_id)
        tr = self._instance_transforms.get(instance_id)
        if part is None or tr is None:
            return []
        verts = np.asarray(part.mesh.vertices, dtype=np.float64)
        tris = np.asarray(part.mesh.triangles, dtype=np.int32)
        if len(verts) == 0 or len(tris) == 0:
            return []

        r = tr[0:3, 0:3]
        t = tr[0:3, 3]
        inv_r = np.linalg.inv(r)
        cam_world = np.asarray(self._hlr_camera_position, dtype=np.float64)
        view_world = np.asarray(self._hlr_view_direction, dtype=np.float64)
        cam_local = (cam_world - t) @ inv_r
        view_local = view_world @ inv_r
        view_norm = np.linalg.norm(view_local)
        if view_norm < 1e-12:
            view_local = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            view_local = view_local / view_norm

        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        nlen = np.linalg.norm(normals, axis=1, keepdims=True)
        nlen[nlen < 1e-12] = 1.0
        normals = normals / nlen
        centers = (v0 + v1 + v2) / 3.0

        if self._hlr_projection == ProjectionMode.PERSPECTIVE:
            dirs_to_cam = cam_local[None, :] - centers
            dlen = np.linalg.norm(dirs_to_cam, axis=1, keepdims=True)
            dlen[dlen < 1e-12] = 1.0
            dirs_to_cam = dirs_to_cam / dlen
            facing = np.einsum("ij,ij->i", normals, dirs_to_cam)
        else:
            to_camera = -view_local
            facing = normals @ to_camera

        tol = 0.01
        edge_to_tri: dict[tuple[int, int], list[int]] = {}
        for ti, tri in enumerate(tris):
            i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
            for a, b in ((i0, i1), (i1, i2), (i2, i0)):
                key = (a, b) if a < b else (b, a)
                edge_to_tri.setdefault(key, []).append(ti)

        silhouettes: list[list[Point3]] = []
        for (a, b), adj in edge_to_tri.items():
            if len(adj) != 2:
                continue
            f0 = facing[adj[0]]
            f1 = facing[adj[1]]
            if abs(f0) < tol:
                f0 = 0.0
            if abs(f1) < tol:
                f1 = 0.0
            if (f0 > 0.0 and f1 < 0.0) or (f0 < 0.0 and f1 > 0.0):
                p0 = verts[a]
                p1 = verts[b]
                silhouettes.append(
                    [
                        (float(p0[0]), float(p0[1]), float(p0[2])),
                        (float(p1[0]), float(p1[1]), float(p1[2])),
                    ]
                )
        return silhouettes

    def set_hlr_depth_texture(self, depth_tex: Texture | None) -> None:
        """Set depth texture used by hidden-edge pass in HLR mode."""
        self._hlr_depth_texture = depth_tex

    def set_hlr_view(
        self,
        projection: ProjectionMode,
        camera_position: Point3,
        view_direction: Point3,
    ) -> None:
        self._hlr_projection = projection
        self._hlr_camera_position = camera_position
        self._hlr_view_direction = view_direction
        if self._view_mode == ViewMode.HLR:
            self._apply_hlr_to_all()

    def _apply_hlr_to_instance(self, instance_np: NodePath, instance_visible: bool) -> None:
        """HLR mode: depth prepass + visible-edge pass + hidden-edge dashed pass."""
        if instance_np.getNumChildren() == 0:
            return
        mesh_np = instance_np.getChild(0)
        edge_np = instance_np.getChild(1) if instance_np.getNumChildren() > 1 else None
        self._clear_hlr_overlays(instance_np)
        if not instance_visible:
            mesh_np.hide()
            if edge_np is not None:
                edge_np.hide(MAIN_CAMERA_MASK)
            return
        # Mesh: depth-only (no color write), fills depth buffer for edge clipping.
        # Explicit show(MAIN_CAMERA_MASK) clears per-camera hide left by wireframe mode.
        mesh_np.show()
        mesh_np.show(MAIN_CAMERA_MASK)
        mesh_np.setAttrib(ColorWriteAttrib.make(ColorWriteAttrib.C_off))
        mesh_np.setTransparency(TransparencyAttrib.MNone)
        mesh_np.setDepthTest(True)
        mesh_np.setDepthWrite(True)
        # Fixed bin sort 0: all meshes drawn first to fill depth buffer
        mesh_np.setBin("fixed", 0)
        if edge_np is None:
            return

        H = self.config.hlr
        # Pass 2: visible edges (regular depth test).
        edge_np.setShader(Shader.make(Shader.SL_GLSL, EDGE_VERT, EDGE_FRAG), 2)
        edge_np.setShaderInput("u_color", Vec4(*H.edge_color))
        edge_np.setShaderInput("u_thickness_px", H.edge_thickness)
        edge_np.setShaderInput("u_viewport_size", LVecBase2f(*self._viewport_size))
        edge_np.setTransparency(TransparencyAttrib.MNone)
        edge_np.setDepthTest(True)
        edge_np.setDepthWrite(False)
        edge_np.setBin("fixed", 10)
        edge_np.setDepthOffset(1)
        edge_np.show(MAIN_CAMERA_MASK)

        instance_id = self._instance_id_from_node(instance_np)
        if instance_id is not None:
            sil_polys = self._silhouette_polylines(instance_id)
            sil_geom = build_edge_geom(sil_polys)
            if sil_geom is not None:
                sil_np = instance_np.attachNewNode(sil_geom)
                sil_np.setTag("hlr", "on")
                sil_np.setShader(Shader.make(Shader.SL_GLSL, EDGE_VERT, EDGE_FRAG), 2)
                sil_np.setShaderInput("u_color", Vec4(*H.edge_color))
                sil_np.setShaderInput("u_thickness_px", H.edge_thickness)
                sil_np.setShaderInput("u_viewport_size", LVecBase2f(*self._viewport_size))
                sil_np.setLightOff(2)
                sil_np.setTwoSided(True)
                sil_np.setTransparency(TransparencyAttrib.MNone)
                sil_np.setDepthTest(True)
                sil_np.setDepthWrite(False)
                sil_np.setBin("fixed", 10)
                sil_np.setDepthOffset(1)
                sil_np.hide(PICK_CAMERA_MASK | OUTLINE_CAMERA_MASK)
                sil_np.show(MAIN_CAMERA_MASK)

        # Pass 3: optional hidden edges (disabled by default for view-facing-only HLR).
        if not H.show_hidden_edges or self._hlr_depth_texture is None:
            return
        hidden_node = edge_np.node().makeCopy()
        hidden_np = instance_np.attachNewNode(hidden_node)
        hidden_np.setTag("hlr", "on")
        hidden_np.setShader(Shader.make(Shader.SL_GLSL, EDGE_VERT, EDGE_HIDDEN_FRAG), 2)
        hidden_np.setShaderInput("u_color", Vec4(*H.hidden_edge_color))
        hidden_np.setShaderInput("u_thickness_px", H.hidden_edge_thickness)
        hidden_np.setShaderInput("u_viewport_size", LVecBase2f(*self._viewport_size))
        hidden_np.setShaderInput("u_scene_depth_tex", self._hlr_depth_texture)
        hidden_np.setShaderInput("u_depth_epsilon", float(H.hidden_depth_epsilon))
        hidden_np.setShaderInput("u_dash_px", float(H.hidden_dash_px))
        hidden_np.setShaderInput("u_gap_px", float(H.hidden_gap_px))
        hidden_np.setShaderInput("u_dash_phase_px", 0.0)
        hidden_np.setLightOff(2)
        hidden_np.setTwoSided(True)
        hidden_np.setTransparency(TransparencyAttrib.MNone)
        hidden_np.setDepthTest(False)
        hidden_np.setDepthWrite(False)
        hidden_np.setBin("fixed", 11)
        hidden_np.setDepthOffset(0)
        hidden_np.hide(PICK_CAMERA_MASK | OUTLINE_CAMERA_MASK)
        hidden_np.show(MAIN_CAMERA_MASK)

    def _build_edge_pick_geom(
        self,
        instance: ComponentInstance,
        instance_np: NodePath,
        polylines: list[list[Point3]],
    ) -> None:
        if self._pick_registry is None or not polylines:
            return
        reg = self._pick_registry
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
        pick_np.hide(MAIN_CAMERA_MASK | OUTLINE_CAMERA_MASK)

    def _build_vertex_pick_geom(self, instance: ComponentInstance, instance_np: NodePath) -> None:
        if self._pick_registry is None or not instance.part.brep.vertices:
            return
        reg = self._pick_registry
        brep_vert_positions = [bv.position for bv in instance.part.brep.vertices]
        n_verts = len(brep_vert_positions)
        vert_ids = reg.assign_vertices(instance.id, n_verts)
        vert_colors = [PickRegistry.id_to_color(vid) for vid in vert_ids]
        pick_geom = build_vertex_point_geom(brep_vert_positions, vert_colors)
        pick_np = instance_np.attachNewNode(pick_geom)
        pick_np.setLightOff()
        pick_np.setRenderModeThickness(16.0)
        pick_np.setDepthOffset(2)
        pick_np.setTag("pick", "overlay")
        pick_np.setShaderInput("u_is_pick_overlay", 3)
        pick_np.setShaderInput("u_point_size", 16.0)
        pick_np.show(PICK_CAMERA_MASK)
        pick_np.hide(MAIN_CAMERA_MASK | OUTLINE_CAMERA_MASK)

    def get_instance_np(self, instance_id: UUID) -> NodePath | None:
        return self._instance_nodes.get(instance_id)

    def update_visibility(self, instance_id: UUID, visible: bool) -> None:
        node = self._instance_nodes.get(instance_id)
        if node is None:
            return
        if visible:
            node.show()
            if self._view_mode == ViewMode.HLR:
                if self._isolated_ids is None or instance_id in self._isolated_ids:
                    self._apply_hlr_to_instance(node, True)
        else:
            node.hide()

    def get_visible_bounds(self) -> tuple[LPoint3, LPoint3] | None:
        """Bounds of currently visible geometry. In isolate mode, only visible instances; otherwise all."""
        all_min: list[float] = []
        all_max: list[float] = []
        visible_ids = self._isolated_ids
        for instance_id, np in self._instance_nodes.items():
            if visible_ids is not None and instance_id not in visible_ids:
                continue
            bounds = np.getTightBounds()
            if not bounds:
                continue
            lo, hi = bounds
            all_min.extend([lo.getX(), lo.getY(), lo.getZ()])
            all_max.extend([hi.getX(), hi.getY(), hi.getZ()])
        if not all_min:
            return None
        min_pt = LPoint3(min(all_min[0::3]), min(all_min[1::3]), min(all_min[2::3]))
        max_pt = LPoint3(max(all_max[0::3]), max(all_max[1::3]), max(all_max[2::3]))
        return (min_pt, max_pt)

    def get_bounds_for_instance_ids(
        self, instance_ids: set[UUID]
    ) -> tuple[LPoint3, LPoint3] | None:
        """Bounds of the given instances (for zoom-to-selection)."""
        all_min: list[float] = []
        all_max: list[float] = []
        for instance_id in instance_ids:
            np = self._instance_nodes.get(instance_id)
            if np is None:
                continue
            bounds = np.getTightBounds()
            if not bounds:
                continue
            lo, hi = bounds
            all_min.extend([lo.getX(), lo.getY(), lo.getZ()])
            all_max.extend([hi.getX(), hi.getY(), hi.getZ()])
        if not all_min:
            return None
        min_pt = LPoint3(min(all_min[0::3]), min(all_min[1::3]), min(all_min[2::3]))
        max_pt = LPoint3(max(all_max[0::3]), max(all_max[1::3]), max(all_max[2::3]))
        return (min_pt, max_pt)

    def set_user_transparency(self, instance_id: UUID, alpha: float | None) -> None:
        """Set or clear per-instance transparency (Make Transparent / Reset). Edges stay opaque."""
        if alpha is None:
            self._user_transparency.pop(instance_id, None)
        else:
            self._user_transparency[instance_id] = float(alpha)
        np = self._instance_nodes.get(instance_id)
        if np is None or np.getNumChildren() == 0:
            return
        mesh_np = np.getChild(0)
        if self._isolated_ids is not None:
            if instance_id not in self._isolated_ids:
                return
        if instance_id in self._ghosted_ids:
            return
        needs_transparency = self._instance_mesh_needs_transparency.get(instance_id, False)
        user_alpha = self._user_transparency.get(instance_id)
        mesh_np.setTransparency(
            TransparencyAttrib.MAlpha
            if (needs_transparency or user_alpha is not None)
            else TransparencyAttrib.MNone
        )
        mesh_np.setColorScale(
            1.0, 1.0, 1.0, user_alpha if user_alpha is not None else 1.0
        )
        mesh_np.setShaderInput(
            "u_user_alpha",
            float(user_alpha) if user_alpha is not None else 1.0,
        )
    def set_isolated_instances(self, visible_ids: set[UUID] | None) -> None:
        """Show only instances in *visible_ids*; hide the rest. None = clear isolate and show all."""
        self._isolated_ids = visible_ids
        self._hide_all_from_outline()
        if self._view_mode == ViewMode.HLR:
            self._apply_hlr_to_all()
            return
        H = self.config.highlight
        ghost_color = Vec4(*H.ghost_color)
        default_edge_color = Vec4(*self.config.edges.color)
        default_edge_thickness = float(self.config.edges.thickness)
        for instance_id, np in self._instance_nodes.items():
            if visible_ids is None:
                np.show(BOTH_CAMERA_MASK)
                if np.getNumChildren() == 0:
                    continue
                mesh_np = np.getChild(0)
                needs_transparency = self._instance_mesh_needs_transparency.get(instance_id, False)
                user_alpha = self._user_transparency.get(instance_id)
                mesh_np.setTransparency(
                    TransparencyAttrib.MAlpha
                    if (needs_transparency or user_alpha is not None)
                    else TransparencyAttrib.MNone
                )
                mesh_np.setDepthTest(True)
                mesh_np.setDepthWrite(True)
                mesh_np.setShaderInput("u_ghost_alpha", 1.0)
                mesh_np.setShaderInput("u_ghost_color", ghost_color.getXyz())
                mesh_np.setColorScale(
                    1.0, 1.0, 1.0, user_alpha if user_alpha is not None else 1.0
                )
                mesh_np.setShaderInput(
                    "u_user_alpha",
                    float(user_alpha) if user_alpha is not None else 1.0,
                )
                if np.getNumChildren() > 1:
                    edge_np = np.getChild(1)
                    edge_np.setShaderInput("u_color", default_edge_color)
                    edge_np.setShaderInput("u_thickness_px", default_edge_thickness)
                self._apply_view_mode_to_instance(np, True)
            else:
                visible = instance_id in visible_ids
                if visible:
                    np.show(BOTH_CAMERA_MASK)
                    if np.getNumChildren() == 0:
                        continue
                    mesh_np = np.getChild(0)
                    needs_transparency = self._instance_mesh_needs_transparency.get(
                        instance_id, False
                    )
                    user_alpha = self._user_transparency.get(instance_id)
                    mesh_np.setTransparency(
                        TransparencyAttrib.MAlpha
                        if (needs_transparency or user_alpha is not None)
                        else TransparencyAttrib.MNone
                    )
                    mesh_np.setDepthTest(True)
                    mesh_np.setDepthWrite(True)
                    mesh_np.setShaderInput("u_ghost_alpha", 1.0)
                    mesh_np.setShaderInput("u_ghost_color", ghost_color.getXyz())
                    mesh_np.setColorScale(
                        1.0, 1.0, 1.0, user_alpha if user_alpha is not None else 1.0
                    )
                    mesh_np.setShaderInput(
                        "u_user_alpha",
                        float(user_alpha) if user_alpha is not None else 1.0,
                    )
                    if np.getNumChildren() > 1:
                        edge_np = np.getChild(1)
                        edge_np.setShaderInput("u_color", default_edge_color)
                        edge_np.setShaderInput("u_thickness_px", default_edge_thickness)
                    self._apply_view_mode_to_instance(np, True)
                else:
                    np.hide(BOTH_CAMERA_MASK)

    def set_inspection_mode(self, mode: InspectionMode, active_id: UUID | None) -> None:
        """Set inspection mode and active instance; re-apply non-isolated rendering."""
        self._inspection_mode = mode
        self._active_node_id = active_id
        if self._isolated_ids is not None:
            return
        self.set_ghosted_instances(self._ghosted_ids)

    def _hide_all_from_outline(self) -> None:
        for np in self._instance_nodes.values():
            np.hide(OUTLINE_CAMERA_MASK)

    def set_ghosted_instances(self, ghosted_ids: set[UUID]) -> None:
        if self._view_mode == ViewMode.HLR:
            self._hide_all_from_outline()
            self._apply_hlr_to_all()
            return
        if self._isolated_ids is not None:
            self._hide_all_from_outline()
            return
        if self._inspection_mode == InspectionMode.ON and self._active_node_id is not None:
            self._hide_all_from_outline()
            alpha = float(self.config.highlight.inspection_alpha)
            default_edge_color = Vec4(*self.config.edges.color)
            default_edge_thickness = float(self.config.edges.thickness)
            for instance_id, np in self._instance_nodes.items():
                if np.getNumChildren() == 0:
                    continue
                mesh_np = np.getChild(0)
                if instance_id == self._active_node_id:
                    np.show(BOTH_CAMERA_MASK)
                    mesh_np.setTransparency(TransparencyAttrib.MAlpha)
                    mesh_np.setDepthTest(True)
                    mesh_np.setDepthWrite(False)
                    mesh_np.setShaderInput("u_ghost_alpha", 1.0)
                    mesh_np.setShaderInput("u_ghost_color", Vec4(0.48, 0.48, 0.5, 1.0).getXyz())
                    mesh_np.setColorScale(1.0, 1.0, 1.0, alpha)
                    mesh_np.setShaderInput("u_user_alpha", alpha)
                else:
                    np.show(BOTH_CAMERA_MASK)
                    mesh_np.setTransparency(TransparencyAttrib.MNone)
                    mesh_np.setDepthTest(True)
                    mesh_np.setDepthWrite(True)
                    mesh_np.setShaderInput("u_ghost_alpha", 1.0)
                    mesh_np.setShaderInput("u_ghost_color", Vec4(0.48, 0.48, 0.5, 1.0).getXyz())
                    mesh_np.setColorScale(1.0, 1.0, 1.0, 1.0)
                    mesh_np.setShaderInput("u_user_alpha", 1.0)
                if np.getNumChildren() > 1:
                    edge_np = np.getChild(1)
                    edge_np.setShaderInput("u_color", default_edge_color)
                    edge_np.setShaderInput("u_thickness_px", default_edge_thickness)
                self._apply_view_mode_to_instance(np, True, edge_visible_from_state=True)
            self._ghosted_ids = ghosted_ids
            self._apply_pick_visibility()
            return
        self._ghosted_ids = ghosted_ids
        H = self.config.highlight
        ghost_alpha = float(H.ghost_alpha)
        ghost_color = Vec4(*H.ghost_color)
        ghost_edge_color = Vec4(*H.ghost_edge_color)
        ghost_edge_thickness = float(H.ghost_edge_thickness)
        default_edge_color = Vec4(*self.config.edges.color)
        default_edge_thickness = float(self.config.edges.thickness)
        wireframe_sel_color = Vec4(*H.wireframe_selection_edge_color)
        is_wireframe = self._view_mode == ViewMode.WIREFRAME
        for instance_id, np in self._instance_nodes.items():
            if np.getNumChildren() == 0:
                continue
            mesh_np = np.getChild(0)
            is_ghosted = instance_id in ghosted_ids
            if is_ghosted:
                np.show(PICK_CAMERA_MASK)
                np.hide(OUTLINE_CAMERA_MASK)
                mesh_np.setTransparency(TransparencyAttrib.MAlpha)
                mesh_np.setDepthTest(True)
                mesh_np.setDepthWrite(False)
                mesh_np.setShaderInput("u_ghost_alpha", ghost_alpha)
                mesh_np.setShaderInput("u_ghost_color", ghost_color.getXyz())
            else:
                np.show(PICK_CAMERA_MASK)
                if ghosted_ids:
                    np.show(OUTLINE_CAMERA_MASK)
                else:
                    np.hide(OUTLINE_CAMERA_MASK)
                needs_transparency = self._instance_mesh_needs_transparency.get(
                    instance_id, False
                )
                user_alpha = self._user_transparency.get(instance_id)
                mesh_np.setTransparency(
                    TransparencyAttrib.MAlpha
                    if (needs_transparency or user_alpha is not None)
                    else TransparencyAttrib.MNone
                )
                mesh_np.setDepthTest(True)
                mesh_np.setDepthWrite(True)
                mesh_np.setShaderInput("u_ghost_alpha", 1.0)
                mesh_np.setShaderInput("u_ghost_color", ghost_color.getXyz())
                mesh_np.setColorScale(
                    1.0, 1.0, 1.0, user_alpha if user_alpha is not None else 1.0
                )
                mesh_np.setShaderInput(
                    "u_user_alpha",
                    float(user_alpha) if user_alpha is not None else 1.0,
                )
            if np.getNumChildren() > 1:
                edge_np = np.getChild(1)
                if is_ghosted:
                    edge_np.setShaderInput("u_color", ghost_edge_color)
                    edge_np.setShaderInput("u_thickness_px", ghost_edge_thickness)
                    edge_visible = H.ghost_edges
                else:
                    active_color = wireframe_sel_color if (is_wireframe and ghosted_ids) else default_edge_color
                    edge_np.setShaderInput("u_color", active_color)
                    edge_np.setShaderInput("u_thickness_px", default_edge_thickness)
                    edge_visible = True
                self._apply_view_mode_to_instance(
                    np, True, edge_visible_from_state=edge_visible,
                )
            else:
                self._apply_view_mode_to_instance(np, True)
        self._apply_pick_visibility()

    def set_ghosted_pickable(self, pickable: bool) -> None:
        """Show or hide ghosted instances from the pick camera.

        When False, topology picks (face/edge/vertex) hit only the active instance.
        Call with True to restore before INSTANCE pick.
        """
        self._ghosted_pickable = pickable
        self._apply_pick_visibility()

    def set_occlusion_hidden(self, instance_ids: set[UUID]) -> None:
        """Temporarily hide instances from pick for multi-pass occlusion picking.

        Used to find all overlapping instances: pick frontmost, hide it, pick again.
        """
        self._occlusion_hidden = instance_ids
        self._apply_pick_visibility()

    def _apply_pick_visibility(self) -> None:
        """Apply pick camera visibility from ghosted_pickable and occlusion_hidden."""
        for instance_id, np in self._instance_nodes.items():
            if instance_id in self._occlusion_hidden:
                np.hide(PICK_CAMERA_MASK)
            elif instance_id in self._ghosted_ids and not self._ghosted_pickable:
                np.hide(PICK_CAMERA_MASK)
            else:
                np.show(PICK_CAMERA_MASK)

    def set_pick_registry(self, registry: PickRegistry | None) -> None:
        self._pick_registry = registry

    def get_view_mode(self) -> ViewMode:
        return self._view_mode

    def set_view_mode(self, mode: ViewMode) -> None:
        """Set display mode (shaded / shaded+edges / wireframe / HLR). Re-applies visibility."""
        self._view_mode = mode
        if mode == ViewMode.HLR:
            self._isolated_ids = None
            self._ghosted_ids = set()
            self._inspection_mode = InspectionMode.OFF
            self._active_node_id = None
            self._apply_hlr_to_all()
        elif self._isolated_ids is not None:
            self.set_isolated_instances(self._isolated_ids)
        else:
            self.set_ghosted_instances(self._ghosted_ids)

    def get_boundary_polylines(self, part: PartDefinition) -> list[list[Point3]]:
        if part.id not in self._part_geom_cache:
            self._get_or_build_part_geometry(part)
        return self._part_geom_cache[part.id][2]

    def get_boundary_to_brep_map(self, part: PartDefinition) -> list[int | None]:
        if part.id not in self._part_geom_cache:
            self._get_or_build_part_geometry(part)
        return self._part_geom_cache[part.id][3]

    def set_viewport_size(self, width: float, height: float) -> None:
        self._viewport_size = (width, height)
        size = LVecBase2f(width, height)
        for np in self._instance_nodes.values():
            if np.getNumChildren() > 1:
                np.getChild(1).setShaderInput("u_viewport_size", size)
            for i in range(np.getNumChildren()):
                child = np.getChild(i)
                if child.getTag("hlr") == "on":
                    child.setShaderInput("u_viewport_size", size)

    def apply_material_pbr(self, instance_id: UUID, material: Material | None) -> None:
        """Set PBR shader uniforms for *instance_id* from *material*.

        Pass ``None`` to reset to defaults (vertex colour, metallic=0, roughness=0.5).
        """
        np = self._instance_nodes.get(instance_id)
        if np is None or np.getNumChildren() == 0:
            return
        mesh_np = np.getChild(0)
        if material is None:
            mesh_np.setShaderInput("u_metallic", 0.0)
            mesh_np.setShaderInput("u_roughness", 0.5)
            mesh_np.setShaderInput("u_base_color_override", Vec3(0, 0, 0))
            mesh_np.setShaderInput("u_use_base_color_override", 0.0)
        else:
            mesh_np.setShaderInput("u_metallic", float(material.metallic))
            mesh_np.setShaderInput("u_roughness", float(material.roughness))
            if material.color is not None:
                mesh_np.setShaderInput(
                    "u_base_color_override",
                    Vec3(material.color[0], material.color[1], material.color[2]),
                )
                mesh_np.setShaderInput("u_use_base_color_override", 1.0)
            else:
                mesh_np.setShaderInput("u_base_color_override", Vec3(0, 0, 0))
                mesh_np.setShaderInput("u_use_base_color_override", 0.0)

    def render_assembly(self, assembly: Assembly, parent_np: NodePath, depth: int = 0) -> None:
        for i, node in enumerate(assembly.nodes):
            if isinstance(node, ComponentInstance):
                self._render_instance(node, parent_np, depth * 1000 + i)
            else:
                sub_np = parent_np.attachNewNode(f"subassembly_{depth}_{i}")
                self.render_assembly(node, sub_np, depth + 1)
