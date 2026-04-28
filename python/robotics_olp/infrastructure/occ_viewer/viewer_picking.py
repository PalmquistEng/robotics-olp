"""AIS picking, focused-instance topology maps, and selection overlay cleanup."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any
from uuid import UUID

if TYPE_CHECKING:
    from OCC.Core.AIS import AIS_Shape

    from robotics_olp.domain.model.assembly import ComponentInstance

from OCC.Core.StdSelect import StdSelect_BRepOwner
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.infrastructure.occ_viewer.shape_display import (
    build_shape_index_map,
    edge_geometry_for_pick,
)
from robotics_olp.infrastructure.occ_viewer.viewer_constants import (
    AIS_SEL_EDGE,
    AIS_SEL_FACE,
    AIS_SEL_SHAPE,
    AIS_SEL_VERTEX,
    TOPABS_TO_PICK_MODE,
    TopologyResolutionRank,
    topology_pick_key,
    topology_resolution_rank,
)


class OccViewerPickingMixin:
    """Pick helpers, focus mode, and topology index maps."""

    def _iter_pickable_uid_ais(self) -> Iterator[tuple[UUID, "AIS_Shape"]]:
        """Yield ``(uid, ais)`` for every AIS the picker may resolve to.

        Iterates the assembly-instance registry first, then the
        section-cap registry — this ordering matters because AIS
        ``IsSameSelectable`` checks return on first match, and we
        want a stray cap UUID never to shadow a real instance.
        """
        for uid, ais in self._uuid_to_ais.items():
            yield uid, ais
        cap_ais_map = getattr(self, "_section_cap_uuid_to_ais", None)
        if cap_ais_map:
            for uid, ais in cap_ais_map.items():
                yield uid, ais

    def _find_pickable_instance(self, uid: UUID) -> "ComponentInstance | None":
        """Look up *uid* in either the instance registry or the cap registry."""
        ci = self._uuid_to_instance.get(uid)
        if ci is not None:
            return ci
        cap_inst_map = getattr(self, "_section_cap_uuid_to_instance", None)
        if cap_inst_map:
            return cap_inst_map.get(uid)
        return None

    def _unfocused_subshape_hover_picking(self) -> bool:
        """True when AIS exposes BRep (measurement mode or browse-mode topology hover)."""
        return bool(self._global_topology_picking or self._topology_hover_subshape_activation)

    def _apply_default_ais_selection_modes_to_all(self) -> None:
        """Whole-shape picking plus optional face/edge/vertex for unfocused topology hover."""
        if self._global_topology_picking:
            return
        if self._focused_uid is not None:
            return
        ctx = self._viewport.context
        want_topo = self._topology_hover_subshape_activation
        for _uid, ais in self._uuid_to_ais.items():
            try:
                ctx.Deactivate(ais)
            except (TypeError, RuntimeError):
                pass
            try:
                ctx.Activate(ais, AIS_SEL_SHAPE)
            except (TypeError, RuntimeError):
                pass
            if want_topo:
                for mode in (AIS_SEL_FACE, AIS_SEL_EDGE, AIS_SEL_VERTEX):
                    try:
                        ctx.Activate(ais, mode)
                    except (TypeError, RuntimeError):
                        pass
        self._apply_pick_pixel_tolerance(topology=want_topo)
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def set_topology_hover_subshape_activation(self, active: bool) -> None:
        """Enable BRep-level AIS detection for face/edge hover when no instance is focused."""
        self._topology_hover_subshape_activation = bool(active)
        if self._global_topology_picking or self._focused_uid is not None:
            return
        self._apply_default_ais_selection_modes_to_all()

    def _find_detected_uuid(self) -> UUID | None:
        """Identify which stored AIS object is currently detected by the context."""
        ctx = self._viewport.context
        if not ctx.HasDetected():
            return None
        ctx.InitDetected()
        while ctx.MoreDetected():
            owner = ctx.DetectedCurrentOwner()
            if owner is not None and owner.HasSelectable():
                for uid, ais in self._iter_pickable_uid_ais():
                    if owner.IsSameSelectable(ais):
                        return uid
            ctx.NextDetected()
        return None

    def pick(self, x: int, y: int, mode: PickMode) -> PickResult | None:
        if self._focused_uid is not None:
            return self._resolve_detected_subshape()
        uid = self._find_detected_uuid()
        if uid is not None:
            return PickResult(mode=mode, instance_id=uid)
        return None

    def pick_topology_priority(self) -> PickResult | None:
        if self._focused_uid is not None:
            return self._resolve_detected_subshape()
        if self._unfocused_subshape_hover_picking():
            hits = self._collect_global_topology_hits()
            return self._choose_pick_from_ordered_hits(hits)
        return self.pick(0, 0, PickMode.INSTANCE)

    def pick_hover_topology(self, face_result: PickResult | None = None) -> PickResult | None:
        if self._focused_uid is not None:
            return self._resolve_detected_subshape() or face_result
        if self._unfocused_subshape_hover_picking():
            hits = self._collect_global_topology_hits()
            if hits:
                return self._choose_pick_from_ordered_hits(hits)
            return face_result
        uid = self._find_detected_uuid()
        if uid is not None:
            return PickResult(mode=PickMode.INSTANCE, instance_id=uid)
        return face_result

    def pick_all(self, x: int, y: int, **kwargs: Any) -> list[PickResult]:
        if self._focused_uid is not None:
            return self._collect_resolved_detection_hits()
        if self._unfocused_subshape_hover_picking():
            return self._collect_global_topology_hits()
        result = self.pick(x, y, PickMode.INSTANCE)
        return [result] if result is not None else []

    def set_focused_instance(self, uid: UUID | None) -> None:
        """Focus an instance for sub-shape picking, or unfocus (None)."""
        if self._global_topology_picking:
            self.set_measurement_topology_picking(False)
        if uid == self._focused_uid:
            return
        self._unfocus_instance()
        if uid is None:
            self._update_scene_coordinate_axes()
            return
        ais = self._uuid_to_ais.get(uid)
        ci = self._uuid_to_instance.get(uid)
        if ais is None or ci is None or ci.part.occ_shape is None:
            return
        ctx = self._viewport.context
        shape = ci.part.occ_shape

        ctx.Deactivate(ais)
        for mode in (AIS_SEL_FACE, AIS_SEL_EDGE, AIS_SEL_VERTEX):
            ctx.Activate(ais, mode)

        self._focused_uid = uid
        self._face_map = build_shape_index_map(shape, TopAbs_FACE)
        self._edge_map = build_shape_index_map(shape, TopAbs_EDGE)
        self._vertex_map = build_shape_index_map(shape, TopAbs_VERTEX)
        self._apply_pick_pixel_tolerance(topology=True)
        self._update_scene_coordinate_axes()

    def _unfocus_instance(self) -> None:
        """Clear focused-instance maps and restore default AIS selection modes."""
        self._clear_selection_overlay()
        self._focused_uid = None
        self._face_map = None
        self._edge_map = None
        self._vertex_map = None
        if self._global_topology_picking:
            self._apply_pick_pixel_tolerance(topology=True)
            return
        self._apply_default_ais_selection_modes_to_all()

    def set_measurement_topology_picking(self, active: bool) -> None:
        """Activate face/edge/vertex AIS selection on every instance (measurement; no single focus)."""
        if active == self._global_topology_picking:
            return
        ctx = self._viewport.context
        if active:
            self._global_topology_picking = True
            self._measurement_shape_index_maps.clear()
            self._unfocus_instance()
            for _uid, ais in self._uuid_to_ais.items():
                ctx.Deactivate(ais)
                for mode in (AIS_SEL_FACE, AIS_SEL_EDGE, AIS_SEL_VERTEX):
                    ctx.Activate(ais, mode)
            self._apply_pick_pixel_tolerance(topology=True)
        else:
            self._global_topology_picking = False
            self._measurement_shape_index_maps.clear()
            self._apply_default_ais_selection_modes_to_all()
        # Section caps live in a parallel registry but share the
        # measurement-mode selection lifecycle: enable when topology
        # picking is on, disable otherwise so they stay invisible to
        # browse-mode picks.
        refresh = getattr(self, "_refresh_cap_topology_activation", None)
        if refresh is not None:
            try:
                refresh(topology=active)
            except (TypeError, RuntimeError, AttributeError):
                pass
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    @staticmethod
    def _edge_belongs_to_face(face: Any, edge: Any) -> bool:
        exp = TopExp_Explorer(face, TopAbs_EDGE)
        while exp.More():
            if topods.Edge(exp.Current()).IsSame(edge):
                return True
            exp.Next()
        return False

    @staticmethod
    def _vertex_belongs_to_face(face: Any, vertex: Any) -> bool:
        exp = TopExp_Explorer(face, TopAbs_VERTEX)
        while exp.More():
            if topods.Vertex(exp.Current()).IsSame(vertex):
                return True
            exp.Next()
        return False

    @staticmethod
    def _vertex_belongs_to_edge(edge: Any, vertex: Any) -> bool:
        exp = TopExp_Explorer(edge, TopAbs_VERTEX)
        while exp.More():
            if topods.Vertex(exp.Current()).IsSame(vertex):
                return True
            exp.Next()
        return False

    def _resolved_pick_from_owner(self, owner: Any) -> PickResult | None:
        """Resolve one AIS detection owner to a ``PickResult`` (focused topology or instance)."""
        if owner is None:
            return None
        brep_owner = StdSelect_BRepOwner.DownCast(owner)
        if brep_owner is not None and brep_owner.HasShape():
            sub_shape = brep_owner.Shape()
            shape_type = sub_shape.ShapeType()
            pick_mode = TOPABS_TO_PICK_MODE.get(shape_type)
            if pick_mode is not None and self._focused_uid is not None:
                index = self._find_subshape_index(sub_shape, shape_type)
                if index is not None:
                    kw: dict[str, int] = {}
                    if pick_mode == PickMode.FACE:
                        kw["face_index"] = index
                    elif pick_mode == PickMode.EDGE:
                        kw["edge_index"] = index
                    elif pick_mode == PickMode.VERTEX:
                        kw["vertex_index"] = index
                    edge_curve_type: str | None = None
                    edge_length_mm: float | None = None
                    if pick_mode == PickMode.EDGE:
                        ci = self._find_pickable_instance(self._focused_uid)
                        if ci is not None:
                            edge_curve_type, edge_length_mm = edge_geometry_for_pick(
                                ci.part, index,
                            )
                    return PickResult(
                        mode=pick_mode,
                        instance_id=self._focused_uid,
                        edge_curve_type=edge_curve_type,
                        edge_length_mm=edge_length_mm,
                        **kw,
                    )
        if owner.HasSelectable():
            for uid, ais in self._iter_pickable_uid_ais():
                if owner.IsSameSelectable(ais):
                    return PickResult(mode=PickMode.INSTANCE, instance_id=uid)
        return None

    def _measurement_maps_tuple_for_instance(self, uid: UUID) -> tuple[Any, Any, Any] | None:
        cached = self._measurement_shape_index_maps.get(uid)
        if cached is not None:
            return cached
        ci = self._find_pickable_instance(uid)
        if ci is None or ci.part.occ_shape is None:
            return None
        sh = ci.part.occ_shape
        trip = (
            build_shape_index_map(sh, TopAbs_FACE),
            build_shape_index_map(sh, TopAbs_EDGE),
            build_shape_index_map(sh, TopAbs_VERTEX),
        )
        self._measurement_shape_index_maps[uid] = trip
        return trip

    @staticmethod
    def _find_subshape_index_in_maps(
        sub_shape: Any,
        shape_type: int,
        face_m: Any,
        edge_m: Any,
        vert_m: Any,
    ) -> int | None:
        map_ = {
            TopAbs_FACE: face_m,
            TopAbs_EDGE: edge_m,
            TopAbs_VERTEX: vert_m,
        }.get(shape_type)
        if map_ is None:
            return None
        idx = map_.FindIndex(sub_shape)
        if idx < 1:
            return None
        return idx - 1

    def _resolve_global_topology_owner(self, owner: Any) -> PickResult | None:
        if owner is None:
            return None
        brep_owner = StdSelect_BRepOwner.DownCast(owner)
        if brep_owner is not None and brep_owner.HasShape():
            sub_shape = brep_owner.Shape()
            shape_type = sub_shape.ShapeType()
            pick_mode = TOPABS_TO_PICK_MODE.get(shape_type)
            if pick_mode is None:
                return None
            uid: UUID | None = None
            if owner.HasSelectable():
                for u, ais in self._iter_pickable_uid_ais():
                    if owner.IsSameSelectable(ais):
                        uid = u
                        break
            if uid is None:
                return None
            maps = self._measurement_maps_tuple_for_instance(uid)
            if maps is None:
                return None
            face_m, edge_m, vert_m = maps
            index = self._find_subshape_index_in_maps(sub_shape, shape_type, face_m, edge_m, vert_m)
            if index is None:
                return None
            kw: dict[str, int] = {}
            if pick_mode == PickMode.FACE:
                kw["face_index"] = index
            elif pick_mode == PickMode.EDGE:
                kw["edge_index"] = index
            else:
                kw["vertex_index"] = index
            edge_curve_type: str | None = None
            edge_length_mm: float | None = None
            if pick_mode == PickMode.EDGE:
                ci = self._find_pickable_instance(uid)
                if ci is not None:
                    edge_curve_type, edge_length_mm = edge_geometry_for_pick(ci.part, index)
            return PickResult(
                mode=pick_mode,
                instance_id=uid,
                edge_curve_type=edge_curve_type,
                edge_length_mm=edge_length_mm,
                **kw,
            )
        if owner.HasSelectable():
            for u, ais in self._uuid_to_ais.items():
                if owner.IsSameSelectable(ais):
                    return PickResult(mode=PickMode.INSTANCE, instance_id=u)
        return None

    def _collect_global_topology_hits(self) -> list[PickResult]:
        ctx = self._viewport.context
        if not ctx.HasDetected():
            return []
        hits: list[PickResult] = []
        ctx.InitDetected()
        while ctx.MoreDetected():
            pr = self._resolve_global_topology_owner(ctx.DetectedCurrentOwner())
            if pr is not None:
                hits.append(pr)
            ctx.NextDetected()
        return hits

    def _collect_resolved_detection_hits(self) -> list[PickResult]:
        """All resolved picks in AIS ``InitDetected`` / ``MoreDetected`` order (focused instance)."""
        ctx = self._viewport.context
        if not ctx.HasDetected():
            return []
        hits: list[PickResult] = []
        ctx.InitDetected()
        while ctx.MoreDetected():
            pr = self._resolved_pick_from_owner(ctx.DetectedCurrentOwner())
            if pr is not None:
                hits.append(pr)
            ctx.NextDetected()
        return hits

    def _choose_pick_from_ordered_hits(self, hits: list[PickResult]) -> PickResult | None:
        """Hover/click choice from the full AIS hit list (``InitDetected`` / ``MoreDetected`` order).

        Vertex / POI first: return as-is. Edge first: first later vertex on that edge (same
        instance) wins in list order, else the edge. Not a face (e.g. instance): return first.
        Face first: first later vertex or edge on that face (same instance) in list order,
        else the face.
        """
        if not hits:
            return None
        first = hits[0]
        if topology_resolution_rank(first.mode) == TopologyResolutionRank.VERTEX:
            return first
        if first.mode == PickMode.EDGE:
            if len(hits) == 1:
                return first
            edge_shape = self._get_subshape_from_result(first)
            if edge_shape is None:
                return first
            for h in hits[1:]:
                if h.instance_id != first.instance_id:
                    continue
                if h.mode != PickMode.VERTEX:
                    continue
                sub = self._get_subshape_from_result(h)
                if sub is not None and self._vertex_belongs_to_edge(edge_shape, sub):
                    return h
            return first
        if first.mode != PickMode.FACE:
            return first
        if len(hits) == 1:
            return first
        face_shape = self._get_subshape_from_result(first)
        if face_shape is None:
            return first
        for h in hits[1:]:
            if h.instance_id != first.instance_id:
                continue
            if h.mode == PickMode.VERTEX:
                sub = self._get_subshape_from_result(h)
                if sub is not None and self._vertex_belongs_to_face(face_shape, sub):
                    return h
            elif h.mode == PickMode.EDGE:
                sub = self._get_subshape_from_result(h)
                if sub is not None and self._edge_belongs_to_face(face_shape, sub):
                    return h
        return first

    def _resolve_detected_subshape(self) -> PickResult | None:
        """Resolve AIS detection to one sub-shape using ordered hits and face adjacency."""
        hits = self._collect_resolved_detection_hits()
        if not hits:
            return None
        return self._choose_pick_from_ordered_hits(hits)

    def _topology_hover_redundant_with_selection(self, hover: PickResult) -> bool:
        """True only when hover is the same entity as the topology selection (CAD-style).

        Edges and vertices on a selected face may still show hover (accent) over derived
        selection styling; only the exact selected face/edge/vertex is suppressed.
        """
        sel = self._selection_topology_pick
        if sel is None or self._focused_uid is None:
            return False
        if hover.instance_id != sel.instance_id or hover.instance_id != self._focused_uid:
            return False

        if topology_pick_key(hover) == topology_pick_key(sel):
            return True

        if sel.mode == PickMode.FACE and hover.mode == PickMode.FACE:
            sf = self._get_subshape_from_result(sel)
            hf = self._get_subshape_from_result(hover)
            if sf is not None and hf is not None and sf.IsSame(hf):
                return True
        if sel.mode == PickMode.EDGE and hover.mode == PickMode.EDGE:
            se = self._get_subshape_from_result(sel)
            he = self._get_subshape_from_result(hover)
            if se is not None and he is not None and se.IsSame(he):
                return True
        if sel.mode == PickMode.VERTEX and hover.mode == PickMode.VERTEX:
            sv = self._get_subshape_from_result(sel)
            hv = self._get_subshape_from_result(hover)
            if sv is not None and hv is not None and sv.IsSame(hv):
                return True

        return False

    def _find_subshape_index(self, sub_shape: Any, shape_type: int) -> int | None:
        """Find the 0-based domain index of a sub-shape in the focused-instance maps."""
        if self._face_map is None or self._edge_map is None or self._vertex_map is None:
            return None
        return self._find_subshape_index_in_maps(
            sub_shape, shape_type, self._face_map, self._edge_map, self._vertex_map,
        )

    def _indexed_maps_for_pick_result(self, result: PickResult) -> tuple[Any, Any, Any] | None:
        if self._focused_uid is not None and result.instance_id == self._focused_uid:
            if self._face_map is None or self._edge_map is None or self._vertex_map is None:
                return None
            return self._face_map, self._edge_map, self._vertex_map
        if self._global_topology_picking or (
            result.face_index is not None
            or result.edge_index is not None
            or result.vertex_index is not None
        ):
            return self._measurement_maps_tuple_for_instance(result.instance_id)
        return None

    def _get_subshape_from_result(self, result: PickResult) -> Any | None:
        """Look up the TopoDS sub-shape from a PickResult's index."""
        maps = self._indexed_maps_for_pick_result(result)
        if maps is None:
            return None
        face_m, edge_m, vert_m = maps
        if result.mode == PickMode.FACE and result.face_index is not None:
            if face_m and 0 <= result.face_index < face_m.Size():
                return face_m.FindKey(result.face_index + 1)
        if result.mode == PickMode.EDGE and result.edge_index is not None:
            if edge_m and 0 <= result.edge_index < edge_m.Size():
                return edge_m.FindKey(result.edge_index + 1)
        if result.mode == PickMode.VERTEX and result.vertex_index is not None:
            if vert_m and 0 <= result.vertex_index < vert_m.Size():
                return vert_m.FindKey(result.vertex_index + 1)
        return None

    def _subshape_from_pick_result_unfocused(self, result: PickResult) -> Any | None:
        """TopoDS sub-shape for picks when no instance focus (measurement global topology)."""
        return self._get_subshape_from_result(result)

    def _clear_selection_overlay(self) -> None:
        """Remove the current sub-shape selection overlay from the scene."""
        ctx = self._viewport.context
        for ais in (
            getattr(self, "_selection_face_boundary_overlay", None),
            getattr(self, "_selection_vertex_ring_overlay", None),
            self._selection_overlay,
        ):
            if ais is None:
                continue
            try:
                ais.SetTransformPersistence(None)
            except Exception:
                pass
            try:
                ctx.Remove(ais, False)
            except Exception:
                pass
        self._selection_overlay = None
        self._selection_vertex_ring_overlay = None
        self._selection_face_boundary_overlay = None
        self._selection_vertex_tune = None
        self._selection_topology_key = None
        self._selection_topology_pick = None
