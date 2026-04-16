"""AIS picking, focused-instance topology maps, and selection overlay cleanup."""

from __future__ import annotations

from typing import Any
from uuid import UUID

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
    TOPOLOGY_FACE_ADJACENT_PREFERENCE,
    TopologyResolutionRank,
    topology_pick_key,
    topology_resolution_rank,
)


class OccViewerPickingMixin:
    """Pick helpers, focus mode, and topology index maps."""

    def _find_detected_uuid(self) -> UUID | None:
        """Identify which stored AIS object is currently detected by the context."""
        ctx = self._viewport.context
        if not ctx.HasDetected():
            return None
        ctx.InitDetected()
        while ctx.MoreDetected():
            owner = ctx.DetectedCurrentOwner()
            if owner is not None and owner.HasSelectable():
                for uid, ais in self._uuid_to_ais.items():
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

    def pick_topology_priority(self, x: int, y: int, cancelled: Any = None) -> PickResult | None:
        if self._focused_uid is not None:
            return self._resolve_detected_subshape()
        return self.pick(x, y, PickMode.INSTANCE)

    def pick_hover_topology(
        self,
        x: int,
        y: int,
        face_result: PickResult | None = None,
        cancelled: Any = None,
    ) -> PickResult | None:
        if self._focused_uid is not None:
            return self._resolve_detected_subshape() or face_result
        uid = self._find_detected_uuid()
        if uid is not None:
            return PickResult(mode=PickMode.INSTANCE, instance_id=uid)
        return face_result

    def pick_all(self, x: int, y: int, **kwargs: Any) -> list[PickResult]:
        if self._focused_uid is not None:
            return self._collect_resolved_detection_hits()
        result = self.pick(x, y, PickMode.INSTANCE)
        return [result] if result is not None else []

    def set_focused_instance(self, uid: UUID | None) -> None:
        """Focus an instance for sub-shape picking, or unfocus (None)."""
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
        """Restore whole-shape selection mode on the previously focused instance."""
        self._clear_selection_overlay()
        if self._focused_uid is not None:
            ais = self._uuid_to_ais.get(self._focused_uid)
            if ais is not None:
                ctx = self._viewport.context
                ctx.Deactivate(ais)
                ctx.Activate(ais, AIS_SEL_SHAPE)
        self._focused_uid = None
        self._face_map = None
        self._edge_map = None
        self._vertex_map = None
        self._apply_pick_pixel_tolerance(topology=False)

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
                        ci = self._uuid_to_instance.get(self._focused_uid)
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
            for uid, ais in self._uuid_to_ais.items():
                if owner.IsSameSelectable(ais):
                    return PickResult(mode=PickMode.INSTANCE, instance_id=uid)
        return None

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
        """Hover/click choice from full hit list (AIS order).

        Uses :class:`TopologyResolutionRank`: vertex/edge win immediately when first; when
        the first hit is a face, scan later hits in AIS order for each mode in
        ``TOPOLOGY_FACE_ADJACENT_PREFERENCE`` (vertex, then edge) bound to that face;
        otherwise keep the face. Any other first hit is returned as-is.
        """
        if not hits:
            return None
        first = hits[0]
        if topology_resolution_rank(first.mode) >= TopologyResolutionRank.EDGE:
            return first
        if first.mode != PickMode.FACE:
            return first
        if len(hits) == 1:
            return first
        face_shape = self._get_subshape_from_result(first)
        if face_shape is None:
            return first
        for tier in TOPOLOGY_FACE_ADJACENT_PREFERENCE:
            for h in hits[1:]:
                if h.instance_id != first.instance_id or h.mode != tier:
                    continue
                sub = self._get_subshape_from_result(h)
                if sub is None:
                    continue
                if tier == PickMode.VERTEX and self._vertex_belongs_to_face(face_shape, sub):
                    return h
                if tier == PickMode.EDGE and self._edge_belongs_to_face(face_shape, sub):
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

        Edges and vertices on a selected face may still show hover (yellow) over derived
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
        """Find the 0-based domain index of a sub-shape in the indexed map."""
        map_ = {
            TopAbs_FACE: self._face_map,
            TopAbs_EDGE: self._edge_map,
            TopAbs_VERTEX: self._vertex_map,
        }.get(shape_type)
        if map_ is None:
            return None
        idx = map_.FindIndex(sub_shape)
        if idx < 1:
            return None
        return idx - 1

    def _get_subshape_from_result(self, result: PickResult) -> Any | None:
        """Look up the TopoDS sub-shape from a PickResult's index."""
        if result.mode == PickMode.FACE and result.face_index is not None:
            if self._face_map and 0 <= result.face_index < self._face_map.Size():
                return self._face_map.FindKey(result.face_index + 1)
        elif result.mode == PickMode.EDGE and result.edge_index is not None:
            if self._edge_map and 0 <= result.edge_index < self._edge_map.Size():
                return self._edge_map.FindKey(result.edge_index + 1)
        elif result.mode == PickMode.VERTEX and result.vertex_index is not None:
            if self._vertex_map and 0 <= result.vertex_index < self._vertex_map.Size():
                return self._vertex_map.FindKey(result.vertex_index + 1)
        return None

    def _clear_selection_overlay(self) -> None:
        """Remove the current sub-shape selection overlay from the scene."""
        if self._selection_overlay is not None:
            try:
                self._selection_overlay.SetTransformPersistence(None)
            except Exception:
                pass
            try:
                self._viewport.context.Remove(self._selection_overlay, False)
            except Exception:
                pass
            self._selection_overlay = None
        self._selection_vertex_tune = None
        self._selection_topology_key = None
        self._selection_topology_pick = None
