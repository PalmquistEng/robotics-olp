"""AIS picking, focused-instance topology maps, and selection overlay cleanup."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from OCC.Core.StdSelect import StdSelect_BRepOwner
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
from OCC.Core.TopExp import TopExp_Explorer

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
    topology_pick_key,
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
            result = self._resolve_detected_subshape()
            return [result] if result is not None else []
        result = self.pick(x, y, PickMode.INSTANCE)
        return [result] if result is not None else []

    def set_focused_instance(self, uid: UUID | None) -> None:
        """Focus an instance for sub-shape picking, or unfocus (None)."""
        if uid == self._focused_uid:
            return
        self._unfocus_instance()
        if uid is None:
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

    def _resolve_detected_subshape(self) -> PickResult | None:
        """Read the AIS-detected owner and resolve to a sub-shape ``PickResult``."""
        ctx = self._viewport.context
        if not ctx.HasDetected():
            return None
        ctx.InitDetected()
        while ctx.MoreDetected():
            owner = ctx.DetectedCurrentOwner()
            if owner is None:
                ctx.NextDetected()
                continue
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
            ctx.NextDetected()
        return None

    def _subshape_on_face_boundary(self, face_shape: Any, sub_shape: Any) -> bool:
        """True if *sub_shape* is an edge or vertex of *face_shape*."""
        st = sub_shape.ShapeType()
        if st == TopAbs_EDGE:
            exp = TopExp_Explorer(face_shape, TopAbs_EDGE)
        elif st == TopAbs_VERTEX:
            exp = TopExp_Explorer(face_shape, TopAbs_VERTEX)
        else:
            return False
        while exp.More():
            if exp.Current().IsSame(sub_shape):
                return True
            exp.Next()
        return False

    def _vertex_on_edge_boundary(self, edge_shape: Any, vertex_shape: Any) -> bool:
        exp = TopExp_Explorer(edge_shape, TopAbs_VERTEX)
        while exp.More():
            if exp.Current().IsSame(vertex_shape):
                return True
            exp.Next()
        return False

    def _topology_hover_redundant_with_selection(self, hover: PickResult) -> bool:
        """True only when hover would repeat the selected geometry (same key, boundary, or IsSame)."""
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

        hover_shape = self._get_subshape_from_result(hover)
        if hover_shape is None:
            return False

        if sel.mode == PickMode.FACE and sel.face_index is not None:
            face_shape = self._get_subshape_from_result(sel)
            if face_shape is None:
                return False
            if hover.mode in (PickMode.EDGE, PickMode.VERTEX):
                return self._subshape_on_face_boundary(face_shape, hover_shape)
            if hover.mode == PickMode.FACE:
                return face_shape.IsSame(hover_shape)

        if sel.mode == PickMode.EDGE and sel.edge_index is not None and hover.mode == PickMode.VERTEX:
            edge_shape = self._get_subshape_from_result(sel)
            if edge_shape is None:
                return False
            return self._vertex_on_edge_boundary(edge_shape, hover_shape)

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
