"""Anchor resolution + edge nearest/farthest + projection formatting."""

from __future__ import annotations

import logging
from uuid import UUID

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.measurement import MeasurementMethod
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.domain.services.edge_measurement import (
    farthest_pair_on_edges,
    farthest_point_on_edge,
    farthest_point_on_edge_by_axis,
    nearest_point_on_edge,
    nearest_point_on_edge_by_axis,
)
from robotics_olp.ui.controllers.measurement_edge_polish import (
    is_occ_freeform,
    polish_pair_on_topo,
    polish_point_on_topo,
    polish_point_on_topo_by_axis,
)
from robotics_olp.ui.controllers.measurement_face_anchors import (
    axis_to_axis_anchors,
    is_axis_face,
    is_planar_face,
    perpendicular_anchors_point_to_plane,
)
from robotics_olp.ui.controllers.measurement_face_centerline import (
    centerlines_for_axis_to_axis,
)
from robotics_olp.ui.controllers.measurement_face_info import (
    resolve_face_surface_info,
)
from robotics_olp.ui.controllers.measurement_geometry import transform_point
from robotics_olp.ui.widgets.measurement_panel_state import FaceSurfaceInfo

log = logging.getLogger(__name__)


class MeasurementAnchorsMixin:
    """World-space anchor resolution + projection helpers."""

    # Axis index for each projected method; absent keys mean FREE (3D).
    _PROJECTED_AXIS: dict[MeasurementMethod, int] = {
        MeasurementMethod.PROJECTED_X: 0,
        MeasurementMethod.PROJECTED_Y: 1,
        MeasurementMethod.PROJECTED_Z: 2,
    }
    _PROJECTED_AXIS_LABEL: dict[MeasurementMethod, str] = {
        MeasurementMethod.PROJECTED_X: "X",
        MeasurementMethod.PROJECTED_Y: "Y",
        MeasurementMethod.PROJECTED_Z: "Z",
    }

    def _instance_world_matrix(self, inst: ComponentInstance) -> np.ndarray:
        """World matrix as displayed on AIS (includes parent assembly chain)."""
        return self._viewer.world_placement_4x4(inst.id)

    def _pick_anchor_world(
        self, inst: ComponentInstance, pick: PickResult,
    ) -> Point3 | None:
        part = inst.part
        if pick.mode == PickMode.EDGE and pick.edge_index is not None:
            return None
        tr = self._instance_world_matrix(inst)
        if pick.mode == PickMode.POI and pick.source_face_index is not None:
            brep_fi = self._viewer.resolve_brep_face_index(part, pick.source_face_index)
            if brep_fi is None:
                return None
            fc = part.brep.faces[brep_fi]
            if fc.centroid is None:
                return None
            return transform_point(fc.centroid, tr)
        if pick.mode == PickMode.POI and pick.source_edge_index is not None:
            brep_i = self._viewer.resolve_brep_edge_index(part, pick.source_edge_index)
            loc = self._edge_poi_local(part, brep_i) if brep_i is not None else None
            return transform_point(loc[0], tr) if loc else None
        if pick.mode == PickMode.VERTEX and pick.vertex_index is not None:
            vi = pick.vertex_index
            if 0 <= vi < len(part.brep.vertices):
                return transform_point(part.brep.vertices[vi].position, tr)
            return None
        if pick.mode == PickMode.FACE and pick.face_index is not None:
            # Prefer the ray-hit point captured at click time (anywhere
            # on the surface); fall back to face surface-centre.
            if pick.pick_world_point is not None:
                return pick.pick_world_point
            fi = self._viewer.resolve_brep_face_index(part, pick.face_index)
            if fi is not None and part.brep.faces[fi].centroid is not None:
                return transform_point(part.brep.faces[fi].centroid, tr)
            return None
        return None

    def _make_poi_pick(
        self, inst_id: object, boundary_edge: int, poi_kind: str,
    ) -> PickResult:
        return PickResult(
            mode=PickMode.POI,
            instance_id=inst_id,
            poi_kind=poi_kind,
            source_edge_index=boundary_edge,
        )

    def _make_face_centroid_poi_pick(
        self, inst_id: object, face_pick_index: int,
    ) -> PickResult:
        return PickResult(
            mode=PickMode.POI,
            instance_id=inst_id,
            poi_kind="face_centroid",
            source_face_index=face_pick_index,
        )

    def _viewer_picked_world_point(self, px: int, py: int) -> Point3 | None:
        """World-space ray hit at ``(px, py)``; never raises."""
        getter = getattr(self._viewer, "picked_world_point", None)
        if getter is None:
            return None
        try:
            return getter(int(px), int(py))
        except (AttributeError, TypeError, RuntimeError):
            return None

    def _face_ray_hit_world(
        self, pick: PickResult, px: int, py: int,
    ) -> Point3 | None:
        """Exact 3D click on a FACE pick via ``face_pick_world_hit``."""
        if pick.mode != PickMode.FACE or pick.face_index is None:
            return None
        hit_fn = getattr(self._viewer, "face_pick_world_hit", None)
        if hit_fn is None:
            return None
        try:
            return hit_fn(pick, int(px), int(py))
        except (AttributeError, TypeError, RuntimeError):
            log.debug("face ray-hit failed", exc_info=True)
            return None

    def _refresh_measurement_anchors(self) -> None:
        """Green anchors: up to two completed picks in ``_measurement_shown_anchors``."""
        anchors: list[tuple[PickResult, Point3 | None]] = []
        for p in getattr(self, "_measurement_shown_anchors", []) or []:
            inst = self._find_instance(p.instance_id)
            if inst is None:
                continue
            if p.mode == PickMode.EDGE and p.edge_index is not None:
                anchors.append((p, None))
            else:
                w = self._pick_anchor_world(inst, p)
                if w is not None:
                    anchors.append((p, w))
        self._viewer.set_measurement_anchor_highlights(anchors)

    def _edge_seed_world_point(self, edge_pick: PickResult) -> Point3 | None:
        """Mid-point seed for the edge↔edge ping-pong; ``None`` if unresolvable."""
        if edge_pick.mode != PickMode.EDGE or edge_pick.edge_index is None:
            return None
        inst = self._find_instance(edge_pick.instance_id)
        if inst is None:
            return None
        part = inst.part
        brep_i = self._viewer.resolve_brep_edge_index(part, edge_pick.edge_index)
        if brep_i is None:
            return None
        brep = getattr(part, "brep", None)
        if brep is None or brep_i < 0 or brep_i >= len(brep.edges):
            return None
        edge = brep.edges[brep_i]
        tr = self._instance_world_matrix(inst)
        if edge.mid_point is not None:
            return transform_point(edge.mid_point, tr)
        poly = getattr(edge, "polyline", None)
        if poly and len(poly) >= 2:
            a, b = poly[0], poly[-1]
            mid_local = (
                0.5 * (float(a[0]) + float(b[0])),
                0.5 * (float(a[1]) + float(b[1])),
                0.5 * (float(a[2]) + float(b[2])),
            )
            return transform_point(mid_local, tr)
        return None

    def _resolve_edge_for_pick(
        self, edge_pick: PickResult,
    ) -> tuple[object, np.ndarray] | None:
        """Resolve ``(brep_edge, world_matrix)`` for an edge pick, or ``None``."""
        if edge_pick.mode != PickMode.EDGE or edge_pick.edge_index is None:
            return None
        inst = self._find_instance(edge_pick.instance_id)
        if inst is None:
            return None
        part = inst.part
        brep_i = self._viewer.resolve_brep_edge_index(part, edge_pick.edge_index)
        if brep_i is None:
            return None
        brep = getattr(part, "brep", None)
        if brep is None or brep_i < 0 or brep_i >= len(brep.edges):
            return None
        return brep.edges[brep_i], self._instance_world_matrix(inst)

    def _extreme_point_on_edge_pick(
        self,
        edge_pick: PickResult,
        target_world: Point3,
        axis: int | None,
        want_max: bool,
    ) -> Point3 | None:
        """MIN / MAX point on *edge_pick* under 3D or per-axis distance.

        Tries the OCC topo-polish path first (freeform edges) then falls
        back to the analytic helper. ``axis=None`` → 3D; otherwise the
        helper minimises / maximises only ``|p[axis] - target[axis]|``.
        """
        resolved = self._resolve_edge_for_pick(edge_pick)
        if resolved is None:
            return None
        edge, mat = resolved
        label = "MAX" if want_max else "MIN"
        if axis is None:
            polished = polish_point_on_topo(
                self._viewer, edge_pick, edge, mat, target_world, label,
            )
            if polished is not None:
                return polished
            fn = farthest_point_on_edge if want_max else nearest_point_on_edge
            return fn(edge, target_world, mat)
        polished = polish_point_on_topo_by_axis(
            self._viewer, edge_pick, edge, mat, target_world, axis, label,
        )
        if polished is not None:
            return polished
        fn = (
            farthest_point_on_edge_by_axis if want_max
            else nearest_point_on_edge_by_axis
        )
        return fn(edge, target_world, axis, mat)

    def _farthest_pair_on_edge_picks(
        self,
        edge_pick1: PickResult,
        edge_pick2: PickResult,
        axis: int | None,
    ) -> tuple[Point3, Point3] | None:
        """Farthest pair between two edge picks; OCC-polished on freeform."""
        r1 = self._resolve_edge_for_pick(edge_pick1)
        r2 = self._resolve_edge_for_pick(edge_pick2)
        if r1 is None or r2 is None:
            return None
        e1, m1 = r1
        e2, m2 = r2
        if axis is not None:
            return self._axial_pair_extreme_anchors(edge_pick1, edge_pick2, axis)
        seed = farthest_pair_on_edges(e1, e2, m1, m2)
        if seed is None:
            return None
        if is_occ_freeform(e1) or is_occ_freeform(e2):
            polished = polish_pair_on_topo(
                self._viewer, edge_pick1, edge_pick2, m1, m2, seed, "MAX",
            )
            if polished is not None:
                return polished
        return seed

    def _axial_pair_extreme_anchors(
        self, ep1: PickResult, ep2: PickResult, axis: int,
    ) -> tuple[Point3, Point3] | None:
        """Four-extreme diagonal axial MAX: pair signed ``±big`` axial
        extremes of each edge and pick the larger span — sidesteps the
        local-max trap ping-pong can hit on overlapping axial sweeps.
        """
        big = 1e9
        t_lo_l = [0.0, 0.0, 0.0]; t_hi_l = [0.0, 0.0, 0.0]
        t_lo_l[axis] = -big; t_hi_l[axis] = big
        t_lo: Point3 = (t_lo_l[0], t_lo_l[1], t_lo_l[2])
        t_hi: Point3 = (t_hi_l[0], t_hi_l[1], t_hi_l[2])
        far = self._extreme_point_on_edge_pick
        a_hi = far(ep1, t_lo, axis, want_max=True)
        a_lo = far(ep1, t_hi, axis, want_max=True)
        b_hi = far(ep2, t_lo, axis, want_max=True)
        b_lo = far(ep2, t_hi, axis, want_max=True)
        if a_hi is None or a_lo is None or b_hi is None or b_lo is None:
            return None
        d1 = abs(a_hi[axis] - b_lo[axis])
        d2 = abs(b_hi[axis] - a_lo[axis])
        return (a_hi, b_lo) if d1 >= d2 else (a_lo, b_hi)

    def _face_surface_world(self, pick: PickResult) -> FaceSurfaceInfo | None:
        """World-space :class:`FaceSurfaceInfo` for a FACE / face-POI pick."""
        viewer = getattr(self, "_viewer", None)
        resolve = getattr(viewer, "resolve_brep_face_index", None) if viewer else None
        if resolve is None:
            return None
        return resolve_face_surface_info(
            pick, self._find_instance, resolve, self._instance_world_matrix,
        )

    def _maybe_add_axis_center_lines(
        self, measurement_id: UUID, ref1: PickResult, ref2: PickResult,
    ) -> None:
        """Dot-dash axis line per bore pick, widened to reach the dim foot."""
        f1 = self._face_surface_world(ref1) if ref1.mode == PickMode.FACE else None
        f2 = self._face_surface_world(ref2) if ref2.mode == PickMode.FACE else None
        if not (is_axis_face(f1) and is_axis_face(f2)):
            return
        add_lines = getattr(self._viewer, "add_measurement_center_lines", None)
        resolve = getattr(self._viewer, "resolve_brep_face_index", None)
        if add_lines is None or resolve is None:
            return
        pair = axis_to_axis_anchors(f1, f2)
        segs = centerlines_for_axis_to_axis(
            ref1, ref2, f1, f2,
            self._find_instance, resolve, self._instance_world_matrix,
            foot1_world=pair[0] if pair else None,
            foot2_world=pair[1] if pair else None,
        )
        if segs:
            add_lines(measurement_id, segs)

    def _try_face_special_anchors(
        self, ref1: PickResult, ref2: PickResult,
        w1_fixed: Point3 | None, w2_fixed: Point3 | None,
    ) -> tuple[Point3, Point3] | None:
        """Face-centric anchor overrides (axis-to-axis, point-to-plane)."""
        face1 = self._face_surface_world(ref1) if ref1.mode == PickMode.FACE else None
        face2 = self._face_surface_world(ref2) if ref2.mode == PickMode.FACE else None
        if is_axis_face(face1) and is_axis_face(face2):
            pair = axis_to_axis_anchors(face1, face2)
            if pair is not None:
                return pair
        if w1_fixed is None or w2_fixed is None:
            return None
        if is_planar_face(face1):
            pair = perpendicular_anchors_point_to_plane(w1_fixed, face1, w2_fixed)
            if pair is not None:
                return pair
        if is_planar_face(face2):
            pair = perpendicular_anchors_point_to_plane(w2_fixed, face2, w1_fixed)
            if pair is not None:
                return (pair[1], pair[0])
        return None

    def _anchors_for_method(
        self,
        ref1: PickResult,
        ref2: PickResult,
        method: MeasurementMethod,
        extreme: MeasurementMethod = MeasurementMethod.MIN,
    ) -> tuple[Point3, Point3] | None:
        """World anchors ``(p1, p2)`` for *ref1* / *ref2* under *method* + *extreme*.

        *method* picks the projection axis; *extreme* selects MIN
        (closest-pair) or MAX (farthest-pair) for edge-involving picks.
        Face-centric pairs (axis-to-axis, point-to-plane) short-circuit
        via :meth:`_try_face_special_anchors`.
        """
        inst1 = self._find_instance(ref1.instance_id)
        inst2 = self._find_instance(ref2.instance_id)
        if inst1 is None or inst2 is None:
            return None
        w1_fixed = self._pick_anchor_world(inst1, ref1)
        w2_fixed = self._pick_anchor_world(inst2, ref2)
        special = self._try_face_special_anchors(ref1, ref2, w1_fixed, w2_fixed)
        if special is not None:
            return special
        is_edge1 = ref1.mode == PickMode.EDGE and w1_fixed is None
        is_edge2 = ref2.mode == PickMode.EDGE and w2_fixed is None
        axis = self._PROJECTED_AXIS.get(method)
        want_max = extreme == MeasurementMethod.MAX

        def _slide(pick: PickResult, target: Point3) -> Point3 | None:
            return self._extreme_point_on_edge_pick(
                pick, target, axis, want_max=want_max,
            )

        if not is_edge1 and not is_edge2:
            if w1_fixed is None or w2_fixed is None:
                return None
            return (w1_fixed, w2_fixed)

        if is_edge1 and not is_edge2:
            if w2_fixed is None:
                return None
            w1 = _slide(ref1, w2_fixed)
            if w1 is None:
                return None
            return (w1, w2_fixed)

        if is_edge2 and not is_edge1:
            if w1_fixed is None:
                return None
            w2 = _slide(ref2, w1_fixed)
            if w2 is None:
                return None
            return (w1_fixed, w2)

        # Both picks are edges.
        if want_max:
            # Farthest pair: polyline brute-force seed + analytic
            # refinement for circular edges (see domain helper).
            return self._farthest_pair_on_edge_picks(ref1, ref2, axis)

        # MIN: ping-pong nearest-point until the pair stops moving.
        seed1 = self._edge_seed_world_point(ref1)
        seed2 = self._edge_seed_world_point(ref2)
        if seed1 is None or seed2 is None:
            return None
        w1_iter: Point3 | None = seed1
        w2_iter: Point3 | None = _slide(ref2, seed1)
        if w2_iter is None:
            return (seed1, seed2)
        tol_sq = 1e-10
        for _ in range(12):
            w1_next = _slide(ref1, w2_iter)
            if w1_next is None:
                break
            w2_next = _slide(ref2, w1_next)
            if w2_next is None:
                w1_iter = w1_next
                break
            moved = (
                (w1_next[0] - w1_iter[0]) ** 2
                + (w1_next[1] - w1_iter[1]) ** 2
                + (w1_next[2] - w1_iter[2]) ** 2
                + (w2_next[0] - w2_iter[0]) ** 2
                + (w2_next[1] - w2_iter[1]) ** 2
                + (w2_next[2] - w2_iter[2]) ** 2
            )
            w1_iter = w1_next
            w2_iter = w2_next
            if moved < tol_sq:
                break
        if w1_iter is None or w2_iter is None:
            return None
        return (w1_iter, w2_iter)

    def _format_distance_mm(self, value_mm: float) -> str:
        """Distance label in mm — panel precision when set, adaptive fallback."""
        decimals = getattr(self, "_measurement_panel_precision", None)
        if decimals is not None:
            d = max(0, min(8, int(decimals)))
            return f"{float(value_mm):.{d}f} mm"
        av = abs(value_mm)
        if av >= 100.0:
            return f"{value_mm:.2f} mm"
        if av >= 1.0:
            return f"{value_mm:.3f} mm"
        return f"{value_mm:.4f} mm"

    def _format_measurement_label(
        self, value_mm: float, method: MeasurementMethod,
    ) -> str:
        """On-screen dim label; prefixes ``X: / Y: / Z:`` for projected modes."""
        base = self._format_distance_mm(value_mm)
        axis_label = self._PROJECTED_AXIS_LABEL.get(method)
        if axis_label is None:
            return base
        return f"{axis_label}: {base}"

    def _projected_distance_mm(
        self,
        p1: Point3,
        p2: Point3,
        method: MeasurementMethod,
    ) -> float:
        axis = self._PROJECTED_AXIS.get(method)
        if axis is None:
            dx = float(p2[0]) - float(p1[0])
            dy = float(p2[1]) - float(p1[1])
            dz = float(p2[2]) - float(p1[2])
            return (dx * dx + dy * dy + dz * dz) ** 0.5
        return abs(float(p2[axis]) - float(p1[axis]))

