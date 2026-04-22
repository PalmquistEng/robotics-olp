"""Anchor resolution + edge nearest/farthest + projection formatting."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.measurement import MeasurementMethod
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.ui.controllers.measurement_edge_polish import (
    is_occ_freeform,
    polish_pair_on_topo,
    polish_point_on_topo,
    polish_point_on_topo_by_axis,
)
from robotics_olp.ui.controllers.measurement_geometry import transform_point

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

    # ------------------------------------------------------------------
    # Instance / anchor resolution
    # ------------------------------------------------------------------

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
            # Prefer the exact ray-hit point captured at click time so
            # the user can anchor anywhere on the surface, not just the
            # centroid. Fall back to the face surface-centre for picks
            # that don't carry a hit point (e.g. previously stored
            # picks, or fallback paths).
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

    # ------------------------------------------------------------------
    # Ray-hit helpers (used to stamp the exact 3D click on FACE picks)
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Green anchor highlights
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Edge helpers
    # ------------------------------------------------------------------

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

    def _nearest_point_on_edge_pick(
        self, edge_pick: PickResult, target_world: Point3,
    ) -> Point3 | None:
        """World point on *edge_pick* closest to *target_world* (3D)."""
        resolved = self._resolve_edge_for_pick(edge_pick)
        if resolved is None:
            return None
        edge, mat = resolved
        from robotics_olp.domain.services.edge_measurement import (
            nearest_point_on_edge,
        )
        polished = polish_point_on_topo(
            self._viewer, edge_pick, edge, mat, target_world, "MIN",
        )
        if polished is not None:
            return polished
        return nearest_point_on_edge(edge, target_world, mat)

    def _nearest_point_on_edge_pick_by_axis(
        self, edge_pick: PickResult, target_world: Point3, axis: int,
    ) -> Point3 | None:
        """World point on *edge_pick* minimising ``|p[axis] - target[axis]|``."""
        resolved = self._resolve_edge_for_pick(edge_pick)
        if resolved is None:
            return None
        edge, mat = resolved
        from robotics_olp.domain.services.edge_measurement import (
            nearest_point_on_edge_by_axis,
        )
        polished = polish_point_on_topo_by_axis(
            self._viewer, edge_pick, edge, mat, target_world, axis, "MIN",
        )
        if polished is not None:
            return polished
        return nearest_point_on_edge_by_axis(edge, target_world, axis, mat)

    def _farthest_point_on_edge_pick(
        self, edge_pick: PickResult, target_world: Point3,
    ) -> Point3 | None:
        """World point on *edge_pick* farthest from *target_world* (3D)."""
        resolved = self._resolve_edge_for_pick(edge_pick)
        if resolved is None:
            return None
        edge, mat = resolved
        from robotics_olp.domain.services.edge_measurement import (
            farthest_point_on_edge,
        )
        polished = polish_point_on_topo(
            self._viewer, edge_pick, edge, mat, target_world, "MAX",
        )
        if polished is not None:
            return polished
        return farthest_point_on_edge(edge, target_world, mat)

    def _farthest_point_on_edge_pick_by_axis(
        self, edge_pick: PickResult, target_world: Point3, axis: int,
    ) -> Point3 | None:
        """World point on *edge_pick* maximising ``|p[axis] - target[axis]|``."""
        resolved = self._resolve_edge_for_pick(edge_pick)
        if resolved is None:
            return None
        edge, mat = resolved
        from robotics_olp.domain.services.edge_measurement import (
            farthest_point_on_edge_by_axis,
        )
        polished = polish_point_on_topo_by_axis(
            self._viewer, edge_pick, edge, mat, target_world, axis, "MAX",
        )
        if polished is not None:
            return polished
        return farthest_point_on_edge_by_axis(edge, target_world, axis, mat)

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
        from robotics_olp.domain.services.edge_measurement import (
            farthest_pair_on_edges,
        )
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

    # Four-extreme diagonal: axial MAX pair always sits at one edge's
    # signed axial max + the other's axial min. We pull each signed
    # extreme by reusing the single-edge axial farthest helper with a
    # huge ``±`` axial target (analytic circles + OCC-polished freeform
    # reduce to the right answer under that cross-target), then pick
    # the diagonal with the bigger axial span. Dodges the local-max
    # trap a ping-pong can hit when the two sweeps overlap.
    def _axial_pair_extreme_anchors(
        self, ep1: PickResult, ep2: PickResult, axis: int,
    ) -> tuple[Point3, Point3] | None:
        big = 1e9
        t_lo_l: list[float] = [0.0, 0.0, 0.0]
        t_hi_l: list[float] = [0.0, 0.0, 0.0]
        t_lo_l[axis] = -big
        t_hi_l[axis] = big
        t_lo: Point3 = (t_lo_l[0], t_lo_l[1], t_lo_l[2])
        t_hi: Point3 = (t_hi_l[0], t_hi_l[1], t_hi_l[2])
        far = self._farthest_point_on_edge_pick_by_axis
        a_hi = far(ep1, t_lo, axis)
        a_lo = far(ep1, t_hi, axis)
        b_hi = far(ep2, t_lo, axis)
        b_lo = far(ep2, t_hi, axis)
        if a_hi is None or a_lo is None or b_hi is None or b_lo is None:
            return None
        d1 = abs(a_hi[axis] - b_lo[axis])
        d2 = abs(b_hi[axis] - a_lo[axis])
        return (a_hi, b_lo) if d1 >= d2 else (a_lo, b_hi)

    def _anchors_for_method(
        self,
        ref1: PickResult,
        ref2: PickResult,
        method: MeasurementMethod,
        extreme: MeasurementMethod = MeasurementMethod.MIN,
    ) -> tuple[Point3, Point3] | None:
        """World anchors ``(p1, p2)`` for *ref1* / *ref2* under *method* + *extreme*.

        *method* selects the projection axis (``FREE`` / ``PROJECTED_X/Y/Z``);
        *extreme* selects whether edge-involving picks resolve to the
        closest-pair (``MIN``, default) or the farthest-pair (``MAX``).
        ``MAX`` only changes behaviour when at least one pick is an
        edge — for vertex↔vertex the MIN and MAX answers are identical.
        """
        inst1 = self._find_instance(ref1.instance_id)
        inst2 = self._find_instance(ref2.instance_id)
        if inst1 is None or inst2 is None:
            return None
        w1_fixed = self._pick_anchor_world(inst1, ref1)
        w2_fixed = self._pick_anchor_world(inst2, ref2)
        is_edge1 = ref1.mode == PickMode.EDGE and w1_fixed is None
        is_edge2 = ref2.mode == PickMode.EDGE and w2_fixed is None
        axis = self._PROJECTED_AXIS.get(method)
        want_max = extreme == MeasurementMethod.MAX

        def _slide(pick: PickResult, target: Point3) -> Point3 | None:
            if want_max:
                if axis is None:
                    return self._farthest_point_on_edge_pick(pick, target)
                return self._farthest_point_on_edge_pick_by_axis(pick, target, axis)
            if axis is None:
                return self._nearest_point_on_edge_pick(pick, target)
            return self._nearest_point_on_edge_pick_by_axis(pick, target, axis)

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

    # ------------------------------------------------------------------
    # Distance formatting + projection bookkeeping
    # ------------------------------------------------------------------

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

    def _cycle_measurement_projection(self, measurement_id: UUID) -> None:
        """Advance *measurement_id*'s projection FREE → X → Y → Z → FREE."""
        viewer = self._viewer
        next_method = getattr(viewer, "cycle_measurement_projection", lambda _id: None)(
            measurement_id,
        )
        if next_method is None:
            return
        endpoints = getattr(viewer, "measurement_endpoints", lambda _id: None)(
            measurement_id,
        )
        if endpoints is None:
            return
        p1, p2 = endpoints
        dist = self._projected_distance_mm(p1, p2, next_method)
        label = self._format_measurement_label(dist, next_method)
        set_proj = getattr(viewer, "set_measurement_projection", None)
        if set_proj is not None:
            set_proj(measurement_id, next_method, label)
        log.info(
            "Measurement projection cycled: %s -> %s (%s)",
            measurement_id, next_method.value, label,
        )
