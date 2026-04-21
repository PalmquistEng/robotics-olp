"""Anchor resolution + edge nearest-point + projection formatting.

Owns:

* Resolving a :class:`PickResult` into a world-space anchor point
  (:meth:`_pick_anchor_world`), including the POI / face-centroid
  factories.
* Edge nearest-point bridges to the domain service —
  :meth:`_nearest_point_on_edge_pick`, the axial variant, plus the
  ping-pong driver :meth:`_anchors_for_method` used by both the
  initial commit and later projection changes.
* Distance formatting, projection-aware labels, and the
  ``cycle_measurement_projection`` helper that keeps the 3D dim and
  the side panel agreed on which axis they're showing.

Paired with :class:`MeasurementHoverMixin` (what the user is hovering)
and :class:`MeasurementCommitMixin` (what happens when the second
click commits the dim).
"""

from __future__ import annotations

import logging
from uuid import UUID

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.measurement import MeasurementMethod
from robotics_olp.domain.model.selection import PickMode, PickResult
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
        """World-space ray hit at screen ``(px, py)``, or ``None``.

        Thin wrapper around ``self._viewer.picked_world_point(px, py)``
        that never raises; callers use the result as an optional
        anchor hint for non-POI face clicks.
        """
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
        """Exact 3D click on a FACE pick via ray / face-geometry intersection.

        Delegates to the viewer's ``face_pick_world_hit`` (backed by
        ``IntCurvesFace_Intersector``), which handles *any* surface type
        — planar, cylindrical, spherical, conical, swept, BSpline — and
        is fully independent of the OCC selector / AIS state.
        """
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
        """World-space "representative point" for an edge pick.

        Used to seed the edge↔edge nearest-point-pair iteration in
        :meth:`_anchors_for_method`. Prefers the BRep edge's
        ``mid_point`` (populated for every edge the kernel tessellates);
        falls back to the midpoint of the polyline endpoints if
        ``mid_point`` is missing, and returns ``None`` if neither is
        available.
        """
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
        """Resolve ``(brep_edge, world_matrix)`` for an edge pick, or ``None``.

        Shared plumbing for :meth:`_nearest_point_on_edge_pick` and
        :meth:`_nearest_point_on_edge_pick_by_axis` — both need the same
        instance / BRep / world-matrix resolution; keeping it in one
        place means the two nearest-point flavours can't drift apart.
        """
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
        """World point on the edge of *edge_pick* closest to *target_world*.

        Wraps the domain helper so callers don't need to care about
        resolving the instance, grabbing the BRep edge, or applying the
        world matrix. Returns ``None`` for picks that aren't edges or
        for edges whose polyline is empty.
        """
        resolved = self._resolve_edge_for_pick(edge_pick)
        if resolved is None:
            return None
        edge, mat = resolved
        # Local import so the domain service stays an optional dependency
        # of the UI layer (and so the import cost only applies when an
        # edge is actually being measured).
        from robotics_olp.domain.services.edge_measurement import (
            nearest_point_on_edge,
        )
        return nearest_point_on_edge(edge, target_world, mat)

    def _nearest_point_on_edge_pick_by_axis(
        self, edge_pick: PickResult, target_world: Point3, axis: int,
    ) -> Point3 | None:
        """World point on *edge_pick* minimising ``|p[axis] - target[axis]|``.

        Projection-aware counterpart of :meth:`_nearest_point_on_edge_pick`
        used by :meth:`_anchors_for_method` when the user switches a
        measurement to ``PROJECTED_X/Y/Z``. The anchor slides to the
        point on the edge whose axial coordinate matches the other
        feature's as closely as possible (ties broken by 3D proximity).
        """
        resolved = self._resolve_edge_for_pick(edge_pick)
        if resolved is None:
            return None
        edge, mat = resolved
        from robotics_olp.domain.services.edge_measurement import (
            nearest_point_on_edge_by_axis,
        )
        return nearest_point_on_edge_by_axis(edge, target_world, axis, mat)

    def _anchors_for_method(
        self,
        ref1: PickResult,
        ref2: PickResult,
        method: MeasurementMethod,
    ) -> tuple[Point3, Point3] | None:
        """World anchors ``(p1, p2)`` for *ref1* / *ref2* under *method*.

        * ``FREE`` — fixed-point picks keep their anchor; edge picks
          project onto the nearest 3D point on the curve; edge↔edge
          picks ping-pong toward the closest-pair.
        * ``PROJECTED_X/Y/Z`` — for edge picks, slides the anchor along
          the edge to minimise the axial distance (the user-visible
          projected distance). Edge↔edge does the same ping-pong, but
          each pass uses :meth:`_nearest_point_on_edge_pick_by_axis`
          instead of the 3D nearest-point so the pair converges to the
          axial minimum.

        Returns ``None`` when an anchor can't be resolved (missing
        instance, empty polyline, etc.).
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

        def _nearest(pick: PickResult, target: Point3) -> Point3 | None:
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
            w1 = _nearest(ref1, w2_fixed)
            if w1 is None:
                return None
            return (w1, w2_fixed)

        if is_edge2 and not is_edge1:
            if w1_fixed is None:
                return None
            w2 = _nearest(ref2, w1_fixed)
            if w2 is None:
                return None
            return (w1_fixed, w2)

        # Both picks are edges — ping-pong nearest-point until the
        # anchor pair stops moving.
        seed1 = self._edge_seed_world_point(ref1)
        seed2 = self._edge_seed_world_point(ref2)
        if seed1 is None or seed2 is None:
            return None
        w1_iter: Point3 | None = seed1
        w2_iter: Point3 | None = _nearest(ref2, seed1)
        if w2_iter is None:
            return (seed1, seed2)
        tol_sq = 1e-10
        for _ in range(12):
            w1_next = _nearest(ref1, w2_iter)
            if w1_next is None:
                break
            w2_next = _nearest(ref2, w1_next)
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
        """Human-readable distance label (mm).

        Uses the user's panel precision when the panel mixin is active
        (so the 3D label always matches the side-panel readout). Falls
        back to the adaptive 2-4 decimal format when the panel isn't in
        play.
        """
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
        """Format the on-screen dim label, prefixing the projection axis.

        * FREE → ``"81.146 mm"`` (no prefix — the 3D direct distance).
        * PROJECTED_X/Y/Z → ``"X: 81.146 mm"`` etc., so the user can
          tell at a glance which axis the collapsed value belongs to.
        """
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
        """Advance *measurement_id*'s projection FREE → X → Y → Z → FREE.

        Viewer owns the cycle order + display rebuild; controller is
        responsible for recomputing the projected distance and
        formatting the new label so the text stays consistent with
        :meth:`_format_distance_mm`.
        """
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
