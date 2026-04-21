"""Measurement mode: hover priority, two-anchor state machine, circular-edge toggle."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum, auto
from uuid import UUID

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.measurement.interaction_state_machine import (
    MeasurementPickEvent,
    MeasurementPickState,
    transition_measurement_pick,
)
from robotics_olp.domain.model.brep_model import CurveType, SurfaceType
from robotics_olp.domain.model.measurement import (
    Measurement,
    MeasurementMethod,
    MeasurementType,
    MeasurementUnit,
    MeasurementValue,
)
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.infrastructure.occ_viewer.viewer_constants import topology_pick_key

log = logging.getLogger(__name__)


def _transform_point(pt: Point3, mat: np.ndarray) -> Point3:
    v = mat @ np.array([pt[0], pt[1], pt[2], 1.0])
    return (float(v[0]), float(v[1]), float(v[2]))


def _screen_dist(ax: float, ay: float, bx: float, by: float) -> float:
    dx = ax - bx
    dy = ay - by
    return (dx * dx + dy * dy) ** 0.5


def _polyline_midpoint_local(poly: list[Point3]) -> Point3 | None:
    """Arc-length midpoint of a polyline (world- or local-space tuples).

    For two-point polylines this is the geometric midpoint. For longer
    polylines we walk the cumulative segment lengths and linearly
    interpolate inside the segment that straddles the half-length mark.
    This is robust regardless of how the polyline was sampled — a plain
    ``poly[n // 2]`` fallback picks the middle *index*, which for a
    non-uniformly parameterised freeform curve can be far from the
    visual midpoint.
    """
    n = len(poly)
    if n < 2:
        return None
    if n == 2:
        a, b = poly[0], poly[1]
        return (
            0.5 * (float(a[0]) + float(b[0])),
            0.5 * (float(a[1]) + float(b[1])),
            0.5 * (float(a[2]) + float(b[2])),
        )
    lengths: list[float] = []
    total = 0.0
    for i in range(1, n):
        ax, ay, az = poly[i - 1]
        bx, by, bz = poly[i]
        seg = ((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2) ** 0.5
        lengths.append(seg)
        total += seg
    if total <= 0.0:
        return poly[n // 2]
    target = total / 2.0
    acc = 0.0
    for i, seg in enumerate(lengths, start=1):
        if acc + seg >= target and seg > 0.0:
            t = (target - acc) / seg
            ax, ay, az = poly[i - 1]
            bx, by, bz = poly[i]
            return (
                float(ax) + t * (float(bx) - float(ax)),
                float(ay) + t * (float(by) - float(ay)),
                float(az) + t * (float(bz) - float(az)),
            )
        acc += seg
    return poly[-1]


class _HoverYellowKind(Enum):
    VERTEX = auto()
    POI_ONLY = auto()
    EDGE = auto()
    FACE_BOUNDARY = auto()
    NONE = auto()


@dataclass(frozen=True)
class _MeasurementHoverResolved:
    """Single yellow target + optional white POI (exactly one yellow element)."""

    yellow_kind: _HoverYellowKind
    topology_for_wire: PickResult | None
    """Wire highlight: edge, face (with boundary flag), or vertex (viewer draws cross)."""
    face_boundary_only: bool
    snap_yellow_world: Point3 | None
    snap_white_worlds: tuple[Point3, ...]


class MeasurementMixin:
    """Measure toolbar: global topology picks, IDLE → FIRST_SELECTED → complete."""

    _HOVER_INTERVAL_S = 0.033

    def _instance_world_matrix(self, inst: ComponentInstance) -> np.ndarray:
        """World matrix as displayed on AIS (includes parent assembly chain)."""
        return self._viewer.world_placement_4x4(inst.id)

    def _project_screen_for_mouse(self, pt: Point3, px: int, py: int) -> tuple[float, float] | None:
        """World → screen using the same convention as ``QWidget`` mouse coords (OCC Y can be flipped)."""
        r = self._viewer.project_world_to_screen(pt)
        if r is None:
            return None
        h = float(self._viewer._height)  # noqa: SLF001
        flipped = (float(r[0]), float(h - r[1]))
        raw = (float(r[0]), float(r[1]))
        d1 = _screen_dist(float(px), float(py), flipped[0], flipped[1])
        d2 = _screen_dist(float(px), float(py), raw[0], raw[1])
        return flipped if d1 <= d2 else raw

    def _brep_face_planar_centroid(
        self, part: object, brep_face_index: int,
    ) -> tuple[Point3, str] | None:
        """Part-local centroid for planar faces with analytic centroid; else None."""
        brep = getattr(part, "brep", None)
        if brep is None or brep_face_index < 0 or brep_face_index >= len(brep.faces):
            return None
        f = brep.faces[brep_face_index]
        if f.surface_type != SurfaceType.PLANE or f.centroid is None:
            return None
        return f.centroid, "face_centroid"

    def _brep_edge_circular(self, part: object, brep_edge_index: int) -> bool:
        brep = getattr(part, "brep", None)
        if brep is None or brep_edge_index < 0 or brep_edge_index >= len(brep.edges):
            return False
        ct = brep.edges[brep_edge_index].curve_type
        return ct in (CurveType.CIRCLE, CurveType.ELLIPSE)

    def _edge_poi_local(self, part: object, brep_edge_index: int) -> tuple[Point3, str] | None:
        brep = getattr(part, "brep", None)
        if brep is None or brep_edge_index < 0 or brep_edge_index >= len(brep.edges):
            return None
        e = brep.edges[brep_edge_index]
        if self._brep_edge_circular(part, brep_edge_index) and e.circle_center is not None:
            return e.circle_center, "center"
        if e.mid_point is not None:
            return e.mid_point, "midpoint"
        if e.polyline and len(e.polyline) >= 2:
            mid = _polyline_midpoint_local(list(e.polyline))
            if mid is not None:
                return mid, "midpoint"
        return None

    def _vertex_picks_on_edge_endpoints(
        self,
        inst: ComponentInstance,
        brep_edge_index: int,
        project_screen,
    ) -> list[tuple[int, tuple[float, float]]]:
        """Return (vertex_index, screen) for mesh vertices coincident with edge ends.

        *project_screen* maps a world ``Point3`` to ``(sx, sy)`` in the same space as Qt mouse px/py.
        """
        out: list[tuple[int, tuple[float, float]]] = []
        part = inst.part
        brep = getattr(part, "brep", None)
        if brep is None or brep_edge_index < 0 or brep_edge_index >= len(brep.edges):
            return out
        edge = brep.edges[brep_edge_index]
        if not edge.polyline or len(edge.polyline) < 2:
            return out
        ends = {edge.polyline[0], edge.polyline[-1]}
        for vi, v in enumerate(brep.vertices):
            pos = v.position
            for ep in ends:
                dx = pos[0] - ep[0]
                dy = pos[1] - ep[1]
                dz = pos[2] - ep[2]
                if dx * dx + dy * dy + dz * dz < 1e-6:
                    w = _transform_point(pos, self._instance_world_matrix(inst))
                    sp = project_screen(w)
                    if sp is not None:
                        out.append((vi, sp))
                    break
        return out

    def _measurement_shift_pressed(self) -> bool:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication

        app = QGuiApplication.instance()
        if app is None:
            return False
        return bool(app.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)

    def _resolve_hover_shift_priority(
        self, topo: PickResult, inst: ComponentInstance, _px: int, _py: int,
    ) -> _MeasurementHoverResolved:
        """SHIFT held: prefer POI for edge (midpoint / arc center) or planar face surface center (single hover)."""
        if topo.mode == PickMode.VERTEX and topo.vertex_index is not None:
            return _MeasurementHoverResolved(_HoverYellowKind.VERTEX, topo, False, None, ())
        if topo.mode == PickMode.EDGE and topo.edge_index is not None:
            part = inst.part
            brep_i = self._viewer.resolve_brep_edge_index(part, topo.edge_index)
            pair: tuple[Point3, str] | None = None
            if brep_i is not None:
                pair = self._edge_poi_local(part, brep_i)
            if pair is None:
                poly = self._viewer.get_boundary_polyline(part, topo.edge_index)
                if poly and len(poly) >= 2:
                    mid = _polyline_midpoint_local(poly)
                    if mid is not None:
                        pair = (mid, "midpoint")
            if pair is None:
                return _MeasurementHoverResolved(_HoverYellowKind.EDGE, topo, False, None, ())
            local, _kind = pair
            w_poi = _transform_point(local, self._instance_world_matrix(inst))
            owner = topo.model_copy(update={"measurement_poi_owner_hint": True})
            return _MeasurementHoverResolved(_HoverYellowKind.POI_ONLY, owner, False, w_poi, ())
        if topo.mode == PickMode.FACE and topo.face_index is not None:
            part = inst.part
            brep_fi = self._viewer.resolve_brep_face_index(part, topo.face_index)
            pair_fc = self._brep_face_planar_centroid(part, brep_fi) if brep_fi is not None else None
            if pair_fc is None:
                # Non-planar face under SHIFT: no surface-center POI, so fall
                # back to arbitrary surface-point anchoring (same as non-SHIFT).
                return _MeasurementHoverResolved(
                    _HoverYellowKind.FACE_BOUNDARY,
                    topo.model_copy(update={"measurement_face_boundary_only": True}),
                    True,
                    None,
                    (),
                )
            local, _kind = pair_fc
            w_poi = _transform_point(local, self._instance_world_matrix(inst))
            owner = topo.model_copy(
                update={
                    "measurement_poi_owner_hint": True,
                    "measurement_face_boundary_only": True,
                },
            )
            return _MeasurementHoverResolved(_HoverYellowKind.POI_ONLY, owner, True, w_poi, ())
        return _MeasurementHoverResolved(_HoverYellowKind.NONE, None, False, None, ())

    def _resolve_hover(self, px: int, py: int) -> _MeasurementHoverResolved:
        hcfg = self._config.viewer.highlight
        v_thr = float(hcfg.pick_radius_vertex)
        poi_thr = float(hcfg.measurement_poi_screen_threshold_px)

        topo = self._viewer.pick_topology_priority()
        if topo is None or topo.mode == PickMode.INSTANCE:
            return _MeasurementHoverResolved(_HoverYellowKind.NONE, None, False, None, ())

        inst = self._find_instance(topo.instance_id)
        if inst is None:
            return _MeasurementHoverResolved(_HoverYellowKind.NONE, None, False, None, ())

        if self._measurement_shift_pressed():
            return self._resolve_hover_shift_priority(topo, inst, px, py)

        if topo.mode == PickMode.VERTEX and topo.vertex_index is not None:
            return _MeasurementHoverResolved(
                _HoverYellowKind.VERTEX, topo, False, None, (),
            )

        if topo.mode == PickMode.EDGE and topo.edge_index is not None:
            brep_i = self._viewer.resolve_brep_edge_index(inst.part, topo.edge_index)
            part = inst.part
            if brep_i is not None:
                for vi, sp in self._vertex_picks_on_edge_endpoints(
                    inst,
                    brep_i,
                    lambda wpt: self._project_screen_for_mouse(wpt, px, py),
                ):
                    if _screen_dist(float(px), float(py), sp[0], sp[1]) <= v_thr:
                        vp = PickResult(
                            mode=PickMode.VERTEX,
                            instance_id=inst.id,
                            vertex_index=vi,
                        )
                        return _MeasurementHoverResolved(_HoverYellowKind.VERTEX, vp, False, None, ())

            pair: tuple[Point3, str] | None = None
            if brep_i is not None:
                pair = self._edge_poi_local(part, brep_i)
            if pair is None:
                poly = self._viewer.get_boundary_polyline(part, topo.edge_index)
                if poly and len(poly) >= 2:
                    mid = _polyline_midpoint_local(poly)
                    if mid is not None:
                        pair = (mid, "midpoint")
            if pair is None:
                return _MeasurementHoverResolved(_HoverYellowKind.EDGE, topo, False, None, ())
            local, _kind = pair
            w_poi = _transform_point(local, self._instance_world_matrix(inst))
            sp_poi = self._project_screen_for_mouse(w_poi, px, py)
            # Small white cross at POI (midpoint or circle center) while the edge is yellow.
            white_poi_hint = (w_poi,)

            if sp_poi is not None and _screen_dist(float(px), float(py), sp_poi[0], sp_poi[1]) <= poi_thr:
                return _MeasurementHoverResolved(
                    _HoverYellowKind.POI_ONLY,
                    None,
                    False,
                    w_poi,
                    (w_poi,),
                )

            return _MeasurementHoverResolved(
                _HoverYellowKind.EDGE,
                topo,
                False,
                None,
                white_poi_hint,
            )

        if topo.mode == PickMode.FACE and topo.face_index is not None:
            part = inst.part
            brep_fi = self._viewer.resolve_brep_face_index(part, topo.face_index)
            pair_fc = self._brep_face_planar_centroid(part, brep_fi) if brep_fi is not None else None
            if pair_fc is None:
                return _MeasurementHoverResolved(
                    _HoverYellowKind.FACE_BOUNDARY,
                    topo.model_copy(update={"measurement_face_boundary_only": True}),
                    True,
                    None,
                    (),
                )
            local, _kind = pair_fc
            w_poi = _transform_point(local, self._instance_world_matrix(inst))
            sp_poi = self._project_screen_for_mouse(w_poi, px, py)
            # Small white cross at planar centroid while the face boundary is yellow.
            white_centroid_hint = (w_poi,)
            if sp_poi is not None and _screen_dist(float(px), float(py), sp_poi[0], sp_poi[1]) <= poi_thr:
                return _MeasurementHoverResolved(
                    _HoverYellowKind.POI_ONLY,
                    None,
                    False,
                    w_poi,
                    (w_poi,),
                )
            return _MeasurementHoverResolved(
                _HoverYellowKind.FACE_BOUNDARY,
                topo.model_copy(update={"measurement_face_boundary_only": True}),
                True,
                None,
                white_centroid_hint,
            )

        return _MeasurementHoverResolved(_HoverYellowKind.NONE, None, False, None, ())

    def _suppress_topology_yellow(self, first: PickResult | None, wire: PickResult | None) -> bool:
        if first is None or wire is None:
            return False
        if getattr(wire, "measurement_poi_owner_hint", False):
            return False
        if topology_pick_key(first) == topology_pick_key(wire):
            # Same-face click-point mode: the user can anchor multiple
            # arbitrary points on one face, so keep the yellow hover
            # visible on the already-picked face (otherwise they get no
            # feedback on the second click).
            if (
                first.mode == PickMode.FACE
                and wire.mode == PickMode.FACE
                and first.pick_world_point is not None
            ):
                return False
            return True
        if wire.mode == PickMode.EDGE and first.mode in (PickMode.POI, PickMode.EDGE):
            return self._same_physical_edge(first, wire)
        if (
            wire.mode == PickMode.FACE
            and first.mode == PickMode.POI
            and first.source_face_index is not None
            and wire.face_index is not None
            and first.instance_id == wire.instance_id
            and first.source_face_index == wire.face_index
        ):
            return True
        return False

    def _same_physical_edge(self, a: PickResult, b: PickResult) -> bool:
        def key(p: PickResult) -> tuple[object, int] | None:
            if p.mode == PickMode.POI and p.source_edge_index is not None:
                return (p.instance_id, p.source_edge_index)
            if p.mode == PickMode.EDGE and p.edge_index is not None:
                return (p.instance_id, p.edge_index)
            return None

        ka, kb = key(a), key(b)
        return ka is not None and kb is not None and ka == kb

    def _pick_anchor_world(self, inst: ComponentInstance, pick: PickResult) -> Point3 | None:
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
            return _transform_point(fc.centroid, tr)
        if pick.mode == PickMode.POI and pick.source_edge_index is not None:
            brep_i = self._viewer.resolve_brep_edge_index(part, pick.source_edge_index)
            loc = self._edge_poi_local(part, brep_i) if brep_i is not None else None
            return _transform_point(loc[0], tr) if loc else None
        if pick.mode == PickMode.VERTEX and pick.vertex_index is not None:
            vi = pick.vertex_index
            if 0 <= vi < len(part.brep.vertices):
                return _transform_point(part.brep.vertices[vi].position, tr)
            return None
        if pick.mode == PickMode.FACE and pick.face_index is not None:
            # Prefer the exact ray-hit point captured at click time (lets the
            # user anchor to any point on the surface, not just the centroid).
            # Falls back to the face surface-center for picks that don't carry
            # a hit point (e.g. previously stored picks, or fallback paths).
            if pick.pick_world_point is not None:
                return pick.pick_world_point
            fi = self._viewer.resolve_brep_face_index(part, pick.face_index)
            if fi is not None and part.brep.faces[fi].centroid is not None:
                return _transform_point(part.brep.faces[fi].centroid, tr)
            return None
        return None

    def _make_poi_pick(self, inst_id: object, boundary_edge: int, poi_kind: str) -> PickResult:
        return PickResult(
            mode=PickMode.POI,
            instance_id=inst_id,
            poi_kind=poi_kind,
            source_edge_index=boundary_edge,
        )

    def _make_face_centroid_poi_pick(self, inst_id: object, face_pick_index: int) -> PickResult:
        return PickResult(
            mode=PickMode.POI,
            instance_id=inst_id,
            poi_kind="face_centroid",
            source_face_index=face_pick_index,
        )

    def _viewer_picked_world_point(self, px: int, py: int) -> Point3 | None:
        """World-space ray hit at screen ``(px, py)``, or ``None``.

        Thin wrapper around ``self._viewer.picked_world_point(px, py)`` that
        never raises; callers use the result as an optional anchor hint for
        non-POI face clicks.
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
        ``IntCurvesFace_Intersector``), which handles *any* surface
        type — planar, cylindrical, spherical, conical, swept, BSpline
        — and is fully independent of the OCC selector / AIS state.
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

    def _effective_pick_from_hr(
        self,
        hr: _MeasurementHoverResolved,
        px: int,
        py: int,
    ) -> PickResult | None:
        """Resolve click from finalized hover (must match what ``_apply_hover_visuals`` showed).

        Note: callers that need the exact 3D click point on a FACE pick (for
        anchoring outside the POI snap radius) should stamp
        :class:`PickResult.pick_world_point` after this returns — the hit
        point is captured in ``_on_measurement_pick`` while the OCC selector
        is guaranteed fresh, not here.
        """
        if hr.yellow_kind == _HoverYellowKind.VERTEX and hr.topology_for_wire is not None:
            return hr.topology_for_wire

        # Face fill hover is a separate AIS on top of the body; MoveTo may miss the part, so
        # commit the same face we showed rather than relying on pick-through.
        if hr.yellow_kind == _HoverYellowKind.FACE_BOUNDARY and hr.topology_for_wire is not None:
            tw = hr.topology_for_wire
            if tw.mode == PickMode.FACE:
                return tw.model_copy(update={"measurement_face_boundary_only": False})

        topo = self._viewer.pick_topology_priority()
        if topo is None or topo.mode == PickMode.INSTANCE:
            return None
        inst = self._find_instance(topo.instance_id)
        if inst is None:
            return None

        if hr.yellow_kind == _HoverYellowKind.POI_ONLY and hr.snap_yellow_world is not None:
            # Edge: yellow at POI means midpoint/center snap — click always commits that POI.
            if topo.mode == PickMode.EDGE and topo.edge_index is not None:
                brep_i = self._viewer.resolve_brep_edge_index(inst.part, topo.edge_index)
                loc = self._edge_poi_local(inst.part, brep_i) if brep_i is not None else None
                if loc is None:
                    return topo
                _p, kind = loc
                return self._make_poi_pick(inst.id, topo.edge_index, kind)
            # Face: ``_resolve_hover`` already chose POI_ONLY when the cursor is within the centroid
            # screen threshold — commit that centroid POI (same idea as edge midpoint / center).
            if topo.mode == PickMode.FACE and topo.face_index is not None:
                brep_fi = self._viewer.resolve_brep_face_index(inst.part, topo.face_index)
                if brep_fi is not None and self._brep_face_planar_centroid(inst.part, brep_fi) is not None:
                    return self._make_face_centroid_poi_pick(inst.id, topo.face_index)
                return topo.model_copy(update={"measurement_face_boundary_only": False})
            return topo
        return topo

    def _resolve_effective_pick(self, px: int, py: int) -> PickResult | None:
        """Geometry-only effective pick (for demotion checks; hover UI may differ after demotion)."""
        return self._effective_pick_from_hr(self._resolve_hover(px, py), px, py)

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

    def _apply_hover_visuals(self, px: int, py: int) -> None:
        hr = self._resolve_hover(px, py)
        first = getattr(self, "_measurement_first_pick", None)
        wire = hr.topology_for_wire
        if (
            wire is not None
            and wire.mode == PickMode.FACE
            and getattr(wire, "measurement_face_boundary_only", False)
            and not getattr(wire, "measurement_poi_owner_hint", False)
        ):
            wire = wire.model_copy(update={"measurement_face_boundary_only": False})
        if hr.yellow_kind == _HoverYellowKind.POI_ONLY and hr.snap_yellow_world is not None:
            if first is not None:
                pr = self._resolve_effective_pick(px, py)
                if pr is not None and topology_pick_key(first) == topology_pick_key(pr):
                    hr = _MeasurementHoverResolved(
                        _HoverYellowKind.NONE, None, False, None, hr.snap_white_worlds,
                    )
        if hr.yellow_kind == _HoverYellowKind.VERTEX and first is not None and hr.topology_for_wire:
            pr = self._resolve_effective_pick(px, py)
            if pr is not None and topology_pick_key(first) == topology_pick_key(pr):
                hr = _MeasurementHoverResolved(
                    _HoverYellowKind.NONE, None, False, None, (),
                )
        suppress = self._suppress_topology_yellow(first, wire)
        if suppress:
            wire = None

        self._viewer.set_hover_highlight(wire)

        h = self._config.viewer.highlight
        if hr.yellow_kind == _HoverYellowKind.POI_ONLY and hr.snap_yellow_world is not None:
            self._viewer.set_snap_hover_and_points(
                hr.snap_yellow_world,
                [],
                None,
                hover_match_vertex_cross=True,
            )
        elif hr.snap_white_worlds:
            self._viewer.set_snap_hover_and_points(
                None,
                [],
                list(hr.snap_white_worlds),
                alt_arm_px=float(h.measurement_poi_marker_arm_px),
                alt_line_px=max(2.0, float(h.vertex_marker_arm_width_px)),
            )
        else:
            self._viewer.set_snap_hover_and_points(None, [], None)

        self._measurement_visual_hr = hr

    def _on_measurement_pick(self, px: int, py: int) -> None:
        # Face fill + POI crosses sit above the body; clear them before MoveTo so picking matches the part.
        self._viewer.clear_transient_topology_hover_for_pick()

        # Click-on-dimension: when no pick is in progress and the click lands on an
        # existing committed measurement, make it the *active* measurement (reflected
        # in the side panel) — projection changes now come from the panel radio, not
        # from cycling via the click. We still consume the click so the user's
        # selection is stable while mid-dim clicking.
        state = getattr(self, "_measurement_pick_state", MeasurementPickState.IDLE)
        if state == MeasurementPickState.IDLE:
            hit_test = getattr(self._viewer, "hit_test_committed_measurement", None)
            if hit_test is not None:
                hit_id = hit_test(float(px), float(py))
                if hit_id is not None:
                    activate = getattr(self, "_activate_measurement", None)
                    if activate is not None:
                        activate(hit_id)
                    self._apply_hover_visuals(px, py)
                    return

        self._viewer.sync_ais_pick_at(px, py)
        # Snapshot the picked 3D hit while overlays are cleared + selector
        # is fresh from ``sync_ais_pick_at``. Keep it as a fallback for the
        # non-planar face case; analytic ray-plane intersection (below) is
        # preferred for planar faces because it's independent of AIS state.
        fallback_hit = self._viewer_picked_world_point(px, py)
        self._apply_hover_visuals(px, py)
        eff = self._effective_pick_from_hr(self._measurement_visual_hr, px, py)
        # For FACE clicks outside the POI snap radius: stamp the exact 3D
        # click on the surface so the anchor (and green cross) lands where
        # the user clicked, not at the face centroid. Prefer analytic
        # ray-plane intersection (fully independent of OCC selector/AIS
        # state); fall back to the pre-overlay selector hit for curved
        # faces where we don't have an analytic surface.
        if (
            eff is not None
            and eff.mode == PickMode.FACE
            and eff.pick_world_point is None
        ):
            face_hit_world = self._face_ray_hit_world(eff, px, py)
            if face_hit_world is None:
                face_hit_world = fallback_hit
            if face_hit_world is not None:
                eff = eff.model_copy(update={"pick_world_point": face_hit_world})
        if eff is None or eff.mode == PickMode.INSTANCE:
            prev_state = getattr(self, "_measurement_pick_state", MeasurementPickState.IDLE)
            t = transition_measurement_pick(prev_state, MeasurementPickEvent.CLICK_EMPTY)
            self._measurement_pick_state = t.new_state
            # Empty click signals the user has moved on — close any
            # 3-point promote window so the next *vertex* pick starts a
            # fresh measurement instead of replacing the distance.
            self._clear_three_point_angle_candidate()
            if t.new_state == MeasurementPickState.IDLE:
                self._measurement_first_pick = None
                clear_completed = prev_state == MeasurementPickState.FIRST_SELECTED or (
                    prev_state == MeasurementPickState.IDLE
                    and len(getattr(self, "_measurement_shown_anchors", []) or []) >= 2
                )
                if clear_completed:
                    self._measurement_shown_anchors = []
                    self._refresh_measurement_anchors()
            self._apply_hover_visuals(px, py)
            self._notify_measurement_panel()
            return

        state = getattr(self, "_measurement_pick_state", MeasurementPickState.IDLE)
        first = getattr(self, "_measurement_first_pick", None)

        if state == MeasurementPickState.IDLE:
            # 3-point angle upgrade: if the most recent committed dim was a
            # vertex–vertex distance and *eff* is another point-pick, replace
            # the distance with a 3-point angle (apex = the 2nd vertex). The
            # attempt is consumed either way — failing cases (not a point
            # pick / collinear / same anchor / etc.) fall through to normal
            # single-pick handling below.
            if self._try_promote_to_three_point_angle(eff):
                self._measurement_shown_anchors = []
                self._measurement_first_pick = None
                self._refresh_measurement_anchors()
                self._apply_hover_visuals(px, py)
                self._notify_measurement_panel()
                return

            self._measurement_first_pick = eff
            self._measurement_shown_anchors = [eff]
            self._measurement_pick_state = transition_measurement_pick(
                state, MeasurementPickEvent.CLICK_FIRST_ANCHOR,
            ).new_state
            # Optional edge-preview hook: if the first pick is a supported
            # single-edge measurement (line / arc / circle) the panel mixin
            # provisions an ephemeral preview dim. Any other pick flavour
            # (vertex, POI, face, freeform edge) leaves this a no-op and the
            # user continues to the normal two-pick distance flow.
            start_preview = getattr(self, "_maybe_begin_edge_preview", None)
            if start_preview is not None:
                try:
                    start_preview(eff)
                except (AttributeError, TypeError, RuntimeError):
                    log.debug("edge-preview start failed", exc_info=True)
        elif state == MeasurementPickState.FIRST_SELECTED and first is not None:
            if self._replace_first_poi_same_edge(first, eff):
                self._measurement_pick_state = transition_measurement_pick(
                    state, MeasurementPickEvent.REPLACE_FIRST_ANCHOR,
                ).new_state
                self._measurement_first_pick = eff
                self._measurement_shown_anchors = [eff]
            elif not self._measurement_picks_same_anchor(first, eff):
                t = transition_measurement_pick(
                    state, MeasurementPickEvent.CLICK_SECOND_ANCHOR_COMPLETE,
                )
                if t.emit_measurement_pair:
                    self._commit_distance_measurement(first, eff)
                self._measurement_shown_anchors = []
                self._measurement_first_pick = None
                self._measurement_pick_state = t.new_state

        self._refresh_measurement_anchors()
        self._apply_hover_visuals(px, py)
        self._notify_measurement_panel()

    def _notify_measurement_panel(self) -> None:
        """Ask the panel mixin to repaint if it's mixed in. No-op otherwise.

        We call this after every state-change in the pick flow; the panel mixin is
        optional (the measurement flow works without it) so we gate on ``hasattr``.
        """
        fn = getattr(self, "_update_measurement_panel", None)
        if fn is not None:
            fn()

    def _replace_first_poi_same_edge(self, first: PickResult, new_pick: PickResult) -> bool:
        if first.mode != PickMode.EDGE or new_pick.mode != PickMode.POI:
            return False
        return self._same_physical_edge(first, new_pick)

    def _ensure_committed_measurements(self) -> dict:
        d = getattr(self, "_committed_measurements", None)
        if d is None:
            d = {}
            self._committed_measurements = d
        return d

    @staticmethod
    def _measurement_picks_same_anchor(a: PickResult, b: PickResult) -> bool:
        """True when *a* and *b* commit the same measurement anchor.

        Topology equality alone isn't enough for FACE picks with an
        explicit ``pick_world_point`` — two clicks on the *same* face
        at *different* surface points are two different anchors (the
        user wants a distance between two arbitrary points on one
        face). For all other pick flavours the legacy
        ``topology_pick_key`` equality remains the truth.
        """
        if topology_pick_key(a) != topology_pick_key(b):
            return False
        if (
            a.mode == PickMode.FACE
            and b.mode == PickMode.FACE
            and a.pick_world_point is not None
            and b.pick_world_point is not None
        ):
            p1, p2 = a.pick_world_point, b.pick_world_point
            dx = float(p1[0]) - float(p2[0])
            dy = float(p1[1]) - float(p2[1])
            dz = float(p1[2]) - float(p2[2])
            # 1 µm in mm — far below any visible click resolution, avoids
            # double-commit on genuinely duplicated pixel clicks.
            return (dx * dx + dy * dy + dz * dz) ** 0.5 <= 1e-3
        return True

    @staticmethod
    def _is_point_pick(pick: PickResult | None) -> bool:
        """True when *pick* resolves to a single world point.

        Qualifies for 3-point angles:

        * ``VERTEX`` — analytic vertex position.
        * ``POI`` — edge midpoint / circle centre / face surface-centre.
        * ``FACE`` with ``pick_world_point`` — arbitrary surface point
          captured at click time (any face type).

        Edge picks and plain face picks (no captured hit) don't qualify
        because their anchors are nearest-point computations that depend
        on the *other* pick, not on their own geometry.
        """
        if pick is None:
            return False
        if pick.mode in (PickMode.VERTEX, PickMode.POI):
            return True
        return pick.mode == PickMode.FACE and pick.pick_world_point is not None

    def _clear_three_point_angle_candidate(self) -> None:
        """Drop the "promote to 3-point angle" window, if any.

        Called whenever the user takes an action that's incompatible with
        upgrading the most recent vertex–vertex distance into an angle
        (Clear / Pin, mode deactivate, committing a different dim, etc.).
        """
        if getattr(self, "_three_point_angle_candidate", None) is not None:
            self._three_point_angle_candidate = None

    def _set_three_point_angle_candidate_if_applicable(
        self,
        ref1: PickResult,
        world1: Point3,
        ref2: PickResult,
        world2: Point3,
        measurement_id: UUID,
    ) -> None:
        """Record that the just-committed distance is eligible for 3-point upgrade.

        The candidate is consumed on the next user pick: a point-pick
        (vertex / POI) on a fresh location promotes the distance into a
        3-point angle with *ref2*'s world point as the apex; any other pick
        (or empty click, or panel action) simply clears the window and
        leaves the distance as a normal committed dim.
        """
        if self._is_point_pick(ref1) and self._is_point_pick(ref2):
            self._three_point_angle_candidate = (
                measurement_id, ref1, world1, ref2, world2,
            )
        else:
            self._clear_three_point_angle_candidate()

    def _format_distance_mm(self, value_mm: float) -> str:
        """Human-readable distance label (mm).

        Uses the user's panel precision when the panel mixin is active (so the 3D
        label always matches the side-panel readout). Falls back to the adaptive
        2-4 decimal format when the panel isn't in play.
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

    def _try_commit_angle_measurement(
        self, ref1: PickResult, ref2: PickResult,
    ) -> Measurement | None:
        """If *ref1* and *ref2* are both straight, non-parallel line edges, commit an angle.

        Returns the new :class:`Measurement` on success or ``None`` if the
        pair doesn't qualify (caller falls back to the distance pipeline).
        The non-parallel check lives in the domain helper — it returns
        ``None`` for both "not two straight lines" and "parallel within
        tolerance", which is exactly what we want.
        """
        resolved1 = self._resolve_edge_for_pick(ref1)
        resolved2 = self._resolve_edge_for_pick(ref2)
        if resolved1 is None or resolved2 is None:
            return None
        edge1, mat1 = resolved1
        edge2, mat2 = resolved2
        if (
            getattr(edge1, "curve_type", None) != CurveType.LINE
            or getattr(edge2, "curve_type", None) != CurveType.LINE
        ):
            return None
        # Representative world points for each edge (typically the segment
        # midpoint) — used both as the "hint" for direction orientation and
        # for sizing the arc radius.
        hint1 = self._edge_seed_world_point(ref1)
        hint2 = self._edge_seed_world_point(ref2)
        if hint1 is None or hint2 is None:
            return None

        from robotics_olp.domain.services.line_angle import line_angle_info
        info = line_angle_info(edge1, mat1, hint1, edge2, mat2, hint2)
        if info is None:
            return None

        return self._commit_angle_measurement(ref1, ref2, info, hint1, hint2)

    def _commit_angle_measurement(
        self,
        ref1: PickResult,
        ref2: PickResult,
        info: "LineAngleInfo",  # noqa: F821  (string-annotated to avoid top-level import cycle)
        hint1_world: Point3,
        hint2_world: Point3,
    ) -> Measurement | None:
        """Create the ANGLE :class:`Measurement` and hand the visual to the viewer.

        Mirrors the distance commit path's teardown / pin-clear semantics so
        angle and distance dims interoperate cleanly (e.g. a live edge
        preview is torn down, a previous unpinned dim is replaced).
        Stores both the MIN and MAX values on the Measurement so the panel
        can switch between them without re-computing the geometry.
        """
        tear_preview = getattr(self, "_tear_down_edge_preview", None)
        if tear_preview is not None:
            try:
                tear_preview()
            except (AttributeError, TypeError, RuntimeError):
                log.debug("edge-preview teardown failed", exc_info=True)

        self._clear_unpinned_committed_measurements()

        import math as _math
        min_deg = _math.degrees(info.angle_min_rad)
        max_deg = _math.degrees(info.angle_max_rad)

        m = Measurement(
            ref1=ref1,
            ref2=ref2,
            values=(
                MeasurementValue(
                    type=MeasurementType.ANGLE,
                    value=float(min_deg),
                    unit=MeasurementUnit.DEG,
                    method=MeasurementMethod.MIN,
                ),
                MeasurementValue(
                    type=MeasurementType.ANGLE,
                    value=float(max_deg),
                    unit=MeasurementUnit.DEG,
                    method=MeasurementMethod.MAX,
                ),
            ),
        )
        self._ensure_committed_measurements()[m.id] = m

        label = self._format_angle_label(min_deg, MeasurementMethod.MIN)
        anchors = [(ref1, hint1_world), (ref2, hint2_world)]
        add_angle = getattr(self._viewer, "add_angle_measurement", None)
        if add_angle is None:
            log.info(
                "commit skipped: viewer has no add_angle_measurement "
                "(angle measurement requires updated viewer)",
            )
            return None
        add_angle(
            m.id,
            info.apex,
            info.dir1,
            info.dir2,
            info.normal,
            info.angle_min_rad,
            info.angle_max_rad,
            label,
            hint1_world,
            hint2_world,
            MeasurementMethod.MIN,
            anchors,
            info.foot1,
            info.foot2,
        )
        log.info("Angle committed: %s = %s", m.id, label)
        # Angle dims don't feed into the 3-point upgrade flow — the
        # candidate window was for the previous *distance* dim.
        self._clear_three_point_angle_candidate()
        on_committed = getattr(self, "_on_measurement_committed", None)
        if on_committed is not None:
            on_committed(m.id)
        return m

    def _try_promote_to_three_point_angle(self, new_pick: PickResult) -> bool:
        """Upgrade the most-recent vertex–vertex distance into a 3-point angle.

        Consumes ``_three_point_angle_candidate`` (cleared either way):

        * **Upgrade succeeds** — the stored distance is removed and a fresh
          3-point angle dim is committed with the stored picks as the outer
          legs and the second stored pick as the apex. Returns ``True`` so
          the pick handler skips the normal first-pick flow.
        * **Upgrade rejected** — candidate is cleared and the caller falls
          through to standard single-pick handling. Reasons for rejection:
          *new_pick* isn't a point-pick; it's the same physical anchor as
          pick 1 or 2; the three anchors are collinear; the stored dim has
          been removed from the committed set in the meantime; or the
          candidate points can't be resolved to world coords.
        """
        candidate = getattr(self, "_three_point_angle_candidate", None)
        # Always consume the window: a non-upgrading pick still means the
        # user has moved on past the 3-point opportunity.
        self._three_point_angle_candidate = None
        if candidate is None:
            return False
        if not self._is_point_pick(new_pick):
            return False

        stored_id, ref1, world1, ref2, world2 = candidate
        # Same-anchor guard: picking the same physical point twice doesn't
        # form a leg. Uses ``_measurement_picks_same_anchor`` so face picks
        # at different surface points on the same face count as distinct
        # anchors (topology key alone would conflate them).
        if (
            self._measurement_picks_same_anchor(new_pick, ref1)
            or self._measurement_picks_same_anchor(new_pick, ref2)
        ):
            return False

        # Resolve the new pick's world point via the same path the rest of
        # the pipeline uses (handles vertex, edge-POI, and face-POI alike).
        inst = self._find_instance(new_pick.instance_id)
        if inst is None:
            return False
        world3 = self._pick_anchor_world(inst, new_pick)
        if world3 is None:
            return False

        # Stored distance may have been removed (e.g. panel Clear fired
        # between the 2nd and 3rd click); in that case there's nothing to
        # upgrade — start a fresh single-pick flow instead.
        committed = self._ensure_committed_measurements()
        if stored_id not in committed:
            return False

        from robotics_olp.domain.services.line_angle import three_point_angle_info
        info = three_point_angle_info(world1, world2, world3)
        if info is None:
            # Collinear or degenerate — distance reading was already the
            # right answer. Keep it; caller proceeds as a normal first pick.
            return False

        # Drop the now-stale distance (both the domain entry and the
        # viewer visual) before committing the new angle so we don't leave
        # a ghost line alongside the arc.
        committed.pop(stored_id, None)
        pinned: set[UUID] | None = getattr(self, "_pinned_measurement_ids", None)
        if pinned is not None:
            pinned.discard(stored_id)
        remove = getattr(self._viewer, "remove_measurement", None)
        if remove is not None:
            remove(stored_id)

        committed_angle = self._commit_three_point_angle_measurement(
            ref1, world1, ref2, world2, new_pick, world3, info,
        )
        return committed_angle is not None

    def _commit_three_point_angle_measurement(
        self,
        ref1: PickResult,
        world1: Point3,
        ref_apex: PickResult,
        world_apex: Point3,
        ref3: PickResult,
        world3: Point3,
        info: "LineAngleInfo",  # noqa: F821
    ) -> Measurement | None:
        """Commit a 3-anchor angle dim with *ref_apex* as the vertex of the angle.

        Mirrors :meth:`_commit_angle_measurement` but stores all three
        anchors (``ref1`` / ``ref_apex`` / ``ref3`` → model ``ref1`` /
        ``ref2`` / ``ref3``) and uses the vertex world points themselves
        as the viewer's "hints". Because ``info.foot1 == info.foot2 ==
        apex`` for the coplanar-three-point case, the viewer's existing
        angle-extension pass will draw a support line from each outer
        vertex toward the arc endpoint — no new visual code needed.
        """
        tear_preview = getattr(self, "_tear_down_edge_preview", None)
        if tear_preview is not None:
            try:
                tear_preview()
            except (AttributeError, TypeError, RuntimeError):
                log.debug("edge-preview teardown failed", exc_info=True)

        self._clear_unpinned_committed_measurements()

        import math as _math
        min_deg = _math.degrees(info.angle_min_rad)
        max_deg = _math.degrees(info.angle_max_rad)

        m = Measurement(
            ref1=ref1,
            ref2=ref_apex,
            ref3=ref3,
            values=(
                MeasurementValue(
                    type=MeasurementType.ANGLE,
                    value=float(min_deg),
                    unit=MeasurementUnit.DEG,
                    method=MeasurementMethod.MIN,
                ),
                MeasurementValue(
                    type=MeasurementType.ANGLE,
                    value=float(max_deg),
                    unit=MeasurementUnit.DEG,
                    method=MeasurementMethod.MAX,
                ),
            ),
        )
        self._ensure_committed_measurements()[m.id] = m

        label = self._format_angle_label(min_deg, MeasurementMethod.MIN)
        # Three anchor crosses: outer leg 1, apex, outer leg 2. They're
        # rendered by the viewer's existing anchor-overlay pass.
        anchors = [(ref1, world1), (ref_apex, world_apex), (ref3, world3)]
        add_angle = getattr(self._viewer, "add_angle_measurement", None)
        if add_angle is None:
            log.info(
                "commit skipped: viewer has no add_angle_measurement "
                "(3-point angle requires updated viewer)",
            )
            return None
        add_angle(
            m.id,
            info.apex,
            info.dir1,
            info.dir2,
            info.normal,
            info.angle_min_rad,
            info.angle_max_rad,
            label,
            world1,   # hint1 — outer vertex on leg 1
            world3,   # hint2 — outer vertex on leg 2
            MeasurementMethod.MIN,
            anchors,
            info.foot1,
            info.foot2,
            True,     # is_three_point — support legs run all the way to apex
        )
        log.info("3-point angle committed: %s = %s", m.id, label)
        self._clear_three_point_angle_candidate()
        on_committed = getattr(self, "_on_measurement_committed", None)
        if on_committed is not None:
            on_committed(m.id)
        return m

    def _format_angle_label(
        self, value_deg: float, method: MeasurementMethod,
    ) -> str:
        """Format an angle label for the 3D scene and the side panel.

        Uses the panel-selected precision when available so the degree
        readout matches the distance readout's decimal count. No "MIN:" /
        "MAX:" prefix — the distinguishing information is already visible
        via the arc geometry (MIN → acute arc, MAX → obtuse arc).
        """
        decimals = getattr(self, "_measurement_panel_precision", None)
        d = max(0, min(8, int(decimals))) if decimals is not None else 2
        return f"{float(value_deg):.{d}f}\u00b0"

    def _commit_distance_measurement(
        self, ref1: PickResult, ref2: PickResult,
    ) -> Measurement | None:
        """Resolve world anchors, compute distance, store :class:`Measurement`, draw dimension.

        Enforces the "one measurement on screen at a time" policy: before committing the
        new dimension we drop **all** previously committed measurements (domain dict +
        viewer displays). If the user needs multiple dimensions at once we can revisit,
        but for now this keeps the interaction clean — click two points → see a dim,
        click again somewhere new → replace it.

        Two straight non-parallel line edges are routed to the angle path
        (:meth:`_commit_angle_measurement`) instead — for that case the
        angle is a more informative readout than the 3D closest-pair
        distance, and the visual (arc-with-arrows) differs from a linear
        dimension.
        """
        angle_measurement = self._try_commit_angle_measurement(ref1, ref2)
        if angle_measurement is not None:
            return angle_measurement
        # All anchor resolution (fixed picks + edge-nearest-point +
        # edge↔edge ping-pong) is delegated to :meth:`_anchors_for_method`
        # so the commit path and the later projection-change path produce
        # identical anchors for the same method. Commit always starts in
        # FREE mode; projection is changed afterwards via the panel radios.
        anchors = self._anchors_for_method(ref1, ref2, MeasurementMethod.FREE)
        if anchors is None:
            log.info(
                "commit skipped: anchor without world point (ref1=%s, ref2=%s)",
                ref1.mode, ref2.mode,
            )
            return None
        w1, w2 = anchors
        # If the panel mixin has an ephemeral edge preview on display, tear it
        # down here so the incoming committed distance replaces it cleanly
        # (otherwise the preview's radial / length visual lingers alongside
        # the new distance line).
        tear_preview = getattr(self, "_tear_down_edge_preview", None)
        if tear_preview is not None:
            try:
                tear_preview()
            except (AttributeError, TypeError, RuntimeError):
                log.debug("edge-preview teardown failed", exc_info=True)
        dx = float(w2[0]) - float(w1[0])
        dy = float(w2[1]) - float(w1[1])
        dz = float(w2[2]) - float(w1[2])
        dist_mm = (dx * dx + dy * dy + dz * dz) ** 0.5

        # Pinned measurements survive the pre-commit clear; everything else is
        # removed so the "one measurement on screen at a time" policy still holds
        # for unpinned dims.
        self._clear_unpinned_committed_measurements()

        m = Measurement(
            ref1=ref1,
            ref2=ref2,
            values=(
                MeasurementValue(
                    type=MeasurementType.DISTANCE,
                    value=float(dist_mm),
                    unit=MeasurementUnit.MM,
                ),
            ),
        )
        self._ensure_committed_measurements()[m.id] = m
        label = self._format_distance_mm(dist_mm)
        anchors = [(ref1, w1), (ref2, w2)]
        self._viewer.add_distance_measurement(m.id, w1, w2, label, anchors)
        log.info("Measurement committed: %s = %s", m.id, label)
        # Open the "promote to 3-point angle" window when both picks are
        # point-anchors (vertex / POI). A follow-up point-pick elsewhere
        # will replace this distance with an angle dim instead of starting
        # a brand-new measurement. The window is implicitly closed on any
        # other user action (see ``_clear_three_point_angle_candidate``).
        self._set_three_point_angle_candidate_if_applicable(ref1, w1, ref2, w2, m.id)
        on_committed = getattr(self, "_on_measurement_committed", None)
        if on_committed is not None:
            on_committed(m.id)
        return m

    def _edge_seed_world_point(self, edge_pick: PickResult) -> Point3 | None:
        """World-space "representative point" for an edge pick.

        Used to seed the edge↔edge nearest-point-pair iteration in
        :meth:`_commit_distance_measurement`. Prefers the BRep edge's
        ``mid_point`` (populated for every edge the kernel tessellates);
        falls back to the midpoint of the polyline endpoints if ``mid_point``
        is missing, and returns ``None`` if neither is available.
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
            return _transform_point(edge.mid_point, tr)
        poly = getattr(edge, "polyline", None)
        if poly and len(poly) >= 2:
            a, b = poly[0], poly[-1]
            mid_local = (
                0.5 * (float(a[0]) + float(b[0])),
                0.5 * (float(a[1]) + float(b[1])),
                0.5 * (float(a[2]) + float(b[2])),
            )
            return _transform_point(mid_local, tr)
        return None

    def _resolve_edge_for_pick(
        self, edge_pick: PickResult,
    ) -> tuple[object, np.ndarray] | None:
        """Resolve ``(brep_edge, world_matrix)`` for an edge pick, or ``None``.

        Shared plumbing for :meth:`_nearest_point_on_edge_pick` and
        :meth:`_nearest_point_on_edge_pick_by_axis` — both need the same
        instance / BRep / world-matrix resolution; keeping it in one place
        means the two nearest-point flavours can't drift apart.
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
        """World point on the edge of *edge_pick* closest to *target_world*, or ``None``.

        Wraps the domain helper so callers don't need to care about resolving the
        instance, grabbing the BRep edge, or applying the world matrix. Returns
        ``None`` for picks that aren't edges or for edges whose polyline is empty.
        """
        resolved = self._resolve_edge_for_pick(edge_pick)
        if resolved is None:
            return None
        edge, mat = resolved
        # Local import so the domain service stays an optional dependency of
        # the UI layer (and so the import cost only applies when an edge is
        # actually being measured).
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
        measurement to ``PROJECTED_X/Y/Z``. The anchor slides to the point
        on the edge whose axial coordinate matches the other feature's as
        closely as possible (ties broken by 3D proximity).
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

        * ``FREE`` — reuses the 3D-min logic from
          :meth:`_commit_distance_measurement` (fixed-point picks keep their
          anchor; edge picks project onto the nearest 3D point on the curve;
          edge↔edge picks ping-pong toward the closest-pair).
        * ``PROJECTED_X/Y/Z`` — for edge picks, slides the anchor along the
          edge to minimise the axial distance (the user-visible projected
          distance). Edge↔edge does the same ping-pong, but each pass uses
          :meth:`_nearest_point_on_edge_pick_by_axis` instead of the 3D
          nearest-point so the pair converges to the axial minimum.

        Returns ``None`` when an anchor can't be resolved (missing instance,
        empty polyline, etc.).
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

        # Both picks are edges — ping-pong nearest-point until the anchor
        # pair stops moving. Same cap / convergence tolerance as the 3D
        # edge↔edge path in :meth:`_commit_distance_measurement`.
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

    def _clear_unpinned_committed_measurements(self) -> None:
        """Remove committed measurements that aren't in ``_pinned_measurement_ids``.

        The panel mixin owns the pin set; if it isn't mixed in we fall back to the
        full clear so existing "one-at-a-time" behaviour is preserved.
        """
        pinned: set[UUID] | None = getattr(self, "_pinned_measurement_ids", None)
        committed = self._ensure_committed_measurements()
        # If the 3-point promote window points at a measurement that's
        # about to be wiped, close the window — otherwise the next point
        # pick would try to replace a non-existent distance.
        candidate = getattr(self, "_three_point_angle_candidate", None)
        if candidate is not None:
            stored_id = candidate[0]
            if not pinned or stored_id not in pinned:
                self._three_point_angle_candidate = None
        if not pinned:
            self._clear_committed_measurements()
            return
        viewer = self._viewer
        for mid in list(committed.keys()):
            if mid in pinned:
                continue
            committed.pop(mid, None)
            remove = getattr(viewer, "remove_measurement", None)
            if remove is not None:
                remove(mid)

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

    def _format_measurement_label(
        self, value_mm: float, method: MeasurementMethod,
    ) -> str:
        """Format the on-screen dim label, prefixing the projection axis when relevant.

        * FREE → ``"81.146 mm"`` (no prefix — the 3D direct distance).
        * PROJECTED_X/Y/Z → ``"X: 81.146 mm"`` etc., so the user can tell at a glance
          which axis the collapsed value belongs to.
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
        """Advance *measurement_id*'s projection FREE → X → Y → Z → FREE and redraw.

        Viewer owns the cycle order + display rebuild; controller is responsible for
        recomputing the projected distance and formatting the new label so the text
        stays consistent with :meth:`_format_distance_mm`.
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

    def _clear_committed_measurements(self) -> None:
        """Drop all committed measurements (dict + viewer). Call on model load, not mode toggle."""
        self._committed_measurements = {}
        if hasattr(self._viewer, "clear_measurements"):
            self._viewer.clear_measurements()

    def _on_measurement_hover(self, px: int, py: int) -> None:
        self._apply_hover_visuals(px, py)

    def _on_measurement_hover_clear(self) -> None:
        self._viewer.set_hover_highlight(None)
        self._viewer.set_snap_hover_and_points(None, [], None)

    def _reset_measurement_interaction(self) -> None:
        st = getattr(self, "_measurement_pick_state", MeasurementPickState.IDLE)
        self._measurement_pick_state = transition_measurement_pick(
            st, MeasurementPickEvent.DEACTIVATE_MODE,
        ).new_state
        self._measurement_first_pick = None
        self._measurement_shown_anchors = []
        # Interaction reset closes any outstanding 3-point promote window
        # — either the user left measure mode, hit Clear, or dropped a
        # mid-pick sequence, none of which should silently upgrade later.
        self._clear_three_point_angle_candidate()
        self._viewer.clear_measurement_anchor_highlights()
        self._viewer.set_snap_hover_and_points(None, [], None)
        self._viewer.set_hover_highlight(None)
        self._measurement_prev_shift = False

    def _on_hover(self, px: int, py: int) -> None:
        if getattr(self, "_measurement_mode_active", False):
            now = time.monotonic()
            shift = self._measurement_shift_pressed()
            prev_shift = getattr(self, "_measurement_prev_shift", False)
            shift_changed = shift != prev_shift
            if (
                not shift_changed
                and now - getattr(self, "_measurement_hover_time", 0) < self._HOVER_INTERVAL_S
            ):
                return
            self._measurement_prev_shift = shift
            self._measurement_hover_time = now
            self._on_measurement_hover(px, py)
        else:
            super()._on_hover(px, py)

    def _on_pick(self, px: int, py: int) -> None:
        if getattr(self, "_measurement_mode_active", False):
            self._on_measurement_pick(px, py)
        else:
            super()._on_pick(px, py)

    def _on_hover_clear(self) -> None:
        if getattr(self, "_measurement_mode_active", False):
            self._on_measurement_hover_clear()
        else:
            super()._on_hover_clear()
