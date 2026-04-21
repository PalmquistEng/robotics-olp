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
    """Geometric midpoint for a 2-point edge; otherwise sample at chain mid index."""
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
    return poly[n // 2]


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
        """SHIFT held: prefer POI for edge (midpoint / arc center) or planar face centroid (single hover)."""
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

    def _effective_pick_from_hr(
        self,
        hr: _MeasurementHoverResolved,
        px: int,
        py: int,
    ) -> PickResult | None:
        """Resolve click from finalized hover (must match what ``_apply_hover_visuals`` showed)."""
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
        self._apply_hover_visuals(px, py)
        eff = self._effective_pick_from_hr(self._measurement_visual_hr, px, py)
        if eff is None or eff.mode == PickMode.INSTANCE:
            prev_state = getattr(self, "_measurement_pick_state", MeasurementPickState.IDLE)
            t = transition_measurement_pick(prev_state, MeasurementPickEvent.CLICK_EMPTY)
            self._measurement_pick_state = t.new_state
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
            self._measurement_first_pick = eff
            self._measurement_shown_anchors = [eff]
            self._measurement_pick_state = transition_measurement_pick(
                state, MeasurementPickEvent.CLICK_FIRST_ANCHOR,
            ).new_state
        elif state == MeasurementPickState.FIRST_SELECTED and first is not None:
            if self._replace_first_poi_same_edge(first, eff):
                self._measurement_pick_state = transition_measurement_pick(
                    state, MeasurementPickEvent.REPLACE_FIRST_ANCHOR,
                ).new_state
                self._measurement_first_pick = eff
                self._measurement_shown_anchors = [eff]
            elif topology_pick_key(first) != topology_pick_key(eff):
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

    def _commit_distance_measurement(
        self, ref1: PickResult, ref2: PickResult,
    ) -> Measurement | None:
        """Resolve world anchors, compute distance, store :class:`Measurement`, draw dimension.

        Enforces the "one measurement on screen at a time" policy: before committing the
        new dimension we drop **all** previously committed measurements (domain dict +
        viewer displays). If the user needs multiple dimensions at once we can revisit,
        but for now this keeps the interaction clean — click two points → see a dim,
        click again somewhere new → replace it.
        """
        inst1 = self._find_instance(ref1.instance_id)
        inst2 = self._find_instance(ref2.instance_id)
        if inst1 is None or inst2 is None:
            log.debug("commit: missing instance for ref1=%s ref2=%s", ref1, ref2)
            return None
        w1 = self._pick_anchor_world(inst1, ref1)
        w2 = self._pick_anchor_world(inst2, ref2)
        if w1 is None or w2 is None:
            # For point-to-point MVP we need two world-resolvable anchors
            # (edge picks have no single world point; user should refine via SHIFT+POI).
            log.info(
                "commit skipped: anchor without world point (ref1=%s world=%s, ref2=%s world=%s)",
                ref1.mode, w1, ref2.mode, w2,
            )
            return None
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
        on_committed = getattr(self, "_on_measurement_committed", None)
        if on_committed is not None:
            on_committed(m.id)
        return m

    def _clear_unpinned_committed_measurements(self) -> None:
        """Remove committed measurements that aren't in ``_pinned_measurement_ids``.

        The panel mixin owns the pin set; if it isn't mixed in we fall back to the
        full clear so existing "one-at-a-time" behaviour is preserved.
        """
        pinned: set[UUID] | None = getattr(self, "_pinned_measurement_ids", None)
        committed = self._ensure_committed_measurements()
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
