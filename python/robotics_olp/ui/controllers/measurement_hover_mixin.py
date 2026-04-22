"""Hover resolution + yellow / white highlight selection for measure mode.

Owns the hover "resolved" dataclass, yellow-target priority rules
(incl. SHIFT = POI-preferred), suppression of hover over the
already-picked anchor, and the visual application pass.

Paired with :class:`MeasurementAnchorsMixin` (world-point resolution)
and :class:`MeasurementCommitMixin` (distance / angle commit); all
three are composed by :class:`MeasurementMixin`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.brep_model import CurveType
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.infrastructure.occ_viewer.viewer_constants import topology_pick_key
from robotics_olp.ui.controllers.measurement_geometry import (
    polyline_midpoint_local,
    screen_dist,
    transform_point,
)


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


class MeasurementHoverMixin:
    """Hover priority / visuals for measure mode. See module docstring."""

    # BRep / POI helpers used by hover resolution (also used by anchor
    # resolution — kept here because their primary consumer is hover).

    def _project_screen_for_mouse(
        self, pt: Point3, px: int, py: int,
    ) -> tuple[float, float] | None:
        """World → screen in Qt mouse-coord space (OCC Y may be flipped)."""
        r = self._viewer.project_world_to_screen(pt)
        if r is None:
            return None
        h = float(self._viewer._height)  # noqa: SLF001
        flipped = (float(r[0]), float(h - r[1]))
        raw = (float(r[0]), float(r[1]))
        d1 = screen_dist(float(px), float(py), flipped[0], flipped[1])
        d2 = screen_dist(float(px), float(py), raw[0], raw[1])
        return flipped if d1 <= d2 else raw

    def _brep_face_surface_center(
        self, part: object, brep_face_index: int,
    ) -> tuple[Point3, str] | None:
        """Part-local surface-centre POI (UV midpoint) for *brep_face_index*, else ``None``.

        Eligibility is pre-decided at extraction time: ``face.centroid``
        is populated only for faces where the UV midpoint is a
        meaningful surface-centre (planar, or curved with neither U/V
        spanning a full period). Full-revolution analytic faces get no
        POI here.
        """
        brep = getattr(part, "brep", None)
        if brep is None or brep_face_index < 0 or brep_face_index >= len(brep.faces):
            return None
        f = brep.faces[brep_face_index]
        if f.centroid is None:
            return None
        return f.centroid, "face_centroid"

    def _brep_edge_circular(self, part: object, brep_edge_index: int) -> bool:
        brep = getattr(part, "brep", None)
        if brep is None or brep_edge_index < 0 or brep_edge_index >= len(brep.edges):
            return False
        ct = brep.edges[brep_edge_index].curve_type
        return ct in (CurveType.CIRCLE, CurveType.ELLIPSE)

    def _edge_poi_local(
        self, part: object, brep_edge_index: int,
    ) -> tuple[Point3, str] | None:
        brep = getattr(part, "brep", None)
        if brep is None or brep_edge_index < 0 or brep_edge_index >= len(brep.edges):
            return None
        e = brep.edges[brep_edge_index]
        if (
            self._brep_edge_circular(part, brep_edge_index)
            and e.circle_center is not None
        ):
            return e.circle_center, "center"
        if e.mid_point is not None:
            return e.mid_point, "midpoint"
        if e.polyline and len(e.polyline) >= 2:
            mid = polyline_midpoint_local(list(e.polyline))
            if mid is not None:
                return mid, "midpoint"
        return None

    def _vertex_picks_on_edge_endpoints(
        self,
        inst: ComponentInstance,
        brep_edge_index: int,
        project_screen,
    ) -> list[tuple[int, tuple[float, float]]]:
        """Return ``(vertex_index, screen)`` for mesh vertices coincident with edge ends.

        *project_screen* maps a world ``Point3`` to ``(sx, sy)`` in the
        same space as Qt mouse px/py.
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
                    w = transform_point(pos, self._instance_world_matrix(inst))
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
        """SHIFT held: prefer POI (midpoint / arc centre / planar face centre)."""
        if topo.mode == PickMode.VERTEX and topo.vertex_index is not None:
            return _MeasurementHoverResolved(
                _HoverYellowKind.VERTEX, topo, False, None, (),
            )
        if topo.mode == PickMode.EDGE and topo.edge_index is not None:
            part = inst.part
            brep_i = self._viewer.resolve_brep_edge_index(part, topo.edge_index)
            pair: tuple[Point3, str] | None = None
            if brep_i is not None:
                pair = self._edge_poi_local(part, brep_i)
            if pair is None:
                poly = self._viewer.get_boundary_polyline(part, topo.edge_index)
                if poly and len(poly) >= 2:
                    mid = polyline_midpoint_local(poly)
                    if mid is not None:
                        pair = (mid, "midpoint")
            if pair is None:
                return _MeasurementHoverResolved(
                    _HoverYellowKind.EDGE, topo, False, None, (),
                )
            local, _kind = pair
            w_poi = transform_point(local, self._instance_world_matrix(inst))
            owner = topo.model_copy(update={"measurement_poi_owner_hint": True})
            return _MeasurementHoverResolved(
                _HoverYellowKind.POI_ONLY, owner, False, w_poi, (),
            )
        if topo.mode == PickMode.FACE and topo.face_index is not None:
            part = inst.part
            brep_fi = self._viewer.resolve_brep_face_index(part, topo.face_index)
            pair_fc = (
                self._brep_face_surface_center(part, brep_fi)
                if brep_fi is not None else None
            )
            if pair_fc is None:
                # Non-planar face under SHIFT: no surface-center POI, so fall
                # back to arbitrary surface-point anchoring (same as non-SHIFT).
                return _MeasurementHoverResolved(
                    _HoverYellowKind.FACE_BOUNDARY,
                    topo.model_copy(
                        update={"measurement_face_boundary_only": True},
                    ),
                    True,
                    None,
                    (),
                )
            local, _kind = pair_fc
            w_poi = transform_point(local, self._instance_world_matrix(inst))
            owner = topo.model_copy(
                update={
                    "measurement_poi_owner_hint": True,
                    "measurement_face_boundary_only": True,
                },
            )
            return _MeasurementHoverResolved(
                _HoverYellowKind.POI_ONLY, owner, True, w_poi, (),
            )
        return _MeasurementHoverResolved(
            _HoverYellowKind.NONE, None, False, None, (),
        )

    def _resolve_hover(self, px: int, py: int) -> _MeasurementHoverResolved:
        hcfg = self._config.viewer.highlight
        v_thr = float(hcfg.pick_radius_vertex)
        poi_thr = float(hcfg.measurement_poi_screen_threshold_px)

        topo = self._viewer.pick_topology_priority()
        if topo is None or topo.mode == PickMode.INSTANCE:
            return _MeasurementHoverResolved(
                _HoverYellowKind.NONE, None, False, None, (),
            )

        inst = self._find_instance(topo.instance_id)
        if inst is None:
            return _MeasurementHoverResolved(
                _HoverYellowKind.NONE, None, False, None, (),
            )

        if self._measurement_shift_pressed():
            return self._resolve_hover_shift_priority(topo, inst, px, py)

        if topo.mode == PickMode.VERTEX and topo.vertex_index is not None:
            return _MeasurementHoverResolved(
                _HoverYellowKind.VERTEX, topo, False, None, (),
            )

        if topo.mode == PickMode.EDGE and topo.edge_index is not None:
            return self._resolve_hover_edge(topo, inst, px, py, v_thr, poi_thr)

        if topo.mode == PickMode.FACE and topo.face_index is not None:
            return self._resolve_hover_face(topo, inst, px, py, poi_thr)

        return _MeasurementHoverResolved(
            _HoverYellowKind.NONE, None, False, None, (),
        )

    def _resolve_hover_edge(
        self,
        topo: PickResult,
        inst: ComponentInstance,
        px: int,
        py: int,
        v_thr: float,
        poi_thr: float,
    ) -> _MeasurementHoverResolved:
        """Edge branch: vertex snap at endpoints, POI snap at midpoint / centre."""
        part = inst.part
        brep_i = self._viewer.resolve_brep_edge_index(part, topo.edge_index)
        if brep_i is not None:
            for vi, sp in self._vertex_picks_on_edge_endpoints(
                inst,
                brep_i,
                lambda wpt: self._project_screen_for_mouse(wpt, px, py),
            ):
                if screen_dist(float(px), float(py), sp[0], sp[1]) <= v_thr:
                    vp = PickResult(
                        mode=PickMode.VERTEX,
                        instance_id=inst.id,
                        vertex_index=vi,
                    )
                    return _MeasurementHoverResolved(
                        _HoverYellowKind.VERTEX, vp, False, None, (),
                    )

        pair: tuple[Point3, str] | None = None
        if brep_i is not None:
            pair = self._edge_poi_local(part, brep_i)
        if pair is None:
            poly = self._viewer.get_boundary_polyline(part, topo.edge_index)
            if poly and len(poly) >= 2:
                mid = polyline_midpoint_local(poly)
                if mid is not None:
                    pair = (mid, "midpoint")
        if pair is None:
            return _MeasurementHoverResolved(
                _HoverYellowKind.EDGE, topo, False, None, (),
            )
        local, _kind = pair
        w_poi = transform_point(local, self._instance_world_matrix(inst))
        sp_poi = self._project_screen_for_mouse(w_poi, px, py)
        # Small white cross at POI (midpoint or circle centre) while the edge is yellow.
        white_poi_hint = (w_poi,)

        if (
            sp_poi is not None
            and screen_dist(float(px), float(py), sp_poi[0], sp_poi[1]) <= poi_thr
        ):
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

    def _resolve_hover_face(
        self,
        topo: PickResult,
        inst: ComponentInstance,
        px: int,
        py: int,
        poi_thr: float,
    ) -> _MeasurementHoverResolved:
        """Face branch: yellow boundary + white surface-centre; POI snap inside radius."""
        part = inst.part
        brep_fi = self._viewer.resolve_brep_face_index(part, topo.face_index)
        pair_fc = (
            self._brep_face_surface_center(part, brep_fi)
            if brep_fi is not None else None
        )
        if pair_fc is None:
            return _MeasurementHoverResolved(
                _HoverYellowKind.FACE_BOUNDARY,
                topo.model_copy(update={"measurement_face_boundary_only": True}),
                True,
                None,
                (),
            )
        local, _kind = pair_fc
        w_poi = transform_point(local, self._instance_world_matrix(inst))
        sp_poi = self._project_screen_for_mouse(w_poi, px, py)
        # Small white cross at planar centroid while the face boundary is yellow.
        white_centroid_hint = (w_poi,)
        if (
            sp_poi is not None
            and screen_dist(float(px), float(py), sp_poi[0], sp_poi[1]) <= poi_thr
        ):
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

    def _suppress_topology_yellow(
        self, first: PickResult | None, wire: PickResult | None,
    ) -> bool:
        if first is None or wire is None:
            return False
        if getattr(wire, "measurement_poi_owner_hint", False):
            return False
        if topology_pick_key(first) == topology_pick_key(wire):
            # Same-face click-point mode: the user can anchor multiple
            # arbitrary points on one face, so keep the yellow hover
            # visible on the already-picked face (otherwise they get
            # no feedback on the second click).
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
        if (
            hr.yellow_kind == _HoverYellowKind.POI_ONLY
            and hr.snap_yellow_world is not None
            and first is not None
        ):
            pr = self._resolve_effective_pick(px, py)
            if pr is not None and topology_pick_key(first) == topology_pick_key(pr):
                hr = _MeasurementHoverResolved(
                    _HoverYellowKind.NONE, None, False, None, hr.snap_white_worlds,
                )
        if (
            hr.yellow_kind == _HoverYellowKind.VERTEX
            and first is not None
            and hr.topology_for_wire
        ):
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
        if (
            hr.yellow_kind == _HoverYellowKind.POI_ONLY
            and hr.snap_yellow_world is not None
        ):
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

    def _on_measurement_hover(self, px: int, py: int) -> None:
        self._apply_hover_visuals(px, py)

    def _on_measurement_hover_clear(self) -> None:
        self._viewer.set_hover_highlight(None)
        self._viewer.set_snap_hover_and_points(None, [], None)
