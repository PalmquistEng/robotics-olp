"""Panel-state assembly for the Measurement side panel (read path)."""

from __future__ import annotations

import logging
from uuid import UUID

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.measurement import (
    Measurement,
    MeasurementMethod,
    MeasurementType,
)
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.domain.services.edge_measurement import (
    EdgePreviewInfo,
    EdgePreviewKind,
    edge_preview_info,
)
from robotics_olp.ui.controllers.measurement_face_info import (
    resolve_face_surface_info,
)
from robotics_olp.ui.widgets.measurement_panel import (
    MeasurementPanel,
    MeasurementPanelState,
    SelectionInfo,
)
from robotics_olp.ui.widgets.measurement_panel_state import FaceSurfaceInfo

log = logging.getLogger(__name__)

# POI kind → human label. Unknown kinds fall back to the generic "Point
# of interest". The kind strings come from
# :meth:`MeasurementMixin._brep_edge_poi_pair` etc.; circular edges use
# ``"center"`` (not ``"arc_center"``), so both spellings map to the same
# user-facing label to stay robust if the internal key is ever renamed.
_POI_LABELS: dict[str, str] = {
    "midpoint": "Edge midpoint",
    "center": "Center point",
    "arc_center": "Center point",
    "face_centroid": "Surface center",
}

# Full radio set; the panel respects this order.
ALL_DISTANCE_METHODS: tuple[MeasurementMethod, ...] = (
    MeasurementMethod.PROJECTED_X,
    MeasurementMethod.PROJECTED_Y,
    MeasurementMethod.PROJECTED_Z,
    MeasurementMethod.FREE,
)

# Edge preview topology labels shown in Selection sections. The
# :class:`EdgePreviewKind` enum is defined in the domain layer; the
# user-facing labels live here so the UI can rename them without
# touching the domain service.
EDGE_PREVIEW_LABELS: dict[EdgePreviewKind, str] = {
    EdgePreviewKind.LINE: "Line",
    EdgePreviewKind.ARC: "Arc",
    EdgePreviewKind.CIRCLE: "Circle",
    EdgePreviewKind.FREEFORM: "Curve",
}


class MeasurementPanelStateMixin:
    """Builds :class:`MeasurementPanelState` snapshots from controller state."""

    # ------------------------------------------------------------------
    # State bootstrap + panel accessor
    # ------------------------------------------------------------------

    def _ensure_measurement_panel_state(self) -> None:
        if not hasattr(self, "_active_measurement_id"):
            self._active_measurement_id = None
        if not hasattr(self, "_pinned_measurement_ids"):
            self._pinned_measurement_ids = set()
        if not hasattr(self, "_measurement_panel_precision"):
            self._measurement_panel_precision = 3
        if not hasattr(self, "_edge_preview_id"):
            self._edge_preview_id = None
        if not hasattr(self, "_edge_preview_measurement"):
            self._edge_preview_measurement = None
        if not hasattr(self, "_edge_preview_info"):
            self._edge_preview_info = None

    def _measurement_panel(self) -> MeasurementPanel | None:
        return getattr(self._window, "measurement_panel", None)

    # ------------------------------------------------------------------
    # Top-level update dispatch
    # ------------------------------------------------------------------

    def _update_measurement_panel(self) -> None:
        """Rebuild panel state from current controller state and repaint."""
        self._ensure_measurement_panel_state()
        panel = self._measurement_panel()
        if panel is None:
            return

        committed: dict[UUID, Measurement] | None = getattr(
            self, "_committed_measurements", None,
        )

        # Resolve the "active" measurement. If the stored id is stale
        # (e.g. cleared by the user), fall back to the most recent
        # committed id so the panel still reflects reality.
        active_id = self._active_measurement_id
        if committed and (active_id is None or active_id not in committed):
            active_id = next(reversed(committed)) if committed else None
            self._active_measurement_id = active_id

        active_measurement: Measurement | None = (
            committed.get(active_id) if (committed and active_id) else None
        )

        # In-flight picks take priority over a committed measurement:
        # once the user has started a new pick sequence the panel should
        # show progress ("Selection 1 …") rather than the older
        # dimension, since the next second click will commit and
        # replace it. An *edge preview* (special kind of in-flight pick)
        # has its own rendering path so we can show the kind-specific
        # readout (length / radius / diameter) with no Mode row.
        first_pick: PickResult | None = getattr(self, "_measurement_first_pick", None)
        if (
            self._edge_preview_measurement is not None
            and self._edge_preview_info is not None
        ):
            state = self._panel_state_from_edge_preview(
                self._edge_preview_measurement, self._edge_preview_info,
            )
        elif first_pick is not None:
            state = self._panel_state_from_picks()
        elif active_measurement is not None:
            state = self._panel_state_from_measurement(active_measurement)
        else:
            state = self._panel_state_from_picks()

        panel.set_state(state)
        self._sync_viewer_active_measurement()

    def _sync_viewer_active_measurement(self) -> None:
        """Push the panel's notion of "active" to the viewer so overlay colours follow."""
        viewer = getattr(self, "_viewer", None)
        setter = getattr(viewer, "set_measurement_active", None) if viewer else None
        if setter is None:
            return
        # Precedence: edge preview → in-flight pick (demotes any active
        # dim) → the committed active measurement.
        if self._edge_preview_id is not None:
            effective = self._edge_preview_id
        else:
            first_pick = getattr(self, "_measurement_first_pick", None)
            effective = None if first_pick is not None else self._active_measurement_id
        try:
            setter(effective)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("viewer.set_measurement_active failed", exc_info=True)

    # ------------------------------------------------------------------
    # Panel state builders (one per active "mode")
    # ------------------------------------------------------------------

    def _panel_state_from_measurement(
        self, m: Measurement,
    ) -> MeasurementPanelState:
        """Committed-case: distance + mode radio + both Selection blocks.

        Dispatches on the stored value type so a pinned single-edge
        preview (LENGTH / RADIUS / DIAMETER) renders with the right
        headline string + no Mode row, matching what was shown while it
        was still a preview.
        """
        value_type = m.values[0].type if m.values else None
        if value_type == MeasurementType.ANGLE:
            return self._panel_state_from_angle_measurement(m)
        if value_type in (
            MeasurementType.LENGTH,
            MeasurementType.RADIUS,
            MeasurementType.DIAMETER,
        ):
            info = self._edge_info_for_pick(m.ref1)
            if info is not None:
                state = self._panel_state_from_edge_preview(m, info)
                # ``_panel_state_from_edge_preview`` reports ``pinned``
                # via the panel's pinned-set membership; here the
                # measurement is also in the committed dict so the Pin
                # button should reflect its actual pinned-toggle state.
                return MeasurementPanelState(
                    selection1=state.selection1,
                    selection2=state.selection2,
                    distance_mm=state.distance_mm,
                    active_method=state.active_method,
                    pinned=m.id in self._pinned_measurement_ids,
                    precision_decimals=state.precision_decimals,
                    has_active_measurement=True,
                    available_methods=(),
                    dim_kind=state.dim_kind,
                )

        sel1 = self._selection_info_from_pick(m.ref1)
        sel2 = self._selection_info_from_pick(m.ref2) if m.ref2 is not None else None

        # Ask the viewer for the currently rendered method + endpoints
        # so panel and 3D scene always agree (the viewer is the source
        # of truth for "displayed method" — what
        # ``set_measurement_projection`` drives).
        viewer = self._viewer
        method: MeasurementMethod | None = None
        distance_mm: float | None = None

        method_fn = getattr(viewer, "measurement_method", None)
        if method_fn is not None:
            method = method_fn(m.id) or MeasurementMethod.FREE
        else:
            method = MeasurementMethod.FREE

        endpoints_fn = getattr(viewer, "measurement_endpoints", None)
        endpoints = endpoints_fn(m.id) if endpoints_fn is not None else None
        if endpoints is not None:
            p1, p2 = endpoints
            distance_mm = self._projected_distance_mm(p1, p2, method)

        # Extreme (Min/Max) only applies when at least one of the two
        # picks is an edge — vertex↔vertex has no distinction. Read
        # the currently displayed extreme from the viewer so the panel
        # stays in sync after toggling.
        extreme_available = self._distance_dim_supports_extreme(m)
        extreme = MeasurementMethod.MIN
        extreme_fn = getattr(viewer, "measurement_distance_extreme", None)
        if extreme_available and extreme_fn is not None:
            v = extreme_fn(m.id)
            if v in (MeasurementMethod.MIN, MeasurementMethod.MAX):
                extreme = v

        return MeasurementPanelState(
            selection1=sel1,
            selection2=sel2,
            distance_mm=distance_mm,
            active_method=method,
            pinned=m.id in self._pinned_measurement_ids,
            precision_decimals=self._measurement_panel_precision,
            has_active_measurement=True,
            available_methods=ALL_DISTANCE_METHODS,
            active_extreme=extreme,
            extreme_available=extreme_available,
        )

    @staticmethod
    def _distance_dim_supports_extreme(m: Measurement) -> bool:
        """True iff *m* is a two-anchor distance where MIN / MAX differ."""
        if m.ref2 is None:
            return False
        return m.ref1.mode == PickMode.EDGE or m.ref2.mode == PickMode.EDGE

    def _panel_state_from_angle_measurement(
        self, m: Measurement,
    ) -> MeasurementPanelState:
        """Committed-case for an ANGLE measurement: degrees + Min/Max radios.

        Values are pre-computed at commit time (both MIN and MAX are
        stored on the :class:`Measurement`) so switching radios is an
        O(1) lookup rather than a geometry recompute. We look at the
        viewer's current method (MIN / MAX) to decide which of the two
        stored values drives the headline label.
        """
        sel1 = self._selection_info_from_pick(m.ref1)
        sel2 = (
            self._selection_info_from_pick(m.ref2) if m.ref2 is not None else None
        )
        # 3-point angle: ``ref3`` is the second outer leg (apex sits in
        # ``ref2``). Two-line angles leave ``ref3`` as ``None`` so the
        # third panel block stays hidden.
        sel3 = (
            self._selection_info_from_pick(m.ref3) if m.ref3 is not None else None
        )
        viewer = self._viewer
        method: MeasurementMethod = MeasurementMethod.MIN
        method_fn = getattr(viewer, "measurement_method", None)
        if method_fn is not None:
            v = method_fn(m.id)
            if v in (MeasurementMethod.MIN, MeasurementMethod.MAX):
                method = v
        chosen_deg: float = 0.0
        for mv in m.values:
            if mv.method == method:
                chosen_deg = float(mv.value)
                break
        else:
            if m.values:
                chosen_deg = float(m.values[0].value)
        return MeasurementPanelState(
            selection1=sel1,
            selection2=sel2,
            selection3=sel3,
            distance_mm=chosen_deg,  # reused as the generic headline value
            active_method=method,
            pinned=m.id in self._pinned_measurement_ids,
            precision_decimals=self._measurement_panel_precision,
            has_active_measurement=True,
            available_methods=(MeasurementMethod.MIN, MeasurementMethod.MAX),
            dim_kind=MeasurementType.ANGLE,
        )

    def _panel_state_from_picks(self) -> MeasurementPanelState:
        """Pre-commit case: show Selection 1 if user has made a first pick."""
        first: PickResult | None = getattr(self, "_measurement_first_pick", None)
        sel1 = self._selection_info_from_pick(first) if first is not None else None
        return MeasurementPanelState(
            selection1=sel1,
            selection2=None,
            distance_mm=None,
            active_method=None,
            pinned=False,
            precision_decimals=self._measurement_panel_precision,
            has_active_measurement=False,
            available_methods=(),
        )

    def _panel_state_from_edge_preview(
        self, preview: Measurement, info: EdgePreviewInfo,
    ) -> MeasurementPanelState:
        """Edge-preview case: single-anchor dim with kind-specific readout.

        For arcs / circles the panel shows the radius (RADIUS) or
        diameter (DIAMETER) as the headline value; for lines and
        freeform edges it shows the length (LENGTH). The Mode row is
        hidden (no projection for these) and the Selection 1 block
        carries the edge-specific rows (Length / Radius / Center
        X/Y/Z). No Selection 2 — a preview is a one-anchor dim.

        The headline number in ``distance_mm`` is reused verbatim (the
        panel widget re-prefixes "R" / "Ø" / "Length" based on
        ``dim_kind``).
        """
        sel1 = self._selection_info_from_pick(preview.ref1)
        kind: MeasurementType
        value_mm: float
        if info.kind == EdgePreviewKind.CIRCLE and info.radius_mm is not None:
            kind = MeasurementType.DIAMETER
            value_mm = 2.0 * float(info.radius_mm)
        elif info.kind == EdgePreviewKind.ARC and info.radius_mm is not None:
            kind = MeasurementType.RADIUS
            value_mm = float(info.radius_mm)
        else:
            kind = MeasurementType.LENGTH
            value_mm = float(info.length_mm)
        pinned = preview.id in self._pinned_measurement_ids
        return MeasurementPanelState(
            selection1=sel1,
            selection2=None,
            distance_mm=value_mm,
            active_method=None,
            pinned=pinned,
            precision_decimals=self._measurement_panel_precision,
            has_active_measurement=True,
            available_methods=(),
            dim_kind=kind,
        )

    # ------------------------------------------------------------------
    # Pick → SelectionInfo
    # ------------------------------------------------------------------

    def _selection_info_from_pick(
        self, pick: PickResult | None,
    ) -> SelectionInfo | None:
        if pick is None:
            return None
        part_name = self._pick_part_name(pick)
        coord = self._resolve_pick_world(pick)
        # Edge picks get a richer summary when we can classify them as
        # a supported edge preview (line / arc / closed circle /
        # freeform): topology label becomes "Line" / "Arc" / "Circle" /
        # "Curve" and the selection section renders Length / Radius /
        # Center rows instead of empty X/Y/Z.
        edge_info = self._edge_info_for_pick(pick)
        if edge_info is not None:
            topology = EDGE_PREVIEW_LABELS.get(edge_info.kind, "Edge")
            return SelectionInfo(
                topology_label=topology,
                part_name=part_name,
                coord_mm=coord,
                edge_length_mm=edge_info.length_mm,
                edge_radius_mm=edge_info.radius_mm,
                edge_center_mm=edge_info.center,
            )
        # FACE and face-anchored POI (surface-centre) picks get an
        # analytic surface summary — type, radius / axis / area, etc.
        face_surface = self._face_surface_info_for_pick(pick)
        topology = self._topology_label_for(pick, face_surface)
        return SelectionInfo(
            topology_label=topology,
            part_name=part_name,
            coord_mm=coord,
            face_surface=face_surface,
        )

    def _edge_info_for_pick(self, pick: PickResult) -> EdgePreviewInfo | None:
        """Classify *pick* if it's an EDGE we can preview.

        Returns ``None`` for non-edge picks, or when the instance / BRep
        lookup fails. Cheap enough to call on every panel refresh: the
        classifier only inspects a few polyline points and the edge's
        ``curve_type`` + ``radius`` fields.
        """
        if pick.mode != PickMode.EDGE or pick.edge_index is None:
            return None
        find_inst = getattr(self, "_find_instance", None)
        viewer = getattr(self, "_viewer", None)
        world_matrix = getattr(self, "_instance_world_matrix", None)
        if find_inst is None or viewer is None or world_matrix is None:
            return None
        inst: ComponentInstance | None = find_inst(pick.instance_id)
        if inst is None:
            return None
        resolve = getattr(viewer, "resolve_brep_edge_index", None)
        if resolve is None:
            return None
        brep_i = resolve(inst.part, pick.edge_index)
        if brep_i is None:
            return None
        brep = getattr(inst.part, "brep", None)
        if brep is None or brep_i < 0 or brep_i >= len(brep.edges):
            return None
        try:
            return edge_preview_info(brep.edges[brep_i], world_matrix(inst))
        except (AttributeError, TypeError, RuntimeError):
            log.debug("edge_preview_info failed", exc_info=True)
            return None

    @staticmethod
    def _topology_label_for(
        pick: PickResult, face_surface: FaceSurfaceInfo | None = None,
    ) -> str:
        if pick.mode == PickMode.VERTEX:
            return "Vertex"
        if pick.mode == PickMode.EDGE:
            return "Edge"
        if pick.mode == PickMode.FACE:
            # Use the analytic surface type when we know it — "Cylinder"
            # reads more useful than "Face" in the panel.
            if face_surface is not None:
                return face_surface.surface_type.value
            return "Face"
        if pick.mode == PickMode.POI:
            kind = pick.poi_kind or ""
            return _POI_LABELS.get(kind, "Point of interest")
        return pick.mode.value.capitalize()

    def _face_surface_info_for_pick(
        self, pick: PickResult,
    ) -> FaceSurfaceInfo | None:
        """Thin adapter around :func:`resolve_face_surface_info` that wires up the
        controller's instance / viewer / world-matrix accessors.
        """
        find_inst = getattr(self, "_find_instance", None)
        viewer = getattr(self, "_viewer", None)
        world_matrix = getattr(self, "_instance_world_matrix", None)
        resolve = (
            getattr(viewer, "resolve_brep_face_index", None)
            if viewer is not None else None
        )
        if find_inst is None or resolve is None or world_matrix is None:
            return None
        return resolve_face_surface_info(pick, find_inst, resolve, world_matrix)

    def _pick_part_name(self, pick: PickResult) -> str:
        """Human-readable name of the owning ComponentInstance."""
        display_name = getattr(self, "_instance_display_name", None)
        if display_name is not None:
            try:
                return display_name(pick.instance_id)
            except (AttributeError, TypeError):
                pass
        return "Component"

    def _resolve_pick_world(self, pick: PickResult) -> Point3 | None:
        """Best-effort world coord for *pick*.

        ``None`` for picks without a single resolvable point (e.g. raw
        non-POI edge picks).
        """
        find_inst = getattr(self, "_find_instance", None)
        pick_anchor = getattr(self, "_pick_anchor_world", None)
        if find_inst is None or pick_anchor is None:
            return None
        inst: ComponentInstance | None = find_inst(pick.instance_id)
        if inst is None:
            return None
        try:
            return pick_anchor(inst, pick)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("resolve_pick_world failed", exc_info=True)
            return None
