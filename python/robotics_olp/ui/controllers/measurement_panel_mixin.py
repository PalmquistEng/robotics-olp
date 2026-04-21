"""Bridge between :class:`MeasurementMixin` state and :class:`MeasurementPanel`.

The panel is purely a view: it doesn't own any measurement logic. This mixin lives
on :class:`MainController` and does two things:

1. **Render** — after any pick / commit / projection change the controller calls
   :meth:`_update_measurement_panel`, which builds a :class:`MeasurementPanelState`
   from current controller state and hands it to ``panel.set_state``.
2. **React** — the panel's Qt signals are wired back here so "Clear" / "Pin" /
   precision dropdown / mode radio all translate into domain + viewer calls
   (``_clear_committed_measurements``, ``set_measurement_projection``, etc.).

The mixin tracks a small amount of extra state not owned by :class:`MeasurementMixin`:

* ``_active_measurement_id`` — the committed measurement currently reflected in the
  panel. Set on commit and by click-to-activate.
* ``_pinned_measurement_ids`` — ids that survive the "one-at-a-time" pre-commit
  clear. Toggled from the Pin button.
* ``_measurement_panel_precision`` — decimals used when formatting the dim label.
"""

from __future__ import annotations

import logging
from uuid import UUID

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.measurement import (
    Measurement,
    MeasurementMethod,
    MeasurementType,
    MeasurementUnit,
    MeasurementValue,
)
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.domain.services.edge_measurement import (
    EdgePreviewInfo,
    EdgePreviewKind,
    edge_preview_info,
)
from robotics_olp.ui.widgets.measurement_panel import (
    MeasurementPanel,
    MeasurementPanelState,
    SelectionInfo,
)

log = logging.getLogger(__name__)

# POI kind → human label. Unknown kinds fall back to the generic "Point of interest".
# The kind strings come from ``MeasurementMixin._brep_edge_poi_pair`` etc.; circular
# edges use ``"center"`` (not ``"arc_center"``), so both spellings map to the same
# user-facing label to stay robust if the internal key is ever renamed.
_POI_LABELS: dict[str, str] = {
    "midpoint": "Edge midpoint",
    "center": "Center point",
    "arc_center": "Center point",
    "face_centroid": "Surface center",
}

# Full radio set; the panel respects this order.
_ALL_METHODS: tuple[MeasurementMethod, ...] = (
    MeasurementMethod.PROJECTED_X,
    MeasurementMethod.PROJECTED_Y,
    MeasurementMethod.PROJECTED_Z,
    MeasurementMethod.FREE,
)

# Edge preview topology labels shown in Selection sections. The `EdgePreviewKind`
# enum is defined in the domain layer; we keep the user-facing labels here so
# the UI can rename them without touching the domain service.
_EDGE_PREVIEW_LABELS: dict[EdgePreviewKind, str] = {
    EdgePreviewKind.LINE: "Line",
    EdgePreviewKind.ARC: "Arc",
    EdgePreviewKind.CIRCLE: "Circle",
    EdgePreviewKind.FREEFORM: "Curve",
}


class MeasurementPanelMixin:
    """Drives the side-panel view for measurement mode. See module docstring."""

    # Mixin-local state (initialized lazily by :meth:`_ensure_measurement_panel_state`).
    _active_measurement_id: UUID | None
    _pinned_measurement_ids: set[UUID]
    _measurement_panel_precision: int
    # Edge-preview slot — at most one live at a time. A preview is a
    # *displayed* dimension that hasn't been committed yet: tied to a single
    # EDGE first-pick, torn down on [Clear] / second-click / mode toggle,
    # promoted into ``_committed_measurements`` on [Pin].
    _edge_preview_id: UUID | None
    _edge_preview_measurement: Measurement | None
    _edge_preview_info: EdgePreviewInfo | None

    # ------------------------------------------------------------------
    # State bootstrap + panel wiring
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

    def _connect_measurement_panel(self) -> None:
        """Wire the panel's Qt signals to controller handlers. Call once in __init__."""
        self._ensure_measurement_panel_state()
        panel = self._measurement_panel()
        if panel is None:
            return
        panel.clear_requested.connect(self._on_measurement_panel_clear)
        panel.pin_requested.connect(self._on_measurement_panel_pin)
        panel.precision_changed.connect(self._on_measurement_panel_precision_changed)
        panel.method_changed.connect(self._on_measurement_panel_method_changed)

    def _measurement_panel(self) -> MeasurementPanel | None:
        return getattr(self._window, "measurement_panel", None)

    # ------------------------------------------------------------------
    # Mode toggle hook
    # ------------------------------------------------------------------

    def _set_measurement_panel_mode(self, active: bool) -> None:
        """Swap the left-bottom panel and refresh. Call from ``_on_measurement_toggled``.

        Committed measurements (and therefore the pin set + active id) survive mode
        toggles — only a model load or the Clear button wipes them. That matches
        existing behaviour in :class:`MeasurementMixin`: toggling mode off doesn't
        erase the committed dims from the 3D scene.

        Ephemeral state (an edge preview that hasn't been pinned yet) does *not*
        survive mode-off — it's mid-interaction UI that should disappear with the
        tool, same as an in-flight first pick.
        """
        self._ensure_measurement_panel_state()
        if not active:
            self._tear_down_edge_preview()
        swap = getattr(self._window, "set_measurement_panel_active", None)
        if swap is not None:
            swap(bool(active))
        self._update_measurement_panel()

    # ------------------------------------------------------------------
    # Public state update (called from MeasurementMixin hooks)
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

        # Resolve the "active" measurement. If the stored id is stale (e.g. cleared
        # by the user), fall back to the most recent committed id so the panel still
        # reflects reality instead of going blank.
        active_id = self._active_measurement_id
        if committed and (active_id is None or active_id not in committed):
            active_id = next(reversed(committed)) if committed else None
            self._active_measurement_id = active_id

        active_measurement: Measurement | None = (
            committed.get(active_id) if (committed and active_id) else None
        )

        # In-flight picks take priority over a committed measurement: once the user
        # has started a new pick sequence, the panel should show the progress
        # ("Selection 1 …") rather than the older dimension, since the next second
        # click will commit and replace it. An *edge preview* (special kind of
        # in-flight pick) has its own rendering path so we can show the kind-
        # specific readout (length / radius / diameter) with no Mode row.
        first_pick: PickResult | None = getattr(self, "_measurement_first_pick", None)
        if self._edge_preview_measurement is not None and self._edge_preview_info is not None:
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
        """Push the panel's notion of "active" to the viewer so its anchor
        overlays reflect it (green for active, black for others).

        While a new pick is in flight we report ``None`` — the user is clearly
        moving on from the previous dim, so its crosses should demote to black
        immediately rather than wait for the second click to commit.
        """
        viewer = getattr(self, "_viewer", None)
        setter = getattr(viewer, "set_measurement_active", None) if viewer else None
        if setter is None:
            return
        # Precedence:
        #   1. Edge preview (a single-anchor live preview — already has a
        #      Measurement id in the viewer's display dict, treat it as active
        #      so its anchor crosses render in the selection-green style).
        #   2. In-flight pick (no committed dim → demote any previously active).
        #   3. Committed active measurement.
        if self._edge_preview_id is not None:
            effective = self._edge_preview_id
        else:
            first_pick = getattr(self, "_measurement_first_pick", None)
            effective = None if first_pick is not None else self._active_measurement_id
        try:
            setter(effective)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("viewer.set_measurement_active failed", exc_info=True)

    def _panel_state_from_measurement(
        self, m: Measurement,
    ) -> MeasurementPanelState:
        """Committed-case: distance + mode radio + both Selection blocks.

        Dispatches on the stored value type so a pinned single-edge preview
        (LENGTH / RADIUS / DIAMETER) renders with the right headline string +
        no Mode row, matching what was shown while it was still a preview.
        """
        # Promoted single-edge previews: route through the preview renderer
        # using a re-classified :class:`EdgePreviewInfo` (preview data isn't
        # stored on :class:`Measurement`; we rebuild it from the edge pick).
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
                # ``_panel_state_from_edge_preview`` reports ``pinned`` via the
                # panel's pinned-set membership; here the measurement is also
                # in the committed dict so the Pin button should reflect its
                # actual pinned-toggle state.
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

        # Ask the viewer for the currently rendered method + endpoints so panel and
        # 3D scene always agree (the viewer is the source of truth for "displayed
        # method" — it's what `set_measurement_projection` drives).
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

        return MeasurementPanelState(
            selection1=sel1,
            selection2=sel2,
            distance_mm=distance_mm,
            active_method=method,
            pinned=m.id in self._pinned_measurement_ids,
            precision_decimals=self._measurement_panel_precision,
            has_active_measurement=True,
            available_methods=_ALL_METHODS,
        )

    def _panel_state_from_angle_measurement(
        self, m: Measurement,
    ) -> MeasurementPanelState:
        """Committed-case for an ANGLE measurement: degrees + Min/Max radios.

        Values are pre-computed at commit time (both MIN and MAX are stored
        on the :class:`Measurement`) so switching radios is an O(1) lookup
        rather than a geometry recompute. We look at the viewer's current
        method (MIN / MAX) to decide which of the two stored values drives
        the headline label.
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
        """Edge-preview case: single-anchor Measurement with a kind-specific readout.

        For arcs / circles the panel shows the radius (RADIUS) or diameter
        (DIAMETER) as the headline value; for lines it shows the length
        (LENGTH). The Mode row is hidden (no projection for these) and the
        Selection 1 block carries the edge-specific rows (Length / Radius /
        Center X/Y/Z). No Selection 2 — a preview is a one-anchor dim.

        The headline number in ``distance_mm`` is reused verbatim (the panel
        widget re-prefixes "R" / "Ø" / "Length" based on ``dim_kind``).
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

    def _selection_info_from_pick(self, pick: PickResult | None) -> SelectionInfo | None:
        if pick is None:
            return None
        part_name = self._pick_part_name(pick)
        coord = self._resolve_pick_world(pick)
        # Edge picks get a richer summary when we can classify them as
        # a supported edge preview (line / arc / closed circle): topology
        # label becomes "Line" / "Arc" / "Circle" and the selection section
        # renders Length / Radius / Center rows instead of empty X/Y/Z.
        edge_info = self._edge_info_for_pick(pick)
        if edge_info is not None:
            topology = _EDGE_PREVIEW_LABELS.get(edge_info.kind, "Edge")
            return SelectionInfo(
                topology_label=topology,
                part_name=part_name,
                coord_mm=coord,
                edge_length_mm=edge_info.length_mm,
                edge_radius_mm=edge_info.radius_mm,
                edge_center_mm=edge_info.center,
            )
        topology = self._topology_label_for(pick)
        return SelectionInfo(
            topology_label=topology, part_name=part_name, coord_mm=coord,
        )

    def _edge_info_for_pick(self, pick: PickResult) -> EdgePreviewInfo | None:
        """Classify *pick* if it's an EDGE we can preview (line / arc / circle).

        Returns ``None`` for non-edge picks, unsupported curve types (spline /
        ellipse / ...), or when the instance / BRep lookup fails. Cheap enough
        to call on every panel refresh: the classifier only inspects a few
        polyline points and the edge's ``curve_type`` + ``radius`` fields.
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
    def _topology_label_for(pick: PickResult) -> str:
        if pick.mode == PickMode.VERTEX:
            return "Vertex"
        if pick.mode == PickMode.EDGE:
            return "Edge"
        if pick.mode == PickMode.FACE:
            return "Face"
        if pick.mode == PickMode.POI:
            kind = pick.poi_kind or ""
            return _POI_LABELS.get(kind, "Point of interest")
        return pick.mode.value.capitalize()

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
        """Best-effort world coord for *pick*. ``None`` for picks without a single
        resolvable point (e.g. raw non-POI edge picks)."""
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

    # ------------------------------------------------------------------
    # Panel handlers
    # ------------------------------------------------------------------

    def _on_measurement_panel_clear(self) -> None:
        """Clear only the *selected* measurement (or the in-flight pick), not the others.

        Priority:

        1. **Edge preview** — tear down the ephemeral single-edge preview and
           reset the pick state without touching any committed dims.
        2. **In-flight pick** — if the user has started a pick sequence (first click
           made, no second yet), drop it without touching any committed dims.
        3. **Active committed measurement** — remove just that one from the domain
           dict + viewer; unpin it; other committed dims (including pinned ones)
           stay visible. The most-recent remaining committed dim becomes active.
        4. **Nothing to clear** — no-op.
        """
        self._ensure_measurement_panel_state()
        # Panel Clear is an explicit "I'm done with this" action — it closes
        # any outstanding 3-point promote window so a subsequent point pick
        # starts a fresh measurement instead of silently upgrading into an
        # angle. Safe no-op if MeasurementMixin hasn't set the attribute.
        clear_cand = getattr(self, "_clear_three_point_angle_candidate", None)
        if clear_cand is not None:
            clear_cand()

        # Case 1: tear down a live edge preview. Covers both "user hit Clear
        # immediately after seeing the preview" and the common "user changed
        # their mind mid-measurement".
        if self._edge_preview_id is not None:
            self._tear_down_edge_preview()
            if hasattr(self, "_reset_measurement_interaction"):
                self._reset_measurement_interaction()
            self._refresh_anchors_if_possible()
            self._update_measurement_panel()
            return

        # Case 2: mid-pick — cancel the pick, keep committed dims intact.
        first = getattr(self, "_measurement_first_pick", None)
        if first is not None and hasattr(self, "_reset_measurement_interaction"):
            self._reset_measurement_interaction()
            self._refresh_anchors_if_possible()
            self._update_measurement_panel()
            return

        # Case 2: remove just the active measurement.
        mid = self._active_measurement_id
        committed: dict[UUID, Measurement] | None = getattr(
            self, "_committed_measurements", None,
        )
        if mid is not None and committed is not None and mid in committed:
            committed.pop(mid, None)
            self._pinned_measurement_ids.discard(mid)
            remove = getattr(self._viewer, "remove_measurement", None)
            if remove is not None:
                remove(mid)
            # Reselect: most recently added remaining dim, else None.
            self._active_measurement_id = (
                next(reversed(committed)) if committed else None
            )
            self._refresh_anchors_if_possible()
            self._update_measurement_panel()
            return

        # Case 3: nothing to clear — still refresh so the UI matches state.
        self._update_measurement_panel()

    def _on_measurement_panel_pin(self) -> None:
        """Promote an edge preview to a committed dim, or toggle pin on a committed one.

        * When an **edge preview** is live, Pin promotes it: the ephemeral
          ``Measurement`` moves into ``_committed_measurements``, is added to
          the pinned set so the next two-click commit won't wipe it, and the
          pick state resets so the user can start a fresh measurement.
        * Otherwise, Pin toggles the pinned flag on the currently active
          committed measurement (classic behaviour). Pinned measurements are
          excluded from the pre-commit clear in
          :meth:`_commit_distance_measurement`.
        """
        self._ensure_measurement_panel_state()
        # Pinning commits the user's choice — any outstanding 3-point
        # promote window is moot at this point (they chose the distance).
        clear_cand = getattr(self, "_clear_three_point_angle_candidate", None)
        if clear_cand is not None:
            clear_cand()
        if self._edge_preview_measurement is not None:
            self._promote_edge_preview_to_committed()
            return
        mid = self._active_measurement_id
        if mid is None:
            return
        if mid in self._pinned_measurement_ids:
            self._pinned_measurement_ids.remove(mid)
        else:
            self._pinned_measurement_ids.add(mid)
        self._update_measurement_panel()

    def _on_measurement_panel_precision_changed(self, decimals: int) -> None:
        self._ensure_measurement_panel_state()
        self._measurement_panel_precision = max(0, min(8, int(decimals)))
        # Reformat the active dim's on-screen label so the 3D text tracks the panel.
        self._reapply_active_measurement_label()
        self._update_measurement_panel()

    def _on_measurement_panel_method_changed(self, method: object) -> None:
        """Apply a projection method chosen via the radio buttons."""
        if not isinstance(method, MeasurementMethod):
            return
        self._ensure_measurement_panel_state()
        mid = self._active_measurement_id
        if mid is None:
            return
        self._apply_measurement_method(mid, method)
        self._update_measurement_panel()

    # ------------------------------------------------------------------
    # Helpers invoked by MeasurementMixin / panel handlers
    # ------------------------------------------------------------------

    def _apply_measurement_method(
        self, measurement_id: UUID, method: MeasurementMethod,
    ) -> None:
        """Push a new projection method to the viewer + reformat the label.

        When the measurement has edge anchors, recompute their world positions
        for the new method (3D nearest-pair for ``FREE``; axial-nearest-pair
        for ``PROJECTED_X/Y/Z``) so the visible anchors actually correspond to
        the reported projected distance.

        ANGLE measurements take a short-circuit path — only MIN / MAX are
        valid methods, the values are pre-computed at commit time, and the
        viewer rebuilds the arc from the stored min/max radians based on
        ``entry.method``. No anchor recompute needed.
        """
        viewer = self._viewer
        committed = getattr(self, "_committed_measurements", None)
        measurement = committed.get(measurement_id) if committed else None

        value_type = (
            measurement.values[0].type
            if (measurement is not None and measurement.values)
            else None
        )
        if value_type == MeasurementType.ANGLE:
            if method not in (MeasurementMethod.MIN, MeasurementMethod.MAX):
                return
            chosen_deg = 0.0
            for mv in measurement.values if measurement is not None else ():
                if mv.method == method:
                    chosen_deg = float(mv.value)
                    break
            label = self._format_angle_panel_label(chosen_deg)
            set_proj = getattr(viewer, "set_measurement_projection", None)
            if set_proj is not None:
                set_proj(measurement_id, method, label)
            return

        # Edge-kind dims (pinned previews of single edges) carry their own
        # value + prefix conventions (``Ø …``, ``R …``, ``Length …``) that
        # the distance-dim path below would strip. They also don't respond
        # to projection methods — only precision changes flow through here.
        # Reformat the stored scalar with the edge-preview helper and push
        # it straight to the viewer via ``set_measurement_label`` so the Ø /
        # R / Length prefix is preserved.
        if value_type in (
            MeasurementType.RADIUS,
            MeasurementType.DIAMETER,
            MeasurementType.LENGTH,
        ):
            assert measurement is not None  # value_type came from measurement.values
            value_mm = float(measurement.values[0].value)
            label = self._format_edge_preview_label(
                value_type, value_mm, self._measurement_panel_precision,
            )
            set_label = getattr(viewer, "set_measurement_label", None)
            if set_label is not None:
                try:
                    set_label(measurement_id, label)
                except (AttributeError, TypeError, RuntimeError):
                    log.debug("edge-dim label refresh failed", exc_info=True)
            return

        recompute = getattr(self, "_anchors_for_method", None)
        anchors: tuple[Point3, Point3] | None = None
        if (
            measurement is not None
            and measurement.ref1 is not None
            and measurement.ref2 is not None
            and recompute is not None
        ):
            try:
                anchors = recompute(measurement.ref1, measurement.ref2, method)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("anchor recompute failed", exc_info=True)
                anchors = None

        if anchors is None:
            endpoints_fn = getattr(viewer, "measurement_endpoints", None)
            endpoints = endpoints_fn(measurement_id) if endpoints_fn else None
            if endpoints is None:
                return
            anchors = endpoints

        p1, p2 = anchors
        dist = self._projected_distance_mm(p1, p2, method)
        label = self._format_measurement_panel_label(dist, method)
        set_proj = getattr(viewer, "set_measurement_projection", None)
        if set_proj is not None:
            set_proj(measurement_id, method, label, anchors)

    def _reapply_active_measurement_label(self) -> None:
        """Re-push the label for the active measurement after a precision change.

        Two cases:
        * **Edge preview** — re-render the viewer's label for the ephemeral
          preview using the new decimal count. No geometry change, just text.
        * **Committed distance dim** — reformat and push via the method path,
          which also keeps the projection + label aligned.
        """
        viewer = getattr(self, "_viewer", None)
        if viewer is None:
            return

        # Edge preview precedence — it's the visually-active dim while alive.
        preview = self._edge_preview_measurement
        info = self._edge_preview_info
        if preview is not None and info is not None:
            if info.kind == EdgePreviewKind.CIRCLE and info.radius_mm is not None:
                dim_kind = MeasurementType.DIAMETER
                value_mm = 2.0 * float(info.radius_mm)
            elif info.kind == EdgePreviewKind.ARC and info.radius_mm is not None:
                dim_kind = MeasurementType.RADIUS
                value_mm = float(info.radius_mm)
            else:
                dim_kind = MeasurementType.LENGTH
                value_mm = float(info.length_mm)
            label = self._format_edge_preview_label(
                dim_kind, value_mm, self._measurement_panel_precision,
            )
            set_label = getattr(viewer, "set_measurement_label", None)
            if set_label is not None:
                try:
                    set_label(preview.id, label)
                except (AttributeError, TypeError, RuntimeError):
                    log.debug("preview label refresh failed", exc_info=True)
            return

        mid = self._active_measurement_id
        if mid is None:
            return
        method_fn = getattr(viewer, "measurement_method", None)
        method = method_fn(mid) if method_fn else None
        if method is None:
            method = MeasurementMethod.FREE
        self._apply_measurement_method(mid, method)

    def _format_measurement_panel_label(
        self, value_mm: float, method: MeasurementMethod,
    ) -> str:
        """Panel-driven formatter: uses current precision + axis prefix for projections."""
        self._ensure_measurement_panel_state()
        formatted = MeasurementPanel.format_distance(
            value_mm, self._measurement_panel_precision,
        )
        if method == MeasurementMethod.FREE:
            return formatted
        axis = {
            MeasurementMethod.PROJECTED_X: "X",
            MeasurementMethod.PROJECTED_Y: "Y",
            MeasurementMethod.PROJECTED_Z: "Z",
        }.get(method, "")
        return f"{axis}: {formatted}" if axis else formatted

    def _format_angle_panel_label(self, value_deg: float) -> str:
        """Panel-driven angle formatter — degrees with the current precision."""
        self._ensure_measurement_panel_state()
        return MeasurementPanel.format_angle_deg(
            value_deg, self._measurement_panel_precision,
        )

    def _refresh_anchors_if_possible(self) -> None:
        """Re-run the hover / anchor overlay refresh if the controller supports it."""
        fn = getattr(self, "_refresh_measurement_anchors", None)
        if fn is not None:
            try:
                fn()
            except (AttributeError, TypeError, RuntimeError):
                log.debug("anchor refresh failed", exc_info=True)

    # ------------------------------------------------------------------
    # Hooks exposed to MeasurementMixin
    # ------------------------------------------------------------------

    def _activate_measurement(self, measurement_id: UUID) -> None:
        """Make *measurement_id* the panel-active one (click-to-select)."""
        self._ensure_measurement_panel_state()
        committed = getattr(self, "_committed_measurements", None)
        if committed is None or measurement_id not in committed:
            return
        if self._active_measurement_id == measurement_id:
            # Already active — just refresh so any external changes re-render.
            self._update_measurement_panel()
            return
        # Activating a *different* committed dim invalidates any open
        # 3-point promote window (that window was tied to the previously
        # active distance). Same-target activations above keep the window
        # since the user hasn't changed context yet.
        clear_cand = getattr(self, "_clear_three_point_angle_candidate", None)
        if clear_cand is not None:
            clear_cand()
        self._active_measurement_id = measurement_id
        self._update_measurement_panel()

    def _on_measurement_committed(self, measurement_id: UUID) -> None:
        """Called from :class:`MeasurementMixin` right after a successful commit."""
        self._ensure_measurement_panel_state()
        self._active_measurement_id = measurement_id
        self._update_measurement_panel()

    # ------------------------------------------------------------------
    # Edge-preview lifecycle (hooks called from MeasurementMixin)
    # ------------------------------------------------------------------

    def _maybe_begin_edge_preview(self, pick: PickResult) -> None:
        """Start a single-edge preview dim if *pick* is a supported edge.

        Hook invoked by :meth:`MeasurementMixin._on_measurement_pick` after the
        first click. ``edge_preview_info`` returns ``None`` for unsupported
        curve types (spline / ellipse / ...) — in that case we silently fall
        through to today's plain edge-anchor behaviour.
        """
        self._ensure_measurement_panel_state()
        info = self._edge_info_for_pick(pick)
        if info is None:
            return
        self._begin_edge_preview(pick, info)

    def _begin_edge_preview(
        self, pick: PickResult, info: EdgePreviewInfo,
    ) -> None:
        """Create the preview ``Measurement`` + viewer dim for *pick*.

        Replaces any prior preview and demotes the current active committed
        measurement so the preview becomes the visually-active dim. The
        preview is **not** yet in ``_committed_measurements``; only Pin
        promotes it there.
        """
        self._tear_down_edge_preview()

        viewer = getattr(self, "_viewer", None)
        if viewer is None:
            return

        # Decide dim kind + headline value from the classification.
        if info.kind == EdgePreviewKind.CIRCLE and info.radius_mm is not None:
            dim_kind = MeasurementType.DIAMETER
            value_mm = 2.0 * float(info.radius_mm)
        elif info.kind == EdgePreviewKind.ARC and info.radius_mm is not None:
            dim_kind = MeasurementType.RADIUS
            value_mm = float(info.radius_mm)
        else:
            dim_kind = MeasurementType.LENGTH
            value_mm = float(info.length_mm)

        preview = Measurement(
            ref1=pick,
            ref2=None,
            values=(
                MeasurementValue(
                    type=dim_kind,
                    value=float(value_mm),
                    unit=MeasurementUnit.MM,
                ),
            ),
        )

        label = self._format_edge_preview_label(
            dim_kind, value_mm, self._measurement_panel_precision,
        )
        anchors = [(pick, None)]

        try:
            if info.kind == EdgePreviewKind.FREEFORM:
                # Freeform (spline / bezier / offset / other): drawing a
                # straight distance line between the polyline endpoints
                # would be misleading (the straight cord is not the arc
                # length). Skip the 3D dim entirely — the panel still
                # shows the Length / Selection block, and the hovered-edge
                # anchor overlay highlights the edge itself.
                pass
            elif dim_kind == MeasurementType.LENGTH:
                add = getattr(viewer, "add_distance_measurement", None)
                if add is None:
                    return
                add(
                    preview.id,
                    info.endpoint_a,
                    info.endpoint_b,
                    label,
                    anchors,
                    MeasurementMethod.FREE,
                    MeasurementType.LENGTH,
                )
            else:
                add_radial = getattr(viewer, "add_radial_measurement", None)
                if add_radial is None or info.center is None or info.mid_point is None:
                    return
                # Fallback normal if classifier didn't resolve one — use
                # world-Z so the radial direction is at least deterministic.
                normal = info.normal if info.normal is not None else (0.0, 0.0, 1.0)
                add_radial(
                    preview.id,
                    dim_kind,
                    info.center,
                    info.mid_point,
                    normal,
                    info.radius_mm or 0.0,
                    label,
                    anchors,
                )
        except (AttributeError, TypeError, RuntimeError, ValueError):
            log.debug("edge-preview viewer setup failed", exc_info=True)
            return

        self._edge_preview_id = preview.id
        self._edge_preview_measurement = preview
        self._edge_preview_info = info
        self._update_measurement_panel()

    def _tear_down_edge_preview(self) -> None:
        """Remove the preview dim from the viewer and clear local state.

        Safe to call when no preview is live — returns immediately. Exposed
        as a soft hook for :meth:`MeasurementMixin._commit_distance_measurement`
        so the preview's visual is cleaned up the moment a committed distance
        replaces it.
        """
        self._ensure_measurement_panel_state()
        mid = self._edge_preview_id
        self._edge_preview_id = None
        self._edge_preview_measurement = None
        self._edge_preview_info = None
        if mid is None:
            return
        viewer = getattr(self, "_viewer", None)
        remove = getattr(viewer, "remove_measurement", None) if viewer else None
        if remove is not None:
            try:
                remove(mid)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("edge-preview remove failed", exc_info=True)

    def _promote_edge_preview_to_committed(self) -> None:
        """Pin button on a live preview: move it into committed + pinned sets."""
        preview = self._edge_preview_measurement
        if preview is None:
            return
        ensure = getattr(self, "_ensure_committed_measurements", None)
        if ensure is not None:
            committed = ensure()
        else:
            committed = getattr(self, "_committed_measurements", None)
            if committed is None:
                committed = {}
                self._committed_measurements = committed
        committed[preview.id] = preview
        self._pinned_measurement_ids.add(preview.id)
        self._active_measurement_id = preview.id
        # Clear preview slot *without* removing the viewer AIS — it's now the
        # committed dim and the viewer already has it displayed.
        self._edge_preview_id = None
        self._edge_preview_measurement = None
        self._edge_preview_info = None
        # Reset the pick flow so the user can start a fresh measurement.
        if hasattr(self, "_reset_measurement_interaction"):
            try:
                self._reset_measurement_interaction()
            except (AttributeError, TypeError, RuntimeError):
                log.debug("pick-reset-after-pin failed", exc_info=True)
        self._refresh_anchors_if_possible()
        self._update_measurement_panel()

    @staticmethod
    def _format_edge_preview_label(
        kind: MeasurementType, value_mm: float, decimals: int,
    ) -> str:
        """3D-viewer label prefix + number. Matches the panel's headline string.

        ``LENGTH`` → ``"Length 12.34 mm"``; ``RADIUS`` → ``"R 12.34 mm"``;
        ``DIAMETER`` → ``"Ø 24.68 mm"``. The body uses
        :meth:`MeasurementPanel.format_distance` so precision stays in sync
        with the side panel.
        """
        formatted = MeasurementPanel.format_distance(value_mm, decimals)
        if kind == MeasurementType.LENGTH:
            return f"Length {formatted}"
        if kind == MeasurementType.RADIUS:
            return f"R {formatted}"
        if kind == MeasurementType.DIAMETER:
            return f"\u00d8 {formatted}"
        return formatted
