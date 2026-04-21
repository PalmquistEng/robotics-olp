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
)
from robotics_olp.domain.model.selection import PickMode, PickResult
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
    "face_centroid": "Face centroid",
}

# Full radio set; the panel respects this order.
_ALL_METHODS: tuple[MeasurementMethod, ...] = (
    MeasurementMethod.PROJECTED_X,
    MeasurementMethod.PROJECTED_Y,
    MeasurementMethod.PROJECTED_Z,
    MeasurementMethod.FREE,
)


class MeasurementPanelMixin:
    """Drives the side-panel view for measurement mode. See module docstring."""

    # Mixin-local state (initialized lazily by :meth:`_ensure_measurement_panel_state`).
    _active_measurement_id: UUID | None
    _pinned_measurement_ids: set[UUID]
    _measurement_panel_precision: int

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
        """
        self._ensure_measurement_panel_state()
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
        # click will commit and replace it.
        first_pick: PickResult | None = getattr(self, "_measurement_first_pick", None)
        if first_pick is not None:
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
        first_pick = getattr(self, "_measurement_first_pick", None)
        effective = None if first_pick is not None else self._active_measurement_id
        try:
            setter(effective)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("viewer.set_measurement_active failed", exc_info=True)

    def _panel_state_from_measurement(
        self, m: Measurement,
    ) -> MeasurementPanelState:
        """Committed-case: distance + mode radio + both Selection blocks."""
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

    # ------------------------------------------------------------------
    # Pick → SelectionInfo
    # ------------------------------------------------------------------

    def _selection_info_from_pick(self, pick: PickResult | None) -> SelectionInfo | None:
        if pick is None:
            return None
        topology = self._topology_label_for(pick)
        part_name = self._pick_part_name(pick)
        coord = self._resolve_pick_world(pick)
        return SelectionInfo(
            topology_label=topology, part_name=part_name, coord_mm=coord,
        )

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

        1. **In-flight pick** — if the user has started a pick sequence (first click
           made, no second yet), drop it without touching any committed dims.
        2. **Active committed measurement** — remove just that one from the domain
           dict + viewer; unpin it; other committed dims (including pinned ones)
           stay visible. The most-recent remaining committed dim becomes active.
        3. **Nothing to clear** — no-op.
        """
        self._ensure_measurement_panel_state()

        # Case 1: mid-pick — cancel the pick, keep committed dims intact.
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
        """Toggle the pinned flag on the currently active committed measurement.

        Pinned measurements are excluded from the pre-commit clear in
        :meth:`_commit_distance_measurement`, so the user can keep older dims visible
        while building a new one.
        """
        self._ensure_measurement_panel_state()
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
        """Push a new projection method to the viewer + reformat the label."""
        viewer = self._viewer
        endpoints_fn = getattr(viewer, "measurement_endpoints", None)
        endpoints = endpoints_fn(measurement_id) if endpoints_fn else None
        if endpoints is None:
            return
        p1, p2 = endpoints
        dist = self._projected_distance_mm(p1, p2, method)
        label = self._format_measurement_panel_label(dist, method)
        set_proj = getattr(viewer, "set_measurement_projection", None)
        if set_proj is not None:
            set_proj(measurement_id, method, label)

    def _reapply_active_measurement_label(self) -> None:
        """Re-push the label for the active measurement after a precision change."""
        mid = self._active_measurement_id
        if mid is None:
            return
        viewer = self._viewer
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
        self._active_measurement_id = measurement_id
        self._update_measurement_panel()

    def _on_measurement_committed(self, measurement_id: UUID) -> None:
        """Called from :class:`MeasurementMixin` right after a successful commit."""
        self._ensure_measurement_panel_state()
        self._active_measurement_id = measurement_id
        self._update_measurement_panel()
