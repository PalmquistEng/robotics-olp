"""Panel *write* path: button handlers + projection / precision application.

Handles the Clear / Pin / precision / mode-radio signals emitted by the
Measurement panel, and the companion operations that mutate the active
measurement's projection or label in response. Paired with
:mod:`measurement_panel_state_mixin` (read path) and
:mod:`measurement_edge_preview_mixin` (edge-preview lifecycle).
"""

from __future__ import annotations

import logging
from uuid import UUID

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.measurement import (
    Measurement,
    MeasurementCoordinateSystem,
    MeasurementMethod,
    MeasurementType,
)
from robotics_olp.ui.widgets.measurement_panel import MeasurementPanel

log = logging.getLogger(__name__)


class MeasurementPanelActionsMixin:
    """Panel button handlers + measurement mutation (projection / label)."""

    # ------------------------------------------------------------------
    # Panel wiring
    # ------------------------------------------------------------------

    def _connect_measurement_panel(self) -> None:
        """Wire the panel's Qt signals to controller handlers. Call once in __init__."""
        self._ensure_measurement_panel_state()
        panel = self._measurement_panel()
        if panel is None:
            return
        panel.clear_requested.connect(self._on_measurement_panel_clear)
        panel.pin_requested.connect(self._on_measurement_panel_pin)
        panel.precision_changed.connect(self._on_measurement_panel_precision_changed)
        panel.coord_system_changed.connect(
            self._on_measurement_panel_coord_system_changed,
        )
        panel.method_changed.connect(self._on_measurement_panel_method_changed)
        panel.extreme_changed.connect(self._on_measurement_panel_extreme_changed)
        # Undo is wired separately by :class:`MeasurementPanelUndoMixin`
        # so the step-back logic lives in its own module.
        connect_undo = getattr(self, "_connect_measurement_panel_undo", None)
        if connect_undo is not None:
            connect_undo(panel)

    def _set_measurement_panel_mode(self, active: bool) -> None:
        """Swap the left-bottom panel and refresh.

        Called from ``_on_measurement_toggled``. Committed measurements
        (and therefore the pin set + active id) survive mode toggles —
        only a model load or the Clear button wipes them. That matches
        existing behaviour in :class:`MeasurementMixin`: toggling mode
        off doesn't erase the committed dims from the 3D scene.

        Ephemeral state (an edge preview that hasn't been pinned yet)
        does *not* survive mode-off — it's mid-interaction UI that
        should disappear with the tool, same as an in-flight first
        pick.
        """
        self._ensure_measurement_panel_state()
        if not active:
            self._tear_down_edge_preview()
        swap = getattr(self._window, "set_measurement_panel_active", None)
        if swap is not None:
            swap(bool(active))
        self._update_measurement_panel()

    # ------------------------------------------------------------------
    # Panel button handlers
    # ------------------------------------------------------------------

    def _on_measurement_panel_clear(self) -> None:
        """Clear only the *selected* measurement (or the in-flight pick).

        Priority:

        1. **Edge preview** — tear down the ephemeral single-edge
           preview and reset the pick state without touching any
           committed dims.
        2. **In-flight pick** — drop the first-click anchor without
           touching any committed dims.
        3. **Active committed measurement** — remove just that one from
           the domain dict + viewer; unpin it; other committed dims
           (including pinned ones) stay visible. The most-recent
           remaining committed dim becomes active.
        4. **Nothing to clear** — no-op.
        """
        self._ensure_measurement_panel_state()
        # Panel Clear is an explicit "I'm done with this" action — it
        # closes any outstanding 3-point promote window so a subsequent
        # point pick starts a fresh measurement instead of silently
        # upgrading into an angle. Safe no-op if MeasurementMixin
        # hasn't set the attribute.
        clear_cand = getattr(self, "_clear_three_point_angle_candidate", None)
        if clear_cand is not None:
            clear_cand()

        # Case 1: tear down a live edge preview.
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

        # Case 3: remove just the active measurement.
        mid = self._active_measurement_id
        if self._remove_committed_measurement(mid):
            return

        # Case 4: nothing to clear — still refresh so the UI matches state.
        self._update_measurement_panel()

    def _remove_committed_measurement(self, measurement_id: UUID | None) -> bool:
        """Delete one committed measurement + its panel-side bookkeeping.

        Shared by the panel's Clear button (when it lands on a committed
        dim) and the assembly-tree "Delete" context-menu action. Returns
        ``True`` when a measurement was removed, ``False`` otherwise —
        callers that wrap this (e.g. Clear) can fall through to their
        own idle-path refresh on ``False``.

        Cleans up:

        * ``_committed_measurements`` — the authoritative dict
        * ``_pinned_measurement_ids`` — drop the pin if any
        * ``_measurement_precisions`` — drop the per-dim precision override
        * coord-system stamp (via :meth:`_discard_coord_system`)
        * viewer AIS objects (via ``remove_measurement``)

        Active-id reselection: the most-recently-added remaining dim,
        or ``None`` when the dict is empty. The panel refresh also
        resyncs the tree (see :meth:`_update_measurement_panel`).
        """
        if measurement_id is None:
            return False
        committed: dict[UUID, Measurement] | None = getattr(
            self, "_committed_measurements", None,
        )
        if committed is None or measurement_id not in committed:
            return False
        committed.pop(measurement_id, None)
        self._pinned_measurement_ids.discard(measurement_id)
        self._measurement_precisions.pop(measurement_id, None)
        self._discard_coord_system(measurement_id)
        remove = getattr(self._viewer, "remove_measurement", None)
        if remove is not None:
            remove(measurement_id)
        # Reselect if we just removed the active dim; otherwise leave
        # the panel's active id alone so deleting an off-screen row
        # from the tree doesn't yank the user out of their current
        # context.
        if self._active_measurement_id == measurement_id:
            self._active_measurement_id = (
                next(reversed(committed)) if committed else None
            )
        self._refresh_anchors_if_possible()
        self._update_measurement_panel()
        return True

    def _on_measurement_panel_pin(self) -> None:
        """Promote an edge preview, or toggle pin on the active committed dim.

        * When an **edge preview** is live, Pin promotes it: the
          ephemeral :class:`Measurement` moves into
          ``_committed_measurements``, is added to the pinned set so
          the next two-click commit won't wipe it, and the pick state
          resets so the user can start a fresh measurement.
        * Otherwise, Pin toggles the pinned flag on the currently
          active committed measurement. Pinned measurements are
          excluded from the pre-commit clear in
          :meth:`_commit_distance_measurement`.
        """
        self._ensure_measurement_panel_state()
        # Pinning commits the user's choice — any outstanding 3-point
        # promote window is moot at this point (they chose the
        # distance).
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
        """Apply a precision change only to the dim the panel is showing.

        The dropdown is *per-measurement*: the target is the currently
        active committed dim or the live edge preview. When neither
        exists we update the panel default so the next measurement
        inherits the user's choice. Other measurements keep whatever
        precision they were stamped with — the tree rows and their 3D
        labels are not touched.
        """
        self._ensure_measurement_panel_state()
        d = max(0, min(8, int(decimals)))
        preview = self._edge_preview_measurement
        committed = getattr(self, "_committed_measurements", None) or {}
        active_id = self._active_measurement_id
        target_id: UUID | None = None
        if preview is not None:
            target_id = preview.id
        elif active_id is not None and active_id in committed:
            target_id = active_id
        if target_id is not None:
            self._measurement_precisions[target_id] = d
        else:
            # No specific dim: the dropdown represents the panel default
            # (used for the next committed measurement and as fallback
            # for any dim without its own override).
            self._measurement_panel_precision = d
        # Re-push only the active dim's 3D label — every other dim
        # stays at whatever precision it was committed with.
        self._reapply_active_measurement_label()
        self._update_measurement_panel()

    def _on_measurement_panel_coord_system_changed(self, cs: object) -> None:
        """Per-measurement CS dropdown: affects only the active dim / default."""
        if not isinstance(cs, MeasurementCoordinateSystem):
            return
        self._ensure_measurement_panel_state()
        preview = self._edge_preview_measurement
        committed = getattr(self, "_committed_measurements", None) or {}
        active_id = self._active_measurement_id
        target_id: UUID | None = (
            preview.id if preview is not None
            else (active_id if active_id in committed else None)
        )
        if target_id is not None:
            self._stamp_coord_system(target_id, cs)
            if target_id in committed:
                method_fn = getattr(self._viewer, "measurement_method", None)
                method = (
                    method_fn(target_id) if method_fn else None
                ) or MeasurementMethod.FREE
                self._apply_measurement_method(target_id, method)
        else:
            self._measurement_coord_system_default = cs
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

    def _on_measurement_panel_extreme_changed(self, extreme: object) -> None:
        """Apply a MIN / MAX extent chosen via the extreme radios.

        Re-runs the anchor resolver with the new extreme (keeping the
        current projection method), then pushes the new anchors +
        label to the viewer.
        """
        if extreme not in (MeasurementMethod.MIN, MeasurementMethod.MAX):
            return
        self._ensure_measurement_panel_state()
        mid = self._active_measurement_id
        if mid is None:
            return
        # Read current projection so the method stays sticky; only the
        # extreme dimension changes.
        viewer = self._viewer
        method_fn = getattr(viewer, "measurement_method", None)
        method = method_fn(mid) if method_fn else None
        if method is None:
            method = MeasurementMethod.FREE
        set_extreme = getattr(viewer, "set_measurement_distance_extreme", None)
        if set_extreme is not None:
            try:
                set_extreme(mid, extreme)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("set_measurement_distance_extreme failed", exc_info=True)
        self._apply_measurement_method(mid, method)
        self._update_measurement_panel()

    # ------------------------------------------------------------------
    # Measurement application helpers
    # ------------------------------------------------------------------

    def _apply_measurement_method(
        self, measurement_id: UUID, method: MeasurementMethod,
    ) -> None:
        """Push a new projection method to the viewer + reformat the label.

        When the measurement has edge anchors, recompute their world
        positions for the new method (3D nearest-pair for ``FREE``;
        axial-nearest-pair for ``PROJECTED_X/Y/Z``) so the visible
        anchors actually correspond to the reported projected distance.

        ANGLE measurements take a short-circuit path — only MIN / MAX
        are valid methods, the values are pre-computed at commit time,
        and the viewer rebuilds the arc from the stored min / max
        radians based on ``entry.method``. No anchor recompute needed.
        """
        viewer = self._viewer
        committed = getattr(self, "_committed_measurements", None)
        measurement = committed.get(measurement_id) if committed else None
        decimals = self._precision_for(measurement_id)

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
            label = self._format_angle_panel_label(chosen_deg, decimals)
            set_proj = getattr(viewer, "set_measurement_projection", None)
            if set_proj is not None:
                set_proj(measurement_id, method, label)
            return

        # Edge-kind dims (pinned previews of single edges) carry their
        # own value + prefix conventions (``Ø …``, ``R …``, ``Length …``)
        # that the distance-dim path below would strip. They also don't
        # respond to projection methods — only precision changes flow
        # through here. Reformat the stored scalar with the edge-
        # preview helper and push it straight to the viewer via
        # ``set_measurement_label`` so the Ø / R / Length prefix is
        # preserved.
        if value_type in (
            MeasurementType.RADIUS,
            MeasurementType.DIAMETER,
            MeasurementType.LENGTH,
        ):
            assert measurement is not None  # value_type came from measurement.values
            value_mm = float(measurement.values[0].value)
            label = self._format_edge_preview_label(
                value_type, value_mm, decimals,
            )
            set_label = getattr(viewer, "set_measurement_label", None)
            if set_label is not None:
                try:
                    set_label(measurement_id, label)
                except (AttributeError, TypeError, RuntimeError):
                    log.debug("edge-dim label refresh failed", exc_info=True)
            return

        # Resolve current extreme so the recompute respects MIN / MAX.
        extreme_fn = getattr(viewer, "measurement_distance_extreme", None)
        extreme = extreme_fn(measurement_id) if extreme_fn else None
        if extreme not in (MeasurementMethod.MIN, MeasurementMethod.MAX):
            extreme = MeasurementMethod.MIN

        recompute = getattr(self, "_anchors_for_method", None)
        anchors: tuple[Point3, Point3] | None = None
        if (
            measurement is not None
            and measurement.ref1 is not None
            and measurement.ref2 is not None
            and recompute is not None
        ):
            try:
                anchors = recompute(
                    measurement.ref1, measurement.ref2, method, extreme,
                )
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
        # CS-aware projection: for LOCAL + projected method, the axis is
        # the part's local X/Y/Z expressed in world space. ``None`` means
        # either world CS or FREE (both handled by the world-axis
        # fallback inside the viewer).
        axis_world_dir = self._axis_world_dir_for_measurement(
            measurement, method,
        )
        if axis_world_dir is not None:
            dist = self._projected_distance_along_axis(p1, p2, axis_world_dir)
        else:
            dist = self._projected_distance_mm(p1, p2, method)
        label = self._format_measurement_panel_label(
            dist, method, extreme, decimals,
        )
        set_proj = getattr(viewer, "set_measurement_projection", None)
        if set_proj is not None:
            set_proj(measurement_id, method, label, anchors, axis_world_dir)

    def _reapply_active_measurement_label(self) -> None:
        """Re-push the label for the active measurement after a precision change.

        Two cases:

        * **Edge preview** — re-render the viewer's label for the
          ephemeral preview using the new decimal count. No geometry
          change, just text.
        * **Committed distance dim** — reformat and push via the method
          path, which also keeps the projection + label aligned.
        """
        viewer = getattr(self, "_viewer", None)
        if viewer is None:
            return

        # Edge preview precedence — it's the visually-active dim while
        # alive.
        preview = self._edge_preview_measurement
        info = self._edge_preview_info
        if preview is not None and info is not None:
            from robotics_olp.domain.services.edge_measurement import EdgePreviewKind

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
                dim_kind, value_mm, self._precision_for(preview.id),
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
        self,
        value_mm: float,
        method: MeasurementMethod,
        extreme: MeasurementMethod = MeasurementMethod.MIN,  # noqa: ARG002
        decimals: int | None = None,
    ) -> str:
        """Panel-driven formatter: axis prefix on projections, no extent tag.

        The MIN / MAX distinction is communicated by the side-panel
        radios — keeping it out of the 3D label reduces visual noise
        on screen. *extreme* is retained in the signature so existing
        callers don't have to change. *decimals* is supplied by the
        caller (via :meth:`_precision_for`) when formatting a specific
        measurement's label; callers that omit it get the panel default.
        """
        self._ensure_measurement_panel_state()
        d = self._measurement_panel_precision if decimals is None else decimals
        formatted = MeasurementPanel.format_distance(value_mm, d)
        if method == MeasurementMethod.FREE:
            return formatted
        axis = {
            MeasurementMethod.PROJECTED_X: "X",
            MeasurementMethod.PROJECTED_Y: "Y",
            MeasurementMethod.PROJECTED_Z: "Z",
        }.get(method, "")
        return f"{axis}: {formatted}" if axis else formatted

    def _format_angle_panel_label(
        self, value_deg: float, decimals: int | None = None,
    ) -> str:
        """Panel-driven angle formatter — degrees at the given precision.

        *decimals* is per-measurement (resolved via :meth:`_precision_for`)
        when the caller has a target dim; callers without one get the
        panel default.
        """
        self._ensure_measurement_panel_state()
        d = self._measurement_panel_precision if decimals is None else decimals
        return MeasurementPanel.format_angle_deg(value_deg, d)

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
        # 3-point promote window (that window was tied to the
        # previously active distance). Same-target activations above
        # keep the window since the user hasn't changed context yet.
        clear_cand = getattr(self, "_clear_three_point_angle_candidate", None)
        if clear_cand is not None:
            clear_cand()
        self._active_measurement_id = measurement_id
        self._update_measurement_panel()

    def _on_measurement_committed(self, measurement_id: UUID) -> None:
        """Called from :class:`MeasurementMixin` right after a successful commit.

        Stamps the current default CS onto the new dim and — when that
        default is non-world — re-runs the projection path so the 3D
        dim line aligns with the local axis on the first render.
        """
        self._ensure_measurement_panel_state()
        self._ensure_measurement_coord_state()
        if measurement_id not in self._measurement_coord_systems:
            self._stamp_coord_system(measurement_id)
        self._active_measurement_id = measurement_id
        committed = getattr(self, "_committed_measurements", None) or {}
        if (
            self._coord_system_for(measurement_id)
            != MeasurementCoordinateSystem.WORLD
            and measurement_id in committed
        ):
            method_fn = getattr(self._viewer, "measurement_method", None)
            method = (
                method_fn(measurement_id) if method_fn else None
            ) or MeasurementMethod.FREE
            self._apply_measurement_method(measurement_id, method)
        self._update_measurement_panel()
