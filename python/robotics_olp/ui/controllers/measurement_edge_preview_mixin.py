"""Edge-preview lifecycle for the Measurement panel.

An *edge preview* is a single-click ephemeral measurement: the user
clicks one edge, the panel shows length / radius / diameter and the 3D
viewer draws the matching dim. Pinning the preview promotes it into
the committed set; clicking a second feature upgrades it into a normal
two-anchor distance measurement; Clear discards it.

Paired with :mod:`measurement_panel_state_mixin` (builds the panel
state for a live preview) and :mod:`measurement_panel_actions_mixin`
(routes Pin / Clear into the lifecycle methods below).
"""

from __future__ import annotations

import logging

from robotics_olp.domain.model.measurement import (
    Measurement,
    MeasurementMethod,
    MeasurementType,
    MeasurementUnit,
    MeasurementValue,
)
from robotics_olp.domain.model.selection import PickResult
from robotics_olp.domain.services.edge_measurement import (
    EdgePreviewInfo,
    EdgePreviewKind,
)
from robotics_olp.ui.widgets.measurement_panel import MeasurementPanel

log = logging.getLogger(__name__)


class MeasurementEdgePreviewMixin:
    """Owns the ephemeral single-edge preview lifecycle."""

    def _maybe_begin_edge_preview(self, pick: PickResult) -> None:
        """Start a single-edge preview dim if *pick* is a supported edge.

        Hook invoked by :meth:`MeasurementMixin._on_measurement_pick`
        after the first click. ``edge_preview_info`` returns ``None``
        for picks without a classifiable edge — in that case we
        silently fall through to today's plain edge-anchor behaviour.
        """
        self._ensure_measurement_panel_state()
        info = self._edge_info_for_pick(pick)
        if info is None:
            return
        self._begin_edge_preview(pick, info)

    def _begin_edge_preview(
        self, pick: PickResult, info: EdgePreviewInfo,
    ) -> None:
        """Create the preview :class:`Measurement` + viewer dim for *pick*.

        Replaces any prior preview and demotes the current active
        committed measurement so the preview becomes the visually-
        active dim. The preview is **not** yet in
        ``_committed_measurements``; only Pin promotes it there.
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
                # Freeform (spline / bezier / offset / other): drawing
                # a straight distance line between the polyline
                # endpoints would be misleading (the straight cord is
                # not the arc length). Skip the 3D dim entirely — the
                # panel still shows the Length / Selection block, and
                # the hovered-edge anchor overlay highlights the edge
                # itself.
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
                # Fallback normal if classifier didn't resolve one —
                # use world-Z so the radial direction is at least
                # deterministic.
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

        Safe to call when no preview is live — returns immediately.
        Exposed as a soft hook for
        :meth:`MeasurementMixin._commit_distance_measurement` so the
        preview's visual is cleaned up the moment a committed distance
        replaces it.
        """
        self._ensure_measurement_panel_state()
        mid = self._edge_preview_id
        self._edge_preview_id = None
        self._edge_preview_measurement = None
        self._edge_preview_info = None
        if mid is None:
            return
        # Drop any per-preview precision override — if the preview
        # is being promoted instead of torn down, the caller takes
        # the ``_promote_edge_preview_to_committed`` path which does
        # not reach this method.
        precisions = getattr(self, "_measurement_precisions", None)
        if precisions is not None:
            precisions.pop(mid, None)
        coord_systems = getattr(self, "_measurement_coord_systems", None)
        if coord_systems is not None:
            coord_systems.pop(mid, None)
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
        # Clear preview slot *without* removing the viewer AIS — it's
        # now the committed dim and the viewer already has it
        # displayed.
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
        """3D-viewer label prefix + number.

        ``LENGTH`` → ``"12.34 mm"`` (no prefix — the panel's Selection
        block already tells the user it's an edge length, so repeating
        it in 3D is noise).
        ``RADIUS`` → ``"R 12.34 mm"``; ``DIAMETER`` → ``"Ø 24.68 mm"``
        (kept — ``R`` vs ``Ø`` is the sole visual cue for arc vs
        closed circle at a glance).
        """
        formatted = MeasurementPanel.format_distance(value_mm, decimals)
        if kind == MeasurementType.RADIUS:
            return f"R {formatted}"
        if kind == MeasurementType.DIAMETER:
            return f"\u00d8 {formatted}"
        return formatted
