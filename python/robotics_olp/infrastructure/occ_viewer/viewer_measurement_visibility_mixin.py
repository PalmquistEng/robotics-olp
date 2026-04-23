"""Show / hide committed dims without removing them from the display dict.

The assembly tree's "Measurements" branch uses checkbox state (painted
as the eye / eye_closed icons via QSS) to toggle visibility. This mixin
implements the viewer-side half: :meth:`set_measurement_visible`
``Erase``-s or ``Display``-s all AIS objects + the text
:class:`Graphic3d_Structure` for a single ``measurement_id`` while
leaving the :class:`_DimensionDisplay` entry intact so the dim can be
restored verbatim on re-check.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from robotics_olp.infrastructure.occ_viewer.viewer_measurement_helpers import (
    _DimensionDisplay,
    _push_to_topmost,
)

log = logging.getLogger(__name__)


class OccViewerMeasurementVisibilityMixin:
    """Per-measurement ``Erase`` / ``Display`` toggle.

    Depends on :class:`OccViewerMeasurementDisplayMixin` for
    ``_ensure_measurement_displays`` /
    ``refresh_measurement_displays_scale``.
    """

    _hidden_measurement_ids: set[UUID]

    def _ensure_hidden_measurement_ids(self) -> set[UUID]:
        ids = getattr(self, "_hidden_measurement_ids", None)
        if ids is None:
            ids = set()
            self._hidden_measurement_ids = ids
        return ids

    def hidden_measurement_ids(self) -> set[UUID]:
        """Snapshot of currently hidden ids (for tree-state sync)."""
        return set(self._ensure_hidden_measurement_ids())

    @staticmethod
    def _entry_ais_bundle(entry: _DimensionDisplay) -> list[Any]:
        """Every AIS object owned by *entry* (dim line, arrows, overlays)."""
        bundle: list[Any] = [entry.line_ais, entry.arrow_ais]
        bundle.extend(entry.extension_ais)
        bundle.extend(entry.extra_ais)
        bundle.extend(entry.anchor_overlays)
        return [ais for ais in bundle if ais is not None]

    def set_measurement_visible(
        self, measurement_id: UUID, visible: bool,
    ) -> None:
        """Toggle on-screen visibility without removing the dim.

        ``Erase`` (not ``Remove``) keeps the :class:`AIS_Shape` objects
        alive so a matching ``Display`` restores them verbatim. On show
        we also re-run the camera-rescale pass so arrows / text
        recompute for the current zoom.
        """
        displays = self._ensure_measurement_displays()  # type: ignore[attr-defined]
        entry = displays.get(measurement_id)
        if entry is None:
            return
        hidden = self._ensure_hidden_measurement_ids()
        ctx = self._viewport.context  # type: ignore[attr-defined]
        if visible:
            if measurement_id not in hidden:
                return
            hidden.discard(measurement_id)
            for ais in self._entry_ais_bundle(entry):
                try:
                    ctx.Display(ais, False)
                    _push_to_topmost(ctx, ais)
                except (TypeError, RuntimeError, AttributeError):
                    log.debug("measurement show failed", exc_info=True)
            if entry.text_struct is not None:
                try:
                    entry.text_struct.Display()
                except (TypeError, RuntimeError, AttributeError):
                    log.debug("text struct show failed", exc_info=True)
            self.refresh_measurement_displays_scale()  # type: ignore[attr-defined]
        else:
            if measurement_id in hidden:
                return
            hidden.add(measurement_id)
            for ais in self._entry_ais_bundle(entry):
                try:
                    ctx.Erase(ais, False)
                except (TypeError, RuntimeError, AttributeError):
                    log.debug("measurement hide failed", exc_info=True)
            if entry.text_struct is not None:
                try:
                    entry.text_struct.Erase()
                except (TypeError, RuntimeError, AttributeError):
                    log.debug("text struct hide failed", exc_info=True)
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass
