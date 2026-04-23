"""Bridge between :class:`MeasurementMixin` state and :class:`MeasurementPanel`.

The panel is purely a view: it doesn't own any measurement logic. This
mixin lives on :class:`MainController` and does two things:

1. **Render** — after any pick / commit / projection change the
   controller calls :meth:`_update_measurement_panel`, which builds a
   :class:`MeasurementPanelState` from current controller state and
   hands it to ``panel.set_state``.
2. **React** — the panel's Qt signals are wired back here so
   Clear / Pin / precision dropdown / mode radio all translate into
   domain + viewer calls (``_clear_committed_measurements``,
   ``set_measurement_projection``, etc.).

The mixin tracks a small amount of extra state not owned by
:class:`MeasurementMixin`:

* ``_active_measurement_id`` — the committed measurement currently
  reflected in the panel. Set on commit and by click-to-activate.
* ``_pinned_measurement_ids`` — ids that survive the "one-at-a-time"
  pre-commit clear. Toggled from the Pin button.
* ``_measurement_panel_precision`` — default decimals used when
  formatting new dim labels and the panel dropdown when no
  measurement is active.
* ``_measurement_precisions`` — per-measurement precision overrides
  keyed by id; precision edits only touch the currently active
  measurement / live preview.
* ``_edge_preview_*`` — the ephemeral single-edge preview slot.

The implementation is split across three sibling mixins — state
assembly, button actions, and edge-preview lifecycle — so each module
stays readable. This file is just the composition facade.
"""

from __future__ import annotations

from uuid import UUID

from robotics_olp.domain.model.measurement import Measurement
from robotics_olp.domain.services.edge_measurement import EdgePreviewInfo
from robotics_olp.ui.controllers.measurement_edge_preview_mixin import (
    MeasurementEdgePreviewMixin,
)
from robotics_olp.ui.controllers.measurement_panel_actions_mixin import (
    MeasurementPanelActionsMixin,
)
from robotics_olp.ui.controllers.measurement_panel_state_mixin import (
    MeasurementPanelStateMixin,
)
from robotics_olp.ui.controllers.measurement_panel_undo_mixin import (
    MeasurementPanelUndoMixin,
)


class MeasurementPanelMixin(
    MeasurementPanelStateMixin,
    MeasurementPanelActionsMixin,
    MeasurementPanelUndoMixin,
    MeasurementEdgePreviewMixin,
):
    """Drives the side-panel view for measurement mode. See module docstring."""

    # Mixin-local state (initialized lazily by
    # :meth:`_ensure_measurement_panel_state` on the state mixin).
    _active_measurement_id: UUID | None
    _pinned_measurement_ids: set[UUID]
    _measurement_panel_precision: int
    _measurement_precisions: dict[UUID, int]
    # Edge-preview slot — at most one live at a time. A preview is a
    # *displayed* dimension that hasn't been committed yet: tied to a
    # single EDGE first-pick, torn down on [Clear] / second-click /
    # mode toggle, promoted into ``_committed_measurements`` on [Pin].
    _edge_preview_id: UUID | None
    _edge_preview_measurement: Measurement | None
    _edge_preview_info: EdgePreviewInfo | None
