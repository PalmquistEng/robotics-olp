"""OCC scene controller: maps domain UUIDs to AIS_Shape handles.

Bridges AIS selection/hover events with the domain-level PickResult /
UUID-based selection model that the UI controllers expect.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable
from uuid import UUID

from OCC.Core.AIS import AIS_InteractiveObject

from robotics_olp.domain.model.selection import PickMode, PickResult

if TYPE_CHECKING:
    from robotics_olp.infrastructure.occ_viewer.viewer import OccViewer

log = logging.getLogger(__name__)


class OccSceneController:
    """Bridges AIS interactive objects to domain-level Python logic.

    Maintains bidirectional UUID <-> AIS_InteractiveObject mapping so that
    AIS selection events can be translated to domain UUIDs and vice versa.
    """

    def __init__(self, viewer: OccViewer) -> None:
        self._viewer = viewer
        self._hovered_uuid: UUID | None = None
        self._selected_uuids: set[UUID] = set()

        self._on_hover: Callable[[PickResult | None], None] | None = None
        self._on_selection: Callable[[set[UUID]], None] | None = None

    # -- Public event binding ------------------------------------------------

    def set_hover_handler(self, handler: Callable[[PickResult | None], None]) -> None:
        self._on_hover = handler

    def set_selection_handler(self, handler: Callable[[set[UUID]], None]) -> None:
        self._on_selection = handler

    # -- AIS <-> UUID lookup (uses OCC-level identity comparison) ------------

    def read_detected_uuid(self) -> UUID | None:
        """Read the currently AIS-detected (hovered) UUID from the context."""
        return self._viewer.find_detected_uuid()

    def read_selected_uuids(self) -> list[UUID]:
        """Read the currently AIS-selected UUIDs from the context."""
        return self._viewer.find_selected_uuids()

    # -- Event receivers (called by OccViewport) -----------------------------

    def on_hover_changed(self, uid: UUID | None) -> None:
        """Called when the AIS-detected (hovered) object changes."""
        self._hovered_uuid = uid
        if self._on_hover is None:
            return
        if uid is not None:
            pick = PickResult(mode=PickMode.INSTANCE, instance_id=uid)
        else:
            pick = None
        self._on_hover(pick)

    def on_selection_changed(self, uuids: list[UUID]) -> None:
        """Called when AIS selection changes (click)."""
        self._selected_uuids = set(uuids)
        if self._on_selection is not None:
            self._on_selection(set(uuids))

    # -- Queries (for higher-level controllers) ------------------------------

    @property
    def hovered_pick(self) -> PickResult | None:
        if self._hovered_uuid is None:
            return None
        return PickResult(mode=PickMode.INSTANCE, instance_id=self._hovered_uuid)

    @property
    def selected_uuids(self) -> set[UUID]:
        return set(self._selected_uuids)

    # -- Python -> AIS commands ----------------------------------------------

    def set_hover(self, uuid: UUID | None) -> None:
        """Push hover highlight from Python to AIS."""
        self._hovered_uuid = uuid
        if uuid is None:
            self._viewer._clear_ais_highlight()
        else:
            self._viewer._highlight_ais(uuid)

    def set_selection(self, uuids: set[UUID]) -> None:
        """Replace AIS selection with given domain UUIDs."""
        self._selected_uuids = uuids
        self._viewer._set_ais_selection(uuids)

    def clear_selection(self) -> None:
        """Clear the AIS selection."""
        self._selected_uuids.clear()
        self._viewer._clear_ais_selection()

    def set_visibility(self, uuid: UUID, visible: bool) -> None:
        self._viewer.update_visibility(uuid, visible)

    def set_isolated(self, visible_uuids: set[UUID] | None) -> None:
        self._viewer.set_isolated_instances(visible_uuids)
