"""SceneController: Python-side authority for scene interaction state.

Receives low-level C++ events (hover_changed, selection_changed) and
translates them into domain-level actions that the existing MainController /
SelectionMixin can consume.

Responsibilities:
  - render_id ↔ UUID translation
  - driving selection state back to C++ when Python logic demands it
  - providing PickResult objects for the controller's state machine
  - future: tool system, multi-select policy from Python side

C++ remains the authority for:
  - GPU picking (ID buffer readback)
  - camera input (orbit/pan/zoom)
  - rendering, outlines, tint
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable
from uuid import UUID

from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.selection import PickMode, PickResult

if TYPE_CHECKING:
    from robotics_olp.infrastructure.bgfx.viewer import BgfxViewer

log = logging.getLogger(__name__)


class SceneController:
    """Bridges C++ viewport events to domain-level Python logic.

    Instantiated once per viewer.  The BgfxViewport widget forwards C++
    callbacks here; this class resolves render IDs and provides clean
    domain events to higher-level controllers.
    """

    def __init__(self, viewer: BgfxViewer) -> None:
        self._viewer = viewer
        self._hovered_render_id: int = -1
        self._selected_render_ids: set[int] = set()

        self._on_hover: Callable[[PickResult | None], None] | None = None
        self._on_selection: Callable[[set[UUID]], None] | None = None

    # -- Public event binding ------------------------------------------------

    def set_hover_handler(self, handler: Callable[[PickResult | None], None]) -> None:
        self._on_hover = handler

    def set_selection_handler(self, handler: Callable[[set[UUID]], None]) -> None:
        self._on_selection = handler

    # -- C++ event receivers (called by BgfxViewport) ------------------------

    def on_hover_changed(self, render_id: int) -> None:
        """Called by C++ when the hovered instance changes."""
        self._hovered_render_id = render_id
        if self._on_hover is None:
            return
        pick = self._viewer._render_id_to_pick(render_id, PickMode.INSTANCE)
        self._on_hover(pick)

    def on_selection_changed(self, render_ids: list[int]) -> None:
        """Called by C++ when the selection set changes (click / Ctrl+click)."""
        self._selected_render_ids = set(render_ids)
        if self._on_selection is None:
            return
        uuids: set[UUID] = set()
        for rid in render_ids:
            ci = self._viewer._id_to_instance.get(rid)
            if ci is not None:
                uuids.add(ci.id)
        self._on_selection(uuids)

    # -- Queries (for higher-level controllers) ------------------------------

    @property
    def hovered_pick(self) -> PickResult | None:
        """Current hovered object as a domain PickResult, or None."""
        return self._viewer._render_id_to_pick(self._hovered_render_id, PickMode.INSTANCE)

    @property
    def selected_uuids(self) -> set[UUID]:
        """Currently selected instance UUIDs."""
        result: set[UUID] = set()
        for rid in self._selected_render_ids:
            ci = self._viewer._id_to_instance.get(rid)
            if ci is not None:
                result.add(ci.id)
        return result

    # -- Python → C++ commands (selection driven from Python) ----------------

    def set_hover(self, uuid: UUID | None) -> None:
        """Push a hover highlight from Python to C++."""
        import olp_renderer

        if uuid is None:
            olp_renderer.set_hovered_id(-1)
            self._hovered_render_id = -1
            return
        rid = self._viewer._instance_uuid_to_render_id(uuid)
        if rid is not None:
            olp_renderer.set_hovered_id(rid)
            self._hovered_render_id = rid
        else:
            olp_renderer.set_hovered_id(-1)
            self._hovered_render_id = -1

    def set_selection(self, uuids: set[UUID]) -> None:
        """Replace the C++ selection with the given domain UUIDs."""
        import olp_renderer

        render_ids: list[int] = []
        for uid in uuids:
            rid = self._viewer._instance_uuid_to_render_id(uid)
            if rid is not None:
                render_ids.append(rid)
        self._selected_render_ids = set(render_ids)
        olp_renderer.set_selected_ids(render_ids)

    def clear_selection(self) -> None:
        """Clear the C++ selection."""
        import olp_renderer

        self._selected_render_ids.clear()
        olp_renderer.clear_selection()

    def set_visibility(self, uuid: UUID, visible: bool) -> None:
        """Set visibility of a single instance."""
        import olp_renderer

        rid = self._viewer._instance_uuid_to_render_id(uuid)
        if rid is not None:
            olp_renderer.set_visibility(rid, visible)

    def set_isolated(self, visible_uuids: set[UUID] | None) -> None:
        """Isolate: show only given instances, hide everything else."""
        import olp_renderer

        if visible_uuids is None:
            for rid in self._viewer._id_to_instance:
                olp_renderer.set_visibility(rid, True)
            return
        visible_rids = set()
        for uid in visible_uuids:
            rid = self._viewer._instance_uuid_to_render_id(uid)
            if rid is not None:
                visible_rids.add(rid)
        for rid in self._viewer._id_to_instance:
            olp_renderer.set_visibility(rid, rid in visible_rids)
