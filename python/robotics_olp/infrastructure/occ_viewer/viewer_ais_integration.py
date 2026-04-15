"""AIS ↔ UUID bridge used by ``OccSceneController`` and selection plumbing."""

from __future__ import annotations

from uuid import UUID


class OccViewerAisIntegrationMixin:
    """Programmatic Hilight, tracked selection UUIDs, and context reads."""

    def _highlight_ais(self, uid: UUID) -> None:
        """Programmatic hover highlight for a single instance (e.g. from scene controller)."""
        ais = self._uuid_to_ais.get(uid)
        if ais is None:
            return
        ctx = self._viewport.context
        self._clear_hover_hilight()
        ctx.Hilight(ais, False)
        self._hover_hilighted.append(ais)
        ctx.UpdateCurrentViewer()

    def _clear_ais_highlight(self) -> None:
        self._clear_hover_hilight()
        self._viewport.context.UpdateCurrentViewer()

    def _set_ais_selection(self, uuids: set[UUID]) -> None:
        self._selected_uids = set(uuids)

    def _clear_ais_selection(self) -> None:
        self._selected_uids = set()

    def find_selected_uuids(self) -> list[UUID]:
        """Return UUIDs of all currently selected objects."""
        return list(self._selected_uids)

    def _read_ais_selected_uuids(self) -> list[UUID]:
        """Read selected UUIDs directly from the AIS context (for click detection)."""
        ctx = self._viewport.context
        result: list[UUID] = []
        ctx.InitSelected()
        while ctx.MoreSelected():
            owner = ctx.SelectedOwner()
            if owner is not None and owner.HasSelectable():
                for uid, ais in self._uuid_to_ais.items():
                    if owner.IsSameSelectable(ais):
                        result.append(uid)
                        break
            ctx.NextSelected()
        return result

    def find_detected_uuid(self) -> UUID | None:
        """Return UUID of the currently AIS-detected (hovered) object."""
        return self._find_detected_uuid()
