"""Per-instance visibility, ghosting, isolation, inspection, and user transparency."""

from __future__ import annotations

from uuid import UUID

from robotics_olp.domain.model.selection import InspectionMode


class OccViewerVisibilityMixin:
    """Display/erase instances and transparency-driven visual modes."""

    _GHOST_TRANSPARENCY = 0.85

    def update_visibility(self, instance_id: UUID, visible: bool) -> None:
        ais = self._uuid_to_ais.get(instance_id)
        if ais is None:
            return
        ctx = self._viewport.context
        if visible:
            self._manual_hidden_instance_ids.discard(instance_id)
            ctx.Display(ais, False)
        else:
            self._manual_hidden_instance_ids.add(instance_id)
            ctx.Erase(ais, False)
        self._sync_wireframe_overlay_visibility()
        ctx.UpdateCurrentViewer()

    def _restore_instance_transparency(self, uid: UUID) -> None:
        """Clear ghost transparency and re-apply the instance's model transparency."""
        ais = self._uuid_to_ais.get(uid)
        ci = self._uuid_to_instance.get(uid)
        if ais is None or ci is None:
            return
        ctx = self._viewport.context
        orig_t = ci.effective_visual().transparency
        if orig_t > 0:
            ctx.SetTransparency(ais, orig_t, False)
        else:
            ctx.UnsetTransparency(ais, False)

    def set_ghosted_instances(self, ghosted_ids: set[UUID]) -> None:
        ctx = self._viewport.context
        newly_ghosted = ghosted_ids - self._ghosted_uids
        newly_restored = self._ghosted_uids - ghosted_ids
        if not newly_ghosted and not newly_restored:
            return

        with self._suspend_immediate_view_redraw():
            for uid in newly_ghosted:
                ais = self._uuid_to_ais.get(uid)
                if ais is None:
                    continue
                ctx.SetTransparency(ais, self._GHOST_TRANSPARENCY, False)

            for uid in newly_restored:
                self._restore_instance_transparency(uid)

        self._ghosted_uids = set(ghosted_ids)
        self._sync_wireframe_overlay_visibility()
        ctx.UpdateCurrentViewer()

    def set_isolated_instances(self, visible_ids: set[UUID] | None) -> None:
        self._isolation_visible_ids = set(visible_ids) if visible_ids is not None else None
        ctx = self._viewport.context
        for uid, ais in self._uuid_to_ais.items():
            if visible_ids is None or uid in visible_ids:
                ctx.Display(ais, False)
            else:
                ctx.Erase(ais, False)
        self._sync_wireframe_overlay_visibility()
        ctx.UpdateCurrentViewer()
        self._update_scene_coordinate_axes()

    def set_inspection_mode(self, mode: InspectionMode, active_id: UUID | None) -> None:
        if mode == InspectionMode.ON and active_id is not None:
            ais = self._uuid_to_ais.get(active_id)
            if ais is not None:
                self._viewport.context.SetTransparency(ais, 0.7, True)
                self._inspection_active_uid = active_id
        elif mode == InspectionMode.OFF and getattr(self, "_inspection_active_uid", None) is not None:
            uid = self._inspection_active_uid
            self._inspection_active_uid = None
            if uid not in self._ghosted_uids:
                ais = self._uuid_to_ais.get(uid)
                ci = self._uuid_to_instance.get(uid)
                if ais is not None and ci is not None:
                    orig_t = ci.effective_visual().transparency
                    if orig_t > 0:
                        self._viewport.context.SetTransparency(ais, orig_t, True)
                    else:
                        self._viewport.context.UnsetTransparency(ais, True)
        self._sync_wireframe_overlay_visibility()

    def set_user_transparency(self, instance_id: UUID, alpha: float | None) -> None:
        ais = self._uuid_to_ais.get(instance_id)
        if ais is None:
            return
        ctx = self._viewport.context
        if alpha is not None:
            ctx.SetTransparency(ais, 1.0 - alpha, True)
        else:
            ci = self._uuid_to_instance.get(instance_id)
            orig_t = ci.effective_visual().transparency if ci else 0.0
            ctx.SetTransparency(ais, orig_t, True)
        self._sync_wireframe_overlay_visibility()
        ctx.UpdateCurrentViewer()
