"""Tear down AIS state and release the viewport."""


class OccViewerLifecycleMixin:
    """Cleanup when the viewer is discarded."""

    def shutdown(self) -> None:
        self._scene_csys_remove()
        self._clear_hover_hilight()
        self._clear_selection_overlay()
        try:
            self.clear_sections()
        except (AttributeError, TypeError, RuntimeError):
            pass
        self._focused_uid = None
        self._face_map = None
        self._edge_map = None
        self._vertex_map = None
        self._uuid_to_ais.clear()
        self._uuid_to_instance.clear()
        self._wf_edge_overlays.clear()
        self._ghosted_uids.clear()
        self._selected_uids.clear()
        self._viewport.cleanup()
