"""Selection state machine integration: hover, pick, ghost, isolate."""

from __future__ import annotations

import time

from PySide6.QtCore import QItemSelectionModel, QModelIndex, Qt, QPoint

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.selection import PickMode, PickResult, SelectionScope, VisibilityMode, InspectionMode
from robotics_olp.domain.selection.state_machine import (
    Action,
    EventType,
    SelectionEvent,
    transition,
)
from robotics_olp.ui.widgets.selection_popup import show_selection_popup


class SelectionMixin:
    """Mixin providing selection state machine, viewport hover/pick, ghost, isolate."""

    _HOVER_INTERVAL_S = 0.016  # ~60 Hz
    _hover_processing = False

    @staticmethod
    def _pick_key(result: PickResult | None) -> tuple[object, ...] | None:
        if result is None:
            return None
        return (
            result.mode,
            result.instance_id,
            result.face_index,
            result.edge_index,
            result.vertex_index,
            result.poi_kind,
            result.source_edge_index,
            getattr(result, "source_face_index", None),
            getattr(result, "measurement_face_boundary_only", False),
        )

    def _apply_ghost_for_scope(self) -> None:
        """Apply ghost state from current scope and active_node_id."""
        if self._visibility_mode == VisibilityMode.ISOLATED:
            self._apply_ghost_for_isolated()
            return
        self._viewer.set_inspection_mode(self._inspection_mode, self._active_node_id)
        if self._selection_scope == SelectionScope.GLOBAL:
            self._viewer.set_focused_instance(None)
            self._viewer.set_ghosted_instances(set())
            self._viewer.set_topology_hover_subshape_activation(True)
            return
        if self._selection_scope == SelectionScope.SUBASSEMBLY and self._active_node_id is not None:
            self._viewer.set_focused_instance(None)
            active = self._instances_in_subtree(self._active_node_id)
            all_iids = set(self._instance_lookup.keys())
            ghosted = all_iids - active
            self._viewer.set_ghosted_instances(ghosted)
            self._viewer.set_topology_hover_subshape_activation(True)
            return
        if self._selection_scope == SelectionScope.INSTANCE and self._active_node_id is not None:
            all_iids = set(self._instance_lookup.keys())
            ghosted = all_iids - {self._active_node_id}
            self._viewer.set_topology_hover_subshape_activation(False)
            self._viewer.set_ghosted_instances(ghosted)
            self._viewer.set_focused_instance(self._active_node_id)
            return
        self._viewer.set_focused_instance(None)
        self._viewer.set_ghosted_instances(set())
        self._viewer.set_topology_hover_subshape_activation(True)

    def _apply_ghost_for_isolated(self) -> None:
        """Ghost every isolated instance except the active one (opaque + focused)."""
        vis = getattr(self._viewer, "_isolation_visible_ids", None)
        act = self._active_node_id
        if (
            self._selection_scope == SelectionScope.INSTANCE
            and act is not None
            and vis is not None
            and act in vis
        ):
            inspection_target = act
        else:
            inspection_target = None
        self._viewer.set_inspection_mode(self._inspection_mode, inspection_target)

        if not vis:
            self._viewer.set_focused_instance(None)
            self._viewer.set_ghosted_instances(set())
            self._viewer.set_topology_hover_subshape_activation(True)
            return

        if self._selection_scope == SelectionScope.INSTANCE and act is not None and act in vis:
            self._viewer.set_ghosted_instances(set(vis) - {act})
            self._viewer.set_focused_instance(act)
            self._viewer.set_topology_hover_subshape_activation(False)
            return

        self._viewer.set_focused_instance(None)
        self._viewer.set_ghosted_instances(set())
        self._viewer.set_topology_hover_subshape_activation(True)

    def _dispatch_selection_event(self, event: SelectionEvent) -> None:
        """Run state machine transition and execute returned actions.

        Lightweight UI actions (tree sync, property panel) execute first so the
        user sees immediate visual feedback.  Heavy GPU actions (ghost/isolate
        recalculation) are deferred until after a repaint flush.
        """
        t = transition(
            self._selection_scope,
            self._active_node_id,
            self._visibility_mode,
            self._inspection_mode,
            event,
            root_assembly_id=self._assembly.id if self._assembly else None,
            instances_in_subtree=self._instances_in_subtree,
        )
        self._selection_scope = t.scope
        self._active_node_id = t.active_node_id
        self._visibility_mode = t.visibility_mode
        self._inspection_mode = t.inspection_mode

        for act, payload in t.actions:
            self._execute_action(act, payload)
        self._update_isolate_ui()
        self._maybe_zoom_tree_selection_in_isolate(event)

    def _maybe_zoom_tree_selection_in_isolate(self, event: SelectionEvent) -> None:
        """In isolate mode, fit the camera to a part chosen from the assembly tree only."""
        if not event.from_tree or event.type != EventType.TREE_SELECT_INSTANCE:
            return
        inst = event.instance
        if inst is None or self._visibility_mode != VisibilityMode.ISOLATED:
            return
        if self._selection_scope != SelectionScope.INSTANCE:
            return
        if self._active_node_id != inst.id:
            return
        self._viewer.fit_to_selection({inst.id})

    def _execute_action(self, action: Action, payload: object) -> None:
        """Execute one action returned by the state machine."""
        match action:
            case Action.APPLY_GHOST:
                self._apply_ghost_for_scope()
            case Action.APPLY_ISOLATE:
                visible_ids = payload if payload is None else set(payload)
                self._viewer.set_isolated_instances(visible_ids)
            case Action.SET_SELECTION_HIGHLIGHT:
                self._selection_key = self._pick_key(payload) if payload is not None else None
                if payload is not None and isinstance(payload, PickResult) and payload.mode == PickMode.INSTANCE:
                    self._viewer.set_selection_highlight(None)
                else:
                    self._viewer.set_selection_highlight(payload)
                self._viewer.set_hover_highlight(None)
                self._last_hover_key = None
                self._last_hover_result = None
            case Action.CLEAR_TREE_SELECTION:
                self._set_selected_tree_item(None)
                tree = self._window.assembly_tree
                sel_model = tree.selectionModel()
                if sel_model is not None:
                    self._selecting_from_viewport = True
                    try:
                        sel_model.setCurrentIndex(
                            QModelIndex(), QItemSelectionModel.SelectionFlag.Clear,
                        )
                        tree.clearSelection()
                    finally:
                        self._selecting_from_viewport = False
            case Action.SYNC_TREE_TO_INSTANCE:
                self._select_tree_instance(payload)
                self._set_selected_tree_item(self._instance_items.get(payload))
            case Action.SYNC_TREE_TO_ASSEMBLY:
                self._select_tree_assembly(payload)
                self._set_selected_tree_item(self._assembly_items.get(payload))
            case Action.SHOW_PICK_RESULT:
                self._show_pick_result(payload)
            case Action.SHOW_ROOT_OR_EMPTY:
                self._show_root_or_empty()
            case Action.SHOW_FILE_METADATA:
                self._show_file_metadata(payload)
            case Action.CLEAR_PROPERTIES:
                self._window.property_panel.clear()
                self._last_property_pick_result = None

    def _update_isolate_ui(self) -> None:
        """Update tree dimming and status bar when isolate state changes."""
        tree = self._window.assembly_tree
        isolated = self._visibility_mode == VisibilityMode.ISOLATED
        tree.setProperty("visibilityModeIsolated", isolated)
        tree.viewport().update()
        if isolated and self._active_node_id is not None:
            item = self._instance_items.get(self._active_node_id) or self._assembly_items.get(
                self._active_node_id
            )
            name = item.text() if item else "Selection"
            self._window.widget.statusBar().showMessage(f"Isolated: {name}", 0)
        elif not isolated:
            self._window.widget.statusBar().clearMessage()
        action = getattr(self._window, "action_inspection_mode", None)
        if action is not None:
            action.setChecked(self._inspection_mode == InspectionMode.ON)

    def _on_hover(self, px: int, py: int) -> None:
        if self._hover_processing:
            return
        pos = (px, py)
        if pos == self._last_hover_pos:
            return
        self._last_hover_pos = pos

        now = time.monotonic()
        if now - self._last_hover_time < self._HOVER_INTERVAL_S:
            return
        self._last_hover_time = now

        self._hover_processing = True
        try:
            self._do_hover(px, py)
        finally:
            self._hover_processing = False

    def _do_hover(self, px: int, py: int) -> None:
        if self._selection_scope == SelectionScope.INSTANCE:
            face_pre = self._viewer.pick(px, py, PickMode.FACE)
            if self._window.viewport.is_navigating:
                return
            if face_pre is not None and face_pre.instance_id != self._active_node_id:
                # Ghosted part: instance-level AIS hover (topology maps are for active part only).
                inst_pick = PickResult(
                    mode=PickMode.INSTANCE,
                    instance_id=face_pre.instance_id,
                )
                key = self._pick_key(inst_pick)
                if key == self._last_hover_key:
                    self._viewer.set_hover_highlight(inst_pick)
                else:
                    self._last_hover_key = key
                    if key is not None and key == self._selection_key:
                        self._viewer.set_hover_highlight(None)
                        self._clear_tree_hover()
                        self._last_hover_result = None
                    else:
                        self._viewer.set_hover_highlight(inst_pick)
                self._sync_tree_hover_from_viewport(face_pre)
                self._last_hover_result = face_pre
                return
            result = self._viewer.pick_hover_topology(face_pre)
            if self._window.viewport.is_navigating:
                return
            if result is None:
                inst_result = self._viewer.pick(px, py, PickMode.INSTANCE)
                if self._window.viewport.is_navigating:
                    return
                if inst_result is not None and inst_result.instance_id != self._active_node_id:
                    result = inst_result
            if result is not None and result.instance_id != self._active_node_id:
                inst_pick = PickResult(mode=PickMode.INSTANCE, instance_id=result.instance_id)
                key = self._pick_key(inst_pick)
                if key == self._last_hover_key:
                    self._viewer.set_hover_highlight(inst_pick)
                else:
                    self._last_hover_key = key
                    if key is not None and key == self._selection_key:
                        self._viewer.set_hover_highlight(None)
                        self._clear_tree_hover()
                        self._last_hover_result = None
                    else:
                        self._viewer.set_hover_highlight(inst_pick)
                self._sync_tree_hover_from_viewport(result)
                self._last_hover_result = result
                return
        else:
            result = self._viewer.pick(px, py, PickMode.INSTANCE)
            if self._window.viewport.is_navigating:
                return
        key = self._pick_key(result)
        if key == self._last_hover_key:
            self._viewer.set_hover_highlight(result)
            return
        self._last_hover_key = key
        if key is not None and key == self._selection_key:
            self._viewer.set_hover_highlight(None)
            self._clear_tree_hover()
            self._last_hover_result = None
            return
        self._viewer.set_hover_highlight(result)
        self._sync_tree_hover_from_viewport(result)
        self._last_hover_result = result

    def _on_hover_clear(self) -> None:
        self._last_hover_key = None
        self._last_hover_pos = None
        self._last_hover_result = None
        self._clear_tree_hover()

    def _sync_tree_hover_from_viewport(self, result: PickResult | None) -> None:
        """Sync assembly tree hover row to match viewport hover result."""
        tree = self._window.assembly_tree
        if result is None or self._tree_model is None:
            self._clear_tree_hover()
            return
        item = self._instance_items.get(result.instance_id)
        if item is None:
            self._clear_tree_hover()
            return
        if item is self._tree_selection_item:
            self._clear_tree_hover_visual_only()
            return
        self._tree_hover_item = item
        tree.setProperty("hoverInstanceId", result.instance_id)
        tree.setProperty("hoverAssemblyId", None)
        tree.viewport().update()

    def _instance_display_name(self, instance_id: object) -> str:
        """Display name for an instance (for selection popup)."""
        inst = self._find_instance(instance_id)
        if inst is None:
            return "Component"
        return inst.name or inst.part.metadata.name or "Component"

    def _visible_instance_ids(self) -> set[object] | None:
        """When isolated, return the set of visible instance IDs. Otherwise None (no filter)."""
        if self._visibility_mode != VisibilityMode.ISOLATED:
            return None
        if self._selection_scope == SelectionScope.INSTANCE and self._active_node_id is not None:
            return {self._active_node_id}
        if self._selection_scope == SelectionScope.SUBASSEMBLY and self._active_node_id is not None:
            return self._instances_in_subtree(self._active_node_id)
        return set()

    def _filter_pick_results_by_scope(self, results: list[PickResult]) -> list[PickResult]:
        """Filter pick results to those valid for current scope and visibility."""
        if self._selection_scope == SelectionScope.GLOBAL:
            filtered = [r for r in results if r.mode == PickMode.INSTANCE]
        elif self._selection_scope == SelectionScope.SUBASSEMBLY and self._active_node_id:
            in_subtree = self._instances_in_subtree(self._active_node_id)
            filtered = [
                r for r in results
                if r.mode == PickMode.INSTANCE and r.instance_id in in_subtree
            ]
        elif self._selection_scope == SelectionScope.INSTANCE and self._active_node_id is not None:
            # Popup: ghosted instances (not the active one) + topology of active instance
            filtered = [
                r for r in results
                if (r.mode == PickMode.INSTANCE and r.instance_id != self._active_node_id)
                or (r.mode in (PickMode.FACE, PickMode.EDGE, PickMode.VERTEX, PickMode.POI)
                    and r.instance_id == self._active_node_id)
            ]
        else:
            filtered = results

        # Isolation mode: only include instances that are visible
        visible = self._visible_instance_ids()
        if visible is not None:
            filtered = [r for r in filtered if r.instance_id in visible]
        return filtered

    def _resolve_single_when_all_on_active(self, results: list[PickResult]) -> PickResult | None:
        """When all results are on the active instance, use same rule as viewport hover (AIS order + face adjacency)."""
        if self._selection_scope != SelectionScope.INSTANCE or self._active_node_id is None:
            return None
        if not all(r.instance_id == self._active_node_id for r in results):
            return None
        return self._viewer._choose_pick_from_ordered_hits(results)

    _HOVER_CLICK_THRESHOLD_PX = 8

    def _on_pick(self, px: int, py: int) -> None:
        # If geometry is highlighted from hover, select it directly (skip pick)
        if self._last_hover_result is not None and self._last_hover_pos is not None:
            hx, hy = self._last_hover_pos
            if abs(px - hx) <= self._HOVER_CLICK_THRESHOLD_PX and abs(py - hy) <= self._HOVER_CLICK_THRESHOLD_PX:
                filtered = self._filter_pick_results_by_scope([self._last_hover_result])
                if filtered:
                    self._last_hover_result = None
                    self._dispatch_selection_event(
                        SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=filtered[0]),
                    )
                    return

        # Not in focus mode (GLOBAL/SUBASSEMBLY): single pick, direct select (matches hover highlight)
        if self._selection_scope != SelectionScope.INSTANCE:
            result = self._viewer.pick(px, py, PickMode.INSTANCE)
            if result is None:
                self._dispatch_selection_event(SelectionEvent(type=EventType.CLICK_EMPTY))
                return
            result = self._filter_pick_results_by_scope([result])
            if not result:
                self._dispatch_selection_event(SelectionEvent(type=EventType.CLICK_EMPTY))
                return
            self._dispatch_selection_event(
                SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=result[0]),
            )
            return

        # Focus mode (INSTANCE): pick_all with multi-pass, popup for multiple hits
        exclude_ghosted = self._active_node_id is not None
        results = self._viewer.pick_all(
            px, py,
            exclude_ghosted_from_topology=exclude_ghosted,
            active_instance_id=self._active_node_id,
        )
        results = self._filter_pick_results_by_scope(results)
        if not results:
            self._dispatch_selection_event(SelectionEvent(type=EventType.CLICK_EMPTY))
            return
        if len(results) == 1:
            self._dispatch_selection_event(
                SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=results[0]),
            )
            return
        # All on active instance? Direct topology select, no popup
        direct = self._resolve_single_when_all_on_active(results)
        if direct is not None:
            self._dispatch_selection_event(
                SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=direct),
            )
            return
        # Multiple hits across instances: show Siemens-style selection popup
        viewport = self._window.viewport
        dpr = viewport.devicePixelRatioF()
        logical_x = px / dpr if dpr > 0 else px
        logical_y = py / dpr if dpr > 0 else py
        global_pos = viewport.mapToGlobal(QPoint(int(logical_x), int(logical_y)))
        chosen = show_selection_popup(
            results,
            (global_pos.x(), global_pos.y()),
            self._instance_display_name,
            on_hover=self._viewer.set_hover_highlight,
        )
        if chosen is not None:
            self._dispatch_selection_event(
                SelectionEvent(type=EventType.VIEWPORT_PICK, pick_result=chosen),
            )

    def _on_tree_selection_changed(self, current, _previous) -> None:  # noqa: ANN001
        """When the user clicks an item in the tree, dispatch to state machine."""
        if self._selecting_from_viewport or self._tree_model is None:
            return
        item = self._item_for_index(current)
        if item is None:
            self._dispatch_selection_event(SelectionEvent(type=EventType.CLICK_EMPTY))
            return
        domain_obj = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(domain_obj, ComponentInstance):
            self._dispatch_selection_event(
                SelectionEvent(
                    type=EventType.TREE_SELECT_INSTANCE,
                    instance=domain_obj,
                    from_tree=True,
                ),
            )
        elif isinstance(domain_obj, Assembly):
            self._dispatch_selection_event(
                SelectionEvent(
                    type=EventType.TREE_SELECT_ASSEMBLY,
                    assembly=domain_obj,
                    from_tree=True,
                ),
            )
        else:
            # Measurement rows carry a ``MeasurementTreeRef`` marker —
            # activate the underlying measurement instead of clearing
            # the viewport selection, and leave any other unknown
            # marker alone to avoid stomping selection state.
            from robotics_olp.ui.controllers.measurement_tree_mixin import (
                MeasurementTreeRef,
            )
            if isinstance(domain_obj, MeasurementTreeRef):
                activate = getattr(self, "_activate_measurement", None)
                if activate is not None:
                    activate(domain_obj.measurement_id)
                return
            self._dispatch_selection_event(SelectionEvent(type=EventType.CLICK_EMPTY))
