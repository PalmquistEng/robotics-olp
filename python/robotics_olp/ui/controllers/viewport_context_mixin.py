"""Viewport right-click context menu: operates on current selection, reuses tree menu logic."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QMenu

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.selection import PickMode, VisibilityMode
from robotics_olp.domain.selection.state_machine import EventType, SelectionEvent


class ViewportContextMenuMixin:
    """Mixin providing 3D viewport right-click context menu for current selection."""

    def _on_viewport_right_click(self, px: int, py: int) -> None:
        """Show context menu: global menu when clicking empty, else menu for current selection."""
        hit = self._viewer.pick(px, py, PickMode.INSTANCE)
        if hit is None:
            self._show_global_context_menu(px, py)
            return

        domain_obj = self._get_current_selection_domain()
        if domain_obj is None:
            self._show_global_context_menu(px, py)
            return

        self._show_context_menu_for_selection(domain_obj, px, py)

    def _get_current_selection_domain(self) -> Assembly | ComponentInstance | None:
        """Return the currently selected Assembly or ComponentInstance, or None."""
        if self._active_node_id is None:
            return None
        item = self._instance_items.get(self._active_node_id) or self._assembly_items.get(
            self._active_node_id
        )
        if item is None:
            return None
        obj = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(obj, (Assembly, ComponentInstance)):
            return obj
        return None

    def _show_context_menu_for_selection(
        self, domain_obj: Assembly | ComponentInstance, px: int, py: int
    ) -> None:
        """Show context menu for the selected assembly or instance."""
        viewport = self._window.viewport
        dpr = viewport.devicePixelRatioF()
        logical_x = px / dpr if dpr > 0 else px
        logical_y = py / dpr if dpr > 0 else py
        global_pos = viewport.mapToGlobal(QPoint(int(logical_x), int(logical_y)))

        is_root = (
            self._assembly is not None
            and isinstance(domain_obj, Assembly)
            and domain_obj.id is not None
            and self._assembly.id == domain_obj.id
        )
        show_all_visible = getattr(self, "_visibility_mode", None) == VisibilityMode.ISOLATED

        # Parent must be a top-level window (e.g. QMainWindow), not the native
        # viewport widget — otherwise Qt warns: QWidgetWindow must be a top level window.
        menu = QMenu(self._window.widget)

        if is_root:
            if show_all_visible:
                menu.addAction("Show All", lambda: self._dispatch_selection_event(
                    SelectionEvent(type=EventType.TREE_SHOW_ALL),
                ))
            menu.addSeparator()
            menu.addAction("Assign Material…", lambda: self._assign_material_dialog(domain_obj))
            menu.addAction("Clear Material Override", lambda: self._clear_material_override(domain_obj))
            menu.addSeparator()
            menu.addAction("Zoom All", self._viewer.fit_all)
        else:
            can_isolate = (
                (isinstance(domain_obj, ComponentInstance) and domain_obj.id is not None)
                or (isinstance(domain_obj, Assembly) and domain_obj.id is not None)
            )
            if can_isolate:
                menu.addAction("Isolate", lambda: self._viewport_isolate(domain_obj))
                menu.addAction("Hide", lambda: self._viewport_hide(domain_obj))
            if show_all_visible:
                menu.addAction("Show All", lambda: self._dispatch_selection_event(
                    SelectionEvent(type=EventType.TREE_SHOW_ALL),
                ))
            menu.addSeparator()
            menu.addAction("Assign Material…", lambda: self._assign_material_dialog(domain_obj))
            menu.addAction("Clear Material Override", lambda: self._clear_material_override(domain_obj))
            menu.addSeparator()
            menu.addAction("Zoom to Selection", lambda: self._zoom_to_selection(domain_obj))

        menu.exec(global_pos)

    def _viewport_isolate(self, domain_obj: Assembly | ComponentInstance) -> None:
        """Isolate the given instance or assembly."""
        if isinstance(domain_obj, ComponentInstance):
            self._dispatch_selection_event(
                SelectionEvent(type=EventType.TREE_SELECT_INSTANCE, instance=domain_obj),
            )
        else:
            self._dispatch_selection_event(
                SelectionEvent(type=EventType.TREE_SELECT_ASSEMBLY, assembly=domain_obj),
            )
        self._dispatch_selection_event(SelectionEvent(type=EventType.TREE_ISOLATE))

    def _viewport_hide(self, domain_obj: Assembly | ComponentInstance) -> None:
        """Hide *domain_obj* by unchecking its tree row.

        Setting the tree item's check-state fires ``_on_item_changed`` which
        already handles the full hide flow: flipping ``ComponentInstance.visible``,
        calling ``viewer.update_visibility`` for parts, and recursing into child
        rows for assemblies. That keeps the tree's eye icon and the 3D view in
        sync without duplicating the logic here.
        """
        item = self._instance_items.get(domain_obj.id) or self._assembly_items.get(
            domain_obj.id,
        )
        if item is None:
            return
        item.setCheckState(Qt.CheckState.Unchecked)

    def _show_global_context_menu(self, px: int, py: int) -> None:
        """No selection: Show All, Zoom All."""
        viewport = self._window.viewport
        dpr = viewport.devicePixelRatioF()
        logical_x = px / dpr if dpr > 0 else px
        logical_y = py / dpr if dpr > 0 else py
        global_pos = viewport.mapToGlobal(QPoint(int(logical_x), int(logical_y)))

        show_all_visible = getattr(self, "_visibility_mode", None) == VisibilityMode.ISOLATED

        menu = QMenu(self._window.widget)
        if show_all_visible:
            menu.addAction("Show All", lambda: self._dispatch_selection_event(
                SelectionEvent(type=EventType.TREE_SHOW_ALL),
            ))
            menu.addSeparator()
        menu.addAction("Zoom All", self._viewer.fit_all)

        menu.exec(global_pos)
