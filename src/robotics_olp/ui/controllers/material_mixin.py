"""Context menu and material assignment for assembly tree."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMenu

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.material import Material
from robotics_olp.domain.services.material_library import MaterialLibrary
from robotics_olp.ui.material_dialog import MaterialDialog
from robotics_olp.domain.selection.state_machine import EventType, SelectionEvent


class MaterialMixin:
    """Mixin providing tree context menu (Isolate, Show All, Assign Material)."""

    def _on_tree_context_menu(self, pos) -> None:  # noqa: ANN001
        index = self._window.assembly_tree.indexAt(pos)
        if not index.isValid() or self._tree_model is None:
            return
        item = self._tree_model.itemFromIndex(index)
        if item is None:
            return
        domain_obj = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(domain_obj, (ComponentInstance, Assembly)):
            return

        # Ensure the right-clicked item stays selected (Qt may not select on right-click)
        self._selecting_from_viewport = True
        try:
            self._window.assembly_tree.setCurrentIndex(index)
            self._set_selected_tree_item(item)
        finally:
            self._selecting_from_viewport = False

        menu = QMenu(self._window.widget)
        can_isolate = (
            (isinstance(domain_obj, ComponentInstance) and domain_obj.id is not None)
            or (isinstance(domain_obj, Assembly) and domain_obj.id is not None)
        )
        if can_isolate:
            isolate_action = menu.addAction("Isolate")
        show_all_action = menu.addAction("Show All")
        menu.addSeparator()
        assign_action = menu.addAction("Assign Material…")
        clear_action = menu.addAction("Clear Material Override")

        chosen = menu.exec(self._window.assembly_tree.viewport().mapToGlobal(pos))
        if can_isolate and chosen is isolate_action:
            if isinstance(domain_obj, ComponentInstance):
                self._dispatch_selection_event(
                    SelectionEvent(type=EventType.TREE_SELECT_INSTANCE, instance=domain_obj),
                )
            else:
                self._dispatch_selection_event(
                    SelectionEvent(type=EventType.TREE_SELECT_ASSEMBLY, assembly=domain_obj),
                )
            self._dispatch_selection_event(SelectionEvent(type=EventType.TREE_ISOLATE))
        elif chosen is show_all_action:
            self._dispatch_selection_event(SelectionEvent(type=EventType.TREE_SHOW_ALL))
        elif chosen is assign_action:
            self._assign_material_dialog(domain_obj)
        elif chosen is clear_action:
            self._clear_material_override(domain_obj)

    def _assign_material_dialog(self, target: ComponentInstance | Assembly) -> None:
        current_mat = target.material_override if isinstance(target, (ComponentInstance, Assembly)) else None

        dlg = MaterialDialog(
            self._material_library,
            show_apply_children=isinstance(target, Assembly),
            current_material=current_mat,
            parent=self._window.widget,
        )
        if not dlg.exec():
            return

        material = dlg.selected_material

        if isinstance(target, Assembly):
            target.material_override = material
            self._apply_pbr_for_node(target, material)
            if dlg.apply_to_children:
                self._apply_material_recursive(target, material)
        elif isinstance(target, ComponentInstance):
            target.material_override = material
            self._viewer.apply_material_pbr(target.id, material)

        self._window.widget.statusBar().showMessage(
            f"Material: {material.name if material else 'cleared'}", 3000,
        )

    def _apply_material_recursive(
        self, node: Assembly | ComponentInstance, material: Material | None,
    ) -> None:
        """Set material override on all descendants and update PBR uniforms."""
        if isinstance(node, ComponentInstance):
            node.material_override = material
            self._viewer.apply_material_pbr(node.id, material)
        elif isinstance(node, Assembly):
            node.material_override = material
            for child in node.nodes:
                self._apply_material_recursive(child, material)

    def _apply_pbr_for_node(self, node: Assembly | ComponentInstance, material: Material | None) -> None:
        """Update PBR uniforms for all instances under *node* (non-recursive for domain data)."""
        if isinstance(node, ComponentInstance):
            self._viewer.apply_material_pbr(node.id, material)
        elif isinstance(node, Assembly):
            for child in node.nodes:
                self._apply_pbr_for_node(child, material)

    def _clear_material_override(self, target: ComponentInstance | Assembly) -> None:
        if isinstance(target, ComponentInstance):
            target.material_override = None
            self._viewer.apply_material_pbr(target.id, None)
        elif isinstance(target, Assembly):
            target.material_override = None
            self._apply_pbr_for_node(target, None)
        self._window.widget.statusBar().showMessage("Material override cleared", 3000)
