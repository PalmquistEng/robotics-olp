"""Material assignment dialog — loads layout from material_dialog.ui."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QFile, QIODevice, Qt
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QLabel,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from robotics_olp.domain.model.material import Material
from robotics_olp.domain.services.material_library import MaterialLibrary

_UI_PATH = Path(__file__).parent / "material_dialog.ui"


class MaterialDialog:
    """Wraps a QDialog loaded from .ui with category tree, search, and info panel."""

    def __init__(
        self,
        library: MaterialLibrary,
        *,
        show_apply_children: bool = False,
        current_material: Material | None = None,
        parent: QWidget | None = None,
    ) -> None:
        self._library = library
        self._selected_name: str | None = None
        self._cleared = False

        loader = QUiLoader()
        ui_file = QFile(str(_UI_PATH))
        if not ui_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f"Cannot open UI file: {_UI_PATH}")
        self._dialog: QDialog = loader.load(ui_file, parent)  # type: ignore[assignment]
        ui_file.close()

        self._search: QLineEdit = self._dialog.findChild(QLineEdit, "searchBox")  # type: ignore[assignment]
        self._tree: QTreeWidget = self._dialog.findChild(QTreeWidget, "materialTree")  # type: ignore[assignment]
        self._info: QLabel = self._dialog.findChild(QLabel, "infoLabel")  # type: ignore[assignment]
        self._apply_cb: QCheckBox = self._dialog.findChild(QCheckBox, "applyChildrenCheckBox")  # type: ignore[assignment]
        self._clear_btn: QPushButton = self._dialog.findChild(QPushButton, "clearButton")  # type: ignore[assignment]

        if show_apply_children:
            self._apply_cb.setVisible(True)

        self._search.textChanged.connect(self._on_search)
        self._tree.itemSelectionChanged.connect(self._on_selection_changed)
        self._tree.itemDoubleClicked.connect(self._on_double_click)
        self._clear_btn.clicked.connect(self._on_clear)

        self._populate()
        self._select_current(current_material)

    def _populate(self, filter_text: str = "") -> None:
        self._tree.clear()
        q = filter_text.lower()
        for cat, mats in self._library.by_category().items():
            filtered = [m for m in mats if not q or q in m.name.lower() or q in cat.lower()]
            if not filtered:
                continue
            cat_item = QTreeWidgetItem([cat])
            cat_item.setFlags(cat_item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            for mat in filtered:
                child = QTreeWidgetItem([mat.name])
                child.setData(0, Qt.ItemDataRole.UserRole, mat.name)
                cat_item.addChild(child)
            self._tree.addTopLevelItem(cat_item)
        self._tree.expandAll()

    def _select_current(self, material: Material | None) -> None:
        if material is None:
            return
        for i in range(self._tree.topLevelItemCount()):
            cat_item = self._tree.topLevelItem(i)
            for j in range(cat_item.childCount()):
                child = cat_item.child(j)
                if child.data(0, Qt.ItemDataRole.UserRole) == material.name:
                    self._tree.setCurrentItem(child)
                    return

    def _on_search(self, text: str) -> None:
        self._populate(text)

    def _on_selection_changed(self) -> None:
        items = self._tree.selectedItems()
        if not items:
            self._selected_name = None
            self._info.setText("")
            return
        name = items[0].data(0, Qt.ItemDataRole.UserRole)
        if name is None:
            self._selected_name = None
            self._info.setText("")
            return
        self._selected_name = name
        mat = self._library.get(name)
        if mat:
            self._info.setText(
                f"<b>{mat.name}</b><br>"
                f"Category: {mat.category}<br>"
                f"Density: {mat.density:.0f} kg/m³<br>"
                f"Metallic: {mat.metallic:.2f}<br>"
                f"Roughness: {mat.roughness:.2f}",
            )

    def _on_double_click(self, item: QTreeWidgetItem, _col: int) -> None:
        name = item.data(0, Qt.ItemDataRole.UserRole)
        if name is not None:
            self._selected_name = name
            self._dialog.accept()

    def _on_clear(self) -> None:
        self._cleared = True
        self._dialog.accept()

    def exec(self) -> bool:
        """Show the dialog modally. Returns True if user accepted."""
        return self._dialog.exec() == QDialog.DialogCode.Accepted

    @property
    def selected_material(self) -> Material | None:
        """The chosen material, or None if cleared / nothing selected."""
        if self._cleared:
            return None
        if self._selected_name:
            return self._library.get(self._selected_name)
        return None

    @property
    def is_cleared(self) -> bool:
        """True if user explicitly clicked 'Clear Material'."""
        return self._cleared

    @property
    def apply_to_children(self) -> bool:
        return self._apply_cb.isChecked()
