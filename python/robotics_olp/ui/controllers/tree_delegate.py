"""Tree delegate for assembly tree: paints selection (green) and hover (muted accent) rows."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QPalette, QPainter
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem, QTreeView

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance

_ASSEMBLY_ICON_SIZE = 24
_ASSEMBLY_ROOT_ICON_SIZE = 30


class TreeDelegate(QStyledItemDelegate):
    """Paints tree rows without default selection highlight; lets branch lines draw by style."""

    def __init__(self, tree: QTreeView) -> None:
        super().__init__(tree)
        self._tree = tree

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index,
    ) -> None:
        opt = QStyleOptionViewItem(option)
        opt.state &= ~(QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_HasFocus)
        domain_obj = index.data(Qt.ItemDataRole.UserRole)
        is_root_row = not index.parent().isValid()
        if is_root_row:
            opt.decorationSize = QSize(_ASSEMBLY_ROOT_ICON_SIZE, _ASSEMBLY_ROOT_ICON_SIZE)
        elif isinstance(domain_obj, Assembly):
            opt.decorationSize = QSize(_ASSEMBLY_ICON_SIZE, _ASSEMBLY_ICON_SIZE)
        selected_inst_id = self._tree.property("selectedInstanceId")
        selected_asm_id = self._tree.property("selectedAssemblyId")
        hover_inst_id = self._tree.property("hoverInstanceId")
        hover_asm_id = self._tree.property("hoverAssemblyId")
        is_selected_row = (
            domain_obj is not None
            and (
                (isinstance(domain_obj, ComponentInstance) and domain_obj.id == selected_inst_id)
                or (isinstance(domain_obj, Assembly) and domain_obj.id == selected_asm_id)
            )
        )
        is_hover_row = (
            domain_obj is not None
            and (
                (isinstance(domain_obj, ComponentInstance) and domain_obj.id == hover_inst_id)
                or (isinstance(domain_obj, Assembly) and domain_obj.id == hover_asm_id)
            )
        )
        white = QColor(255, 255, 255)
        green = QColor(45, 106, 79)
        if is_hover_row:
            painter.fillRect(option.rect, QColor(255, 228, 205))
            for group in (QPalette.ColorGroup.Normal, QPalette.ColorGroup.Inactive, QPalette.ColorGroup.Disabled):
                opt.palette.setColor(group, QPalette.ColorRole.Text, QColor(0, 0, 0))
                opt.palette.setColor(group, QPalette.ColorRole.HighlightedText, QColor(0, 0, 0))
        elif is_selected_row:
            painter.fillRect(option.rect, green)
            for group in (QPalette.ColorGroup.Normal, QPalette.ColorGroup.Inactive, QPalette.ColorGroup.Disabled):
                opt.palette.setColor(group, QPalette.ColorRole.Text, white)
                opt.palette.setColor(group, QPalette.ColorRole.HighlightedText, white)
        super().paint(painter, opt, index)
