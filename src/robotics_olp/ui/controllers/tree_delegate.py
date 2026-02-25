"""Tree delegate for assembly tree: paints selection (green) and hover (yellow) rows."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QPalette, QPainter
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem, QTreeView

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance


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
        # Larger icon for root and assembly only; part keeps default size
        if isinstance(domain_obj, Assembly):
            opt.decorationSize = QSize(24, 24)
        elif isinstance(domain_obj, ComponentInstance):
            opt.decorationSize = QSize(16, 16)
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
            painter.fillRect(option.rect, QColor(255, 255, 0))
            opt.palette.setColor(QPalette.ColorGroup.Normal, QPalette.ColorRole.Text, QColor(0, 0, 0))
        elif is_selected_row:
            painter.fillRect(option.rect, green)
            opt.palette.setColor(QPalette.ColorGroup.Normal, QPalette.ColorRole.Text, white)
        super().paint(painter, opt, index)
