"""Tree delegate for assembly tree: paints selection (green) and hover (muted accent) rows."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QPalette, QPainter
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem, QTreeView

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.ui.controllers.measurement_tree_mixin import (
    MeasurementsRootMarker,
    MeasurementTreeRef,
)

_ASSEMBLY_ICON_SIZE = 24
_ASSEMBLY_ROOT_ICON_SIZE = 30
# Measurement root uses a smaller icon than the assembly root: the
# ``measurement.svg`` artwork has a larger intrinsic viewBox and gets
# clipped at the top / bottom if rendered at the full 30px root size.
_MEASUREMENT_ROOT_ICON_SIZE = 20

# Light-grey hover fill for tree rows (applies to both geometry and
# measurement rows). Replaces the previous orange-tinted fill to keep
# the hover affordance subtle.
_HOVER_FILL = QColor(230, 230, 230)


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
        if isinstance(domain_obj, MeasurementsRootMarker):
            opt.decorationSize = QSize(
                _MEASUREMENT_ROOT_ICON_SIZE, _MEASUREMENT_ROOT_ICON_SIZE,
            )
        elif is_root_row:
            opt.decorationSize = QSize(_ASSEMBLY_ROOT_ICON_SIZE, _ASSEMBLY_ROOT_ICON_SIZE)
        elif isinstance(domain_obj, Assembly):
            opt.decorationSize = QSize(_ASSEMBLY_ICON_SIZE, _ASSEMBLY_ICON_SIZE)
        selected_inst_id = self._tree.property("selectedInstanceId")
        selected_asm_id = self._tree.property("selectedAssemblyId")
        hover_inst_id = self._tree.property("hoverInstanceId")
        hover_asm_id = self._tree.property("hoverAssemblyId")
        hover_measurement_id = self._tree.property("hoverMeasurementId")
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
                or (
                    isinstance(domain_obj, MeasurementTreeRef)
                    and domain_obj.measurement_id == hover_measurement_id
                )
            )
        )
        white = QColor(255, 255, 255)
        green = QColor(45, 106, 79)
        if is_hover_row:
            painter.fillRect(option.rect, _HOVER_FILL)
            for group in (QPalette.ColorGroup.Normal, QPalette.ColorGroup.Inactive, QPalette.ColorGroup.Disabled):
                opt.palette.setColor(group, QPalette.ColorRole.Text, QColor(0, 0, 0))
                opt.palette.setColor(group, QPalette.ColorRole.HighlightedText, QColor(0, 0, 0))
        elif is_selected_row:
            painter.fillRect(option.rect, green)
            for group in (QPalette.ColorGroup.Normal, QPalette.ColorGroup.Inactive, QPalette.ColorGroup.Disabled):
                opt.palette.setColor(group, QPalette.ColorRole.Text, white)
                opt.palette.setColor(group, QPalette.ColorRole.HighlightedText, white)
        super().paint(painter, opt, index)
