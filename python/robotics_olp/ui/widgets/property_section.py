"""Reusable property section: collapsible with arrow header. Loads from .ui."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QFile, QIODevice, Qt
from PySide6.QtUiTools import QUiLoader
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QFormLayout,
    QFrame,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

_UI_PATH = Path(__file__).parent / "property_section.ui"

_ARROW_EXPANDED = "▼"
_ARROW_COLLAPSED = "►"


class PropertySection(QWidget):
    """Collapsible section with arrow header. Labels left, values right. Text is selectable for copy."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        loader = QUiLoader()
        ui_file = QFile(str(_UI_PATH))
        if not ui_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f"Cannot open UI file: {_UI_PATH}")
        root: QFrame = loader.load(ui_file)  # type: ignore[assignment]
        ui_file.close()

        root.setParent(self)
        self._root = root
        self._title = title
        self._expanded = True

        self._header_btn: QPushButton = root.findChild(QPushButton, "headerButton")  # type: ignore[assignment]
        self._content = root.findChild(QWidget, "content")
        self._form: QFormLayout = self._content.layout()  # type: ignore[assignment]
        self._form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self._header_btn.setText(f"{_ARROW_EXPANDED} {title}")
        font = self._header_btn.font()
        font.setBold(True)
        self._header_btn.setFont(font)
        self._header_btn.clicked.connect(self._on_header_clicked)

        # Self-contained styling: rounded card + bold, left-aligned header. Keeping
        # this on the section (rather than the parent panel) means every use site
        # — Properties panel, Measurement panel, future panels — gets the same
        # look without each one having to reapply the stylesheet. The selector is
        # scoped to the inner ``#section`` QFrame + its direct header button so
        # siblings aren't affected.
        root.setObjectName("section")
        root.setStyleSheet("""
            QFrame#section {
                border: 1px solid #d0d0d0;
                border-radius: 6px;
                margin-top: 6px;
            }
            QFrame#section > QPushButton {
                text-align: left;
                padding: 6px 8px;
                font-weight: 600;
            }
            QFrame#section QLabel { text-align: left; }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(root)

    def _on_header_clicked(self) -> None:
        """Toggle expanded/collapsed state."""
        self._expanded = not self._expanded
        arrow = _ARROW_EXPANDED if self._expanded else _ARROW_COLLAPSED
        self._header_btn.setText(f"{arrow} {self._title}")
        self._content.setVisible(self._expanded)

    def add_row(self, label: str, value: str) -> None:
        """Add a property row. Label on left, value on right. Both selectable for copy. No wrap."""
        display_label = f"{label}:" if label and not label.endswith(":") else label
        label_widget = QLabel(display_label)
        label_widget.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        label_widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label_widget.setWordWrap(False)
        label_widget.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
        value_label = QLabel(value)
        value_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        value_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        value_label.setWordWrap(False)
        value_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        value_label.setMinimumWidth(80)
        self._form.addRow(label_widget, value_label)

    def add_spanning_text(self, text: str, *, bold: bool = True) -> None:
        """Add a single full-width line (no label/value split).

        Useful for the "Edge Midpoint (Part A)"-style summary line that sits
        above the X/Y/Z rows in measurement selection sections. Uses
        ``QFormLayout.addRow(QWidget)`` which spans both columns.
        """
        w = QLabel(text)
        w.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        w.setWordWrap(False)
        if bold:
            f = w.font()
            f.setBold(True)
            w.setFont(f)
        self._form.addRow(w)

    def add_spanning_widget(self, widget: QWidget) -> None:
        """Add an arbitrary widget as a full-width row.

        Escape hatch for sections that need richer content than label/value pairs
        (e.g. the Measurement panel's Dimension section, which embeds a radio
        row). The form layout keeps the left-aligned rhythm of the surrounding
        rows.
        """
        self._form.addRow(widget)

    def add_widget_row(self, label: str, widget: QWidget) -> None:
        """Add a row with a text label on the left and an arbitrary widget on the
        right. Keeps the section's label column alignment consistent with
        :meth:`add_row` so a mix of text-value and widget rows still aligns.
        """
        display_label = f"{label}:" if label and not label.endswith(":") else label
        label_widget = QLabel(display_label)
        label_widget.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        label_widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label_widget.setWordWrap(False)
        label_widget.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
        self._form.addRow(label_widget, widget)

    def set_content_top_margin(
        self, px: int, header_vpad_px: int = 4,
    ) -> None:
        """Tighten the whole header-button-to-first-row gap.

        The visible vertical gap between the ``▼ Title`` button and the
        first content row is the sum of three things:

        * the header button's bottom padding (from the shared
          stylesheet, normally 6 px);
        * the outer ``sectionLayout`` spacing between the button and the
          content widget (Qt default, style-dependent);
        * the content ``QFormLayout``'s ``topMargin`` (10 px from the
          .ui file).

        Callers specify the desired total via *px* (form top margin,
        clamped ≥ 0) and *header_vpad_px* (header button top + bottom
        padding, clamped ≥ 0). Keeping the button's top and bottom
        padding symmetric ensures the ``▼ Title`` / ``▶ Title`` text is
        vertically centered inside the bordered section, even when the
        section is collapsed (no content widget below). The outer
        layout spacing is zeroed so the gap is fully determined by
        these two knobs. Used by the Measurement panel for a denser
        layout; the Properties panel keeps the shared defaults.
        """
        target = max(0, int(px))
        vpad = max(0, int(header_vpad_px))

        # 1) Form's own top margin — the dominant contributor to the
        #    expanded-state header-to-first-row gap.
        left, _top, right, bottom = self._form.getContentsMargins()
        self._form.setContentsMargins(left, target, right, bottom)

        # 2) Outer QVBoxLayout (headerButton -> content) — Qt's default
        #    style spacing would add ~6 px on top of the margin above.
        outer = self._root.layout()
        if outer is not None:
            outer.setSpacing(0)

        # 3) Header button padding — scoped stylesheet override so only
        #    this section's button shrinks; the shared class stylesheet
        #    still governs default instances elsewhere. Keep vertical
        #    padding symmetric so the text stays centered whether the
        #    section is expanded or collapsed.
        self._header_btn.setStyleSheet(
            f"QPushButton {{ text-align: left;"
            f" padding: {vpad}px 8px {vpad}px 8px;"
            f" font-weight: 600; }}",
        )

    def set_expanded(self, expanded: bool) -> None:
        """Programmatically set expanded/collapsed state (matches the arrow toggle)."""
        if expanded == self._expanded:
            return
        self._expanded = expanded
        arrow = _ARROW_EXPANDED if self._expanded else _ARROW_COLLAPSED
        self._header_btn.setText(f"{arrow} {self._title}")
        self._content.setVisible(self._expanded)

    def clear(self) -> None:
        """Remove all rows."""
        while self._form.rowCount():
            self._form.removeRow(0)
