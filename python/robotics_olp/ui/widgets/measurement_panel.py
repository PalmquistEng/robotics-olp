"""Measurement side panel — replaces the Properties panel while Measure mode is on.

The panel is **state-driven**: the controller builds a :class:`MeasurementPanelState`
snapshot after every pick / commit / projection change and hands it to
:meth:`MeasurementPanel.set_state`. The panel itself owns no measurement logic — it
just renders what it's told and emits Qt signals when the user interacts with the
toolbar (``Clear`` / ``Pin`` / precision) or the mode selector.

States displayed:

* **Idle** (no pick, no active committed measurement) → "No measurement selected".
* **First pick only** → "Selection 1" block showing topology, part name, and coord.
* **Committed (two picks)** → distance label + mode radio (X / Y / Z / 3D) +
  Selection 1 and Selection 2 blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.measurement import MeasurementMethod
from robotics_olp.ui.widgets.property_section import PropertySection


@dataclass(frozen=True)
class SelectionInfo:
    """Human-readable info for one anchor (used in Selection 1 / Selection 2)."""

    topology_label: str          # e.g. "Vertex", "Edge midpoint", "Face centroid"
    part_name: str               # display name of the owning ComponentInstance
    coord_mm: Point3 | None      # world-space anchor coord, or None (e.g. raw edge pick)


@dataclass(frozen=True)
class MeasurementPanelState:
    """Immutable snapshot of everything the panel needs to render one frame.

    ``active_method`` / ``distance_mm`` / ``selection2`` are ``None`` until there is a
    committed measurement; ``selection1`` is populated after the first pick.
    ``pinned`` reflects whether the active measurement is marked as "keep after
    commit". ``precision_decimals`` and ``available_methods`` let the panel sync its
    toolbar + radio widgets with controller state.
    """

    selection1: SelectionInfo | None = None
    selection2: SelectionInfo | None = None
    distance_mm: float | None = None
    active_method: MeasurementMethod | None = None
    pinned: bool = False
    precision_decimals: int = 3
    has_active_measurement: bool = False
    available_methods: tuple[MeasurementMethod, ...] = field(default=())


# Radio button order matches the user's UX spec: X, Y, Z, 3D.
_METHOD_ORDER: tuple[MeasurementMethod, ...] = (
    MeasurementMethod.PROJECTED_X,
    MeasurementMethod.PROJECTED_Y,
    MeasurementMethod.PROJECTED_Z,
    MeasurementMethod.FREE,
)

_METHOD_LABELS: dict[MeasurementMethod, str] = {
    MeasurementMethod.PROJECTED_X: "X",
    MeasurementMethod.PROJECTED_Y: "Y",
    MeasurementMethod.PROJECTED_Z: "Z",
    MeasurementMethod.FREE: "3D",
}

# Precision dropdown: label → decimal count. "0.1234"-style preview makes it obvious
# to the user what the output will look like, which is easier to scan than "N decimals".
_PRECISION_OPTIONS: tuple[tuple[str, int], ...] = (
    ("0", 0),
    ("0.1", 1),
    ("0.12", 2),
    ("0.123", 3),
    ("0.1234", 4),
    ("0.12345", 5),
    ("0.123456", 6),
    ("0.1234567", 7),
    ("0.12345678", 8),
)


class MeasurementPanel(QWidget):
    """Side panel showing the active measurement / picks + projection controls.

    Signals are emitted on user interaction; the controller is responsible for
    turning them into state changes and calling :meth:`set_state` to refresh.
    """

    clear_requested = Signal()
    pin_requested = Signal()
    method_changed = Signal(object)          # MeasurementMethod
    precision_changed = Signal(int)          # decimals (0-8)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._updating = False  # re-entrancy guard while we programmatically set widgets
        self._state = MeasurementPanelState()

        # The panel is a flat vertical stack of top-level :class:`PropertySection`
        # cards — matching the Properties panel (File Information / Structure /
        # Physical Properties / …). Toolbar controls (Clear / Pin / Precision)
        # sit *above* the sections as a thin mode toolbar; everything below
        # belongs to one independent, collapsible section.
        #
        # The whole stack lives inside a ``QScrollArea`` so it behaves like the
        # Properties panel: content can grow beyond the dock height (e.g. both
        # selection sections expanded with long coord strings) and the user
        # scrolls vertically instead of the text being clipped / compressed.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded,
        )
        self._scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded,
        )

        content = QWidget()
        self._scroll.setWidget(content)
        outer.addWidget(self._scroll)

        root = QVBoxLayout(content)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(10)

        # --- Toolbar row: Clear / Pin ---------------------------------------
        # Both buttons share the same minimum width (measured from the widest
        # label the Pin button ever shows — "Pinned") so the pair reads as a
        # symmetric toolbar regardless of checked state.
        buttons_row = QHBoxLayout()
        buttons_row.setSpacing(6)

        self._btn_clear = QPushButton("Clear")
        self._btn_clear.setToolTip(
            "Remove the currently selected measurement (or cancel an in-flight pick)",
        )
        self._btn_clear.clicked.connect(self.clear_requested.emit)

        self._btn_pin = QPushButton("Pin")
        self._btn_pin.setCheckable(True)
        self._btn_pin.setToolTip(
            "Pin this measurement so the next two-click commit doesn't replace it",
        )
        self._btn_pin.clicked.connect(self._on_pin_clicked)

        btn_fm = self._btn_clear.fontMetrics()
        # "Pinned" is the widest label these two buttons show; pad for native
        # button chrome so the label is never tight against the border.
        btn_min_w = max(
            btn_fm.horizontalAdvance("Clear"),
            btn_fm.horizontalAdvance("Pinned"),
        ) + 28
        self._btn_clear.setMinimumWidth(btn_min_w)
        self._btn_pin.setMinimumWidth(btn_min_w)

        buttons_row.addWidget(self._btn_clear)
        buttons_row.addWidget(self._btn_pin)
        buttons_row.addStretch(1)
        root.addLayout(buttons_row)

        # --- Precision row (own line so the full "0.12345678" option fits) --
        precision_row = QHBoxLayout()
        precision_row.setSpacing(6)
        precision_row.addWidget(QLabel("Precision"))

        self._precision_combo = QComboBox()
        for label, decimals in _PRECISION_OPTIONS:
            self._precision_combo.addItem(label, decimals)
        self._precision_combo.setCurrentIndex(3)  # default: 3 decimals
        self._precision_combo.currentIndexChanged.connect(self._on_precision_changed)
        self._precision_combo.setToolTip(
            "Decimal places shown in the measurement label",
        )
        # Fixed width — a touch larger than the widest real option
        # ("0.12345678", i.e. 9 decimals' worth of glyphs) so the combo doesn't
        # resize as the user cycles entries and always leaves a small margin
        # between text and dropdown arrow. Using a sample with one extra digit
        # ("0.123456789") gives the "slightly larger" feel without looking bulky.
        fm = self._precision_combo.fontMetrics()
        # Padding covers the dropdown arrow + combo chrome (~40px is a safe
        # cross-platform margin covering Fusion, macOS, and Windows styles).
        combo_w = fm.horizontalAdvance("0.123456789") + 40
        self._precision_combo.setFixedWidth(combo_w)
        self._precision_combo.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed,
        )
        precision_row.addWidget(self._precision_combo, 0)
        precision_row.addStretch(1)
        root.addLayout(precision_row)

        # --- Dimension section (Distance + Mode) ---------------------------
        # Top-level PropertySection, identical styling to the Properties cards.
        # Expanded by default because the distance value is the primary readout
        # the user opened Measure mode to see.
        self._dimension_section = PropertySection("Dimension")
        self._dimension_distance = QLabel("—")
        dist_font = self._dimension_distance.font()
        dist_font.setBold(True)
        dist_font.setPointSize(max(11, dist_font.pointSize() + 1))
        self._dimension_distance.setFont(dist_font)
        self._dimension_distance.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        self._dimension_distance.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse,
        )

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_buttons: dict[MeasurementMethod, QRadioButton] = {}
        mode_widget = QWidget()
        mode_hbox = QHBoxLayout(mode_widget)
        mode_hbox.setContentsMargins(0, 0, 0, 0)
        mode_hbox.setSpacing(10)
        for method in _METHOD_ORDER:
            rb = QRadioButton(_METHOD_LABELS[method])
            rb.toggled.connect(self._make_method_handler(method))
            self._mode_group.addButton(rb)
            self._mode_buttons[method] = rb
            mode_hbox.addWidget(rb)
        mode_hbox.addStretch(1)
        self._mode_widget = mode_widget

        self._dimension_section.add_spanning_widget(self._dimension_distance)
        self._dimension_section.add_widget_row("Mode", self._mode_widget)
        root.addWidget(self._dimension_section)

        # --- Selection blocks ----------------------------------------------
        # Independent top-level sections, collapsed by default.
        self._selection1_block = _SelectionBlock("Selection 1")
        self._selection2_block = _SelectionBlock("Selection 2")
        root.addWidget(self._selection1_block)
        root.addWidget(self._selection2_block)

        # --- Placeholder ---------------------------------------------------
        self._placeholder = QLabel("No measurement selected")
        self._placeholder.setStyleSheet("color: #808080; font-style: italic;")
        root.addWidget(self._placeholder)

        root.addStretch(1)

        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.set_state(MeasurementPanelState())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_state(self, state: MeasurementPanelState) -> None:
        """Render *state* — the sole UI-state entrypoint used by the controller."""
        self._state = state
        self._updating = True
        try:
            # Precision combo
            idx = self._precision_combo.findData(int(state.precision_decimals))
            if idx >= 0 and idx != self._precision_combo.currentIndex():
                self._precision_combo.setCurrentIndex(idx)

            # Pin button
            pin_enabled = state.has_active_measurement
            self._btn_pin.setEnabled(pin_enabled)
            self._btn_pin.setChecked(state.pinned)
            self._btn_pin.setText("Pinned" if state.pinned else "Pin")

            # Clear button — always clickable; disable only when there's literally
            # nothing to clear (no picks and no committed measurement).
            clear_enabled = (
                state.has_active_measurement
                or state.selection1 is not None
            )
            self._btn_clear.setEnabled(clear_enabled)

            # Dimension section visibility + content. The whole section hides when
            # there's no active measurement so the panel doesn't show an empty
            # "Dimension" card while the user is mid-pick.
            show_distance = (
                state.has_active_measurement and state.distance_mm is not None
            )
            self._dimension_section.setVisible(show_distance)
            if show_distance:
                self._dimension_distance.setText(
                    self._format_distance_label(
                        state.distance_mm or 0.0, state.active_method,
                        state.precision_decimals,
                    ),
                )
                allowed = set(state.available_methods or _METHOD_ORDER)
                for method, rb in self._mode_buttons.items():
                    rb.setEnabled(method in allowed)
                    rb.setChecked(method == state.active_method)

            # Selection blocks (coords share the panel's precision so the X/Y/Z
            # rows match the Distance readout's decimal count).
            self._selection1_block.set_info(state.selection1, state.precision_decimals)
            self._selection2_block.set_info(state.selection2, state.precision_decimals)

            # Placeholder when truly empty
            empty = (
                not state.has_active_measurement
                and state.selection1 is None
                and state.selection2 is None
            )
            self._placeholder.setVisible(empty)
        finally:
            self._updating = False

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def format_distance(value_mm: float, decimals: int) -> str:
        """Format *value_mm* with the given decimal count (clamped to 0..8)."""
        d = max(0, min(8, int(decimals)))
        return f"{float(value_mm):.{d}f} mm"

    @classmethod
    def _format_distance_label(
        cls,
        value_mm: float,
        method: MeasurementMethod | None,
        decimals: int,
    ) -> str:
        """`Distance 200 mm` vs `Distance X: 200 mm` depending on projection."""
        formatted = cls.format_distance(value_mm, decimals)
        if method is None or method == MeasurementMethod.FREE:
            return f"Distance {formatted}"
        axis = _METHOD_LABELS.get(method, "")
        return f"Distance {axis}: {formatted}" if axis else f"Distance {formatted}"

    # ------------------------------------------------------------------
    # Internal slots
    # ------------------------------------------------------------------

    def _make_method_handler(self, method: MeasurementMethod):
        def handler(checked: bool) -> None:
            if self._updating or not checked:
                return
            if method == self._state.active_method:
                return
            self.method_changed.emit(method)
        return handler

    def _on_precision_changed(self, index: int) -> None:
        if self._updating:
            return
        decimals = int(self._precision_combo.itemData(index))
        self.precision_changed.emit(decimals)

    def _on_pin_clicked(self, _checked: bool) -> None:
        if self._updating:
            return
        self.pin_requested.emit()


class _SelectionBlock(QWidget):
    """Collapsible per-selection section. Wraps a :class:`PropertySection` so the
    Measurement panel's selection blocks look and behave exactly like the cards
    in the Properties panel.

    Content format matches the user's spec:

    * First row (full-width): ``Edge Midpoint (Part A)`` — topology + part name.
    * Then one row per axis: ``X: 100``, ``Y: 200``, ``Z: 300``.

    The section starts **collapsed** and retains whatever expanded state the user
    chooses — we don't re-collapse on content updates.
    """

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(0)

        self._section = PropertySection(title)
        self._section.set_expanded(False)
        layout.addWidget(self._section)

    def set_info(self, info: SelectionInfo | None, decimals: int) -> None:
        """Render *info*, formatting X/Y/Z with *decimals* significant digits.

        Hides the whole section when *info* is ``None``; otherwise rebuilds the
        rows from scratch so the content always mirrors the latest pick.
        """
        if info is None:
            self.setVisible(False)
            return
        self.setVisible(True)

        self._section.clear()

        topology_txt = _topology_caption(info.topology_label)
        if info.part_name:
            topology_txt = f"{topology_txt} ({info.part_name})"
        self._section.add_spanning_text(topology_txt, bold=True)

        d = max(0, min(8, int(decimals)))
        if info.coord_mm is None:
            self._section.add_row("X", "—")
            self._section.add_row("Y", "—")
            self._section.add_row("Z", "—")
        else:
            x, y, z = info.coord_mm
            self._section.add_row("X", f"{float(x):.{d}f} mm")
            self._section.add_row("Y", f"{float(y):.{d}f} mm")
            self._section.add_row("Z", f"{float(z):.{d}f} mm")


def _topology_caption(label: str) -> str:
    """Title-case the topology label so section text reads like ``Edge Midpoint``
    rather than ``Edge midpoint``, matching the user's spec.
    """
    if not label:
        return label
    # Capitalize each word; leave single-word labels ("Vertex", "Face") alone.
    return " ".join(word[:1].upper() + word[1:] for word in label.split(" "))
