"""Measurement side panel — replaces the Properties panel while Measure mode is on.

The panel is **state-driven**: the controller builds a
:class:`MeasurementPanelState` snapshot after every pick / commit /
projection change and hands it to :meth:`MeasurementPanel.set_state`.
The panel itself owns no measurement logic — it just renders what it's
told and emits Qt signals when the user interacts with the toolbar
(``Clear`` / ``Pin`` / precision) or the mode selector.

States displayed:

* **Idle** (no pick, no active committed measurement) → "No measurement
  selected".
* **First pick only** → "Selection 1" block showing topology, part
  name, and coord.
* **Committed (two picks)** → distance label + mode radio
  (X / Y / Z / 3D) + Selection 1 and Selection 2 blocks.

The dataclasses the controller builds (:class:`SelectionInfo`,
:class:`MeasurementPanelState`), plus the collapsible selection block
widget, live in :mod:`measurement_panel_state` and are re-exported here
for backwards compatibility.
"""

from __future__ import annotations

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

from robotics_olp.domain.model.measurement import MeasurementMethod, MeasurementType
from robotics_olp.ui.widgets.measurement_panel_state import (
    ANGLE_METHOD_ORDER,
    DISTANCE_EXTREME_LABELS,
    DISTANCE_EXTREME_ORDER,
    METHOD_LABELS,
    METHOD_ORDER,
    PRECISION_OPTIONS,
    MeasurementPanelState,
    SelectionBlock,
    SelectionInfo,
)
from robotics_olp.ui.widgets.property_section import PropertySection

__all__ = [
    "MeasurementPanel",
    "MeasurementPanelState",
    "SelectionInfo",
]


class MeasurementPanel(QWidget):
    """Side panel showing the active measurement / picks + projection controls.

    Signals are emitted on user interaction; the controller is
    responsible for turning them into state changes and calling
    :meth:`set_state` to refresh.
    """

    clear_requested = Signal()
    pin_requested = Signal()
    undo_requested = Signal()
    method_changed = Signal(object)          # MeasurementMethod (projection or angle min/max)
    extreme_changed = Signal(object)         # MeasurementMethod (MIN / MAX) for distance
    precision_changed = Signal(int)          # decimals (0-8)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._updating = False  # re-entrancy guard while we programmatically set widgets
        self._state = MeasurementPanelState()

        # The panel is a flat vertical stack of top-level
        # :class:`PropertySection` cards — matching the Properties panel
        # (File Information / Structure / Physical Properties / …).
        # Toolbar controls (Clear / Pin / Precision) sit *above* the
        # sections as a thin mode toolbar; everything below belongs to
        # one independent, collapsible section.
        #
        # The whole stack lives inside a ``QScrollArea`` so it behaves
        # like the Properties panel: content can grow beyond the dock
        # height (e.g. both selection sections expanded with long coord
        # strings) and the user scrolls vertically instead of the text
        # being clipped / compressed.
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

        self._build_toolbar(root)
        self._build_precision_row(root)
        self._build_dimension_section(root)
        self._build_selection_blocks(root)

        self._placeholder = QLabel("No measurement selected")
        self._placeholder.setStyleSheet("color: #808080; font-style: italic;")
        root.addWidget(self._placeholder)
        root.addStretch(1)

        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.set_state(MeasurementPanelState())

    # ------------------------------------------------------------------
    # Constructor helpers
    # ------------------------------------------------------------------

    def _build_toolbar(self, root: QVBoxLayout) -> None:
        """Undo / Clear / Pin buttons — symmetrical width based on widest label."""
        row = QHBoxLayout()
        row.setSpacing(6)

        self._btn_undo = QPushButton("Undo")
        self._btn_undo.setToolTip(
            "Step back one pick — cancel the last selection, re-open the "
            "previous measurement, or demote a 3-point angle to its 2-point "
            "distance",
        )
        self._btn_undo.clicked.connect(self.undo_requested.emit)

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

        # "Pinned" is the widest label these buttons show; pad for
        # native chrome so the label isn't tight against the border.
        btn_fm = self._btn_clear.fontMetrics()
        btn_min_w = max(
            btn_fm.horizontalAdvance(s) for s in ("Undo", "Clear", "Pinned")
        ) + 28
        for btn in (self._btn_undo, self._btn_clear, self._btn_pin):
            btn.setMinimumWidth(btn_min_w)
            row.addWidget(btn)
        row.addStretch(1)
        root.addLayout(row)

    def _build_precision_row(self, root: QVBoxLayout) -> None:
        """Precision dropdown on its own line so the full label ("0.12345678") fits."""
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(QLabel("Precision"))

        self._precision_combo = QComboBox()
        for label, decimals in PRECISION_OPTIONS:
            self._precision_combo.addItem(label, decimals)
        self._precision_combo.setCurrentIndex(3)  # default: 3 decimals
        self._precision_combo.currentIndexChanged.connect(self._on_precision_changed)
        self._precision_combo.setToolTip(
            "Decimal places shown in the measurement label",
        )
        # Fixed width — a touch larger than the widest real option
        # ("0.12345678", 9 decimals' worth of glyphs) so the combo
        # doesn't resize as the user cycles entries and always leaves a
        # small margin between text and dropdown arrow. Using a sample
        # with one extra digit gives the "slightly larger" feel without
        # looking bulky. Padding covers the dropdown arrow + combo
        # chrome (~40 px is safe across Fusion / macOS / Windows).
        fm = self._precision_combo.fontMetrics()
        combo_w = fm.horizontalAdvance("0.123456789") + 40
        self._precision_combo.setFixedWidth(combo_w)
        self._precision_combo.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed,
        )
        row.addWidget(self._precision_combo, 0)
        row.addStretch(1)
        root.addLayout(row)

    def _build_dimension_section(self, root: QVBoxLayout) -> None:
        """Dimension card: headline distance / angle value + Mode radios."""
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
        # The Mode row lives inside a single container so hiding it for
        # LENGTH / RADIUS / DIAMETER removes both the label and the
        # radios in one call (a plain ``add_widget_row`` would leave the
        # "Mode:" label floating when only the widget is hidden).
        mode_row = QWidget()
        mode_row_layout = QHBoxLayout(mode_row)
        mode_row_layout.setContentsMargins(0, 0, 0, 0)
        mode_row_layout.setSpacing(6)
        mode_row_label = QLabel("Mode:")
        mode_row_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        mode_row_layout.addWidget(mode_row_label)
        for method in (*METHOD_ORDER, *ANGLE_METHOD_ORDER):
            rb = QRadioButton(METHOD_LABELS[method])
            rb.toggled.connect(self._make_method_handler(method))
            self._mode_group.addButton(rb)
            self._mode_buttons[method] = rb
            mode_row_layout.addWidget(rb)
        mode_row_layout.addStretch(1)
        self._mode_widget = mode_row

        # Extreme row (Minimum / Maximum) — only shown for edge-
        # involving distance dims. Uses its own QButtonGroup + signal
        # so it doesn't fight the projection (X/Y/Z/3D) or angle
        # (Min/Max) radios that live in ``_mode_group``.
        self._extreme_group = QButtonGroup(self)
        self._extreme_group.setExclusive(True)
        self._extreme_buttons: dict[MeasurementMethod, QRadioButton] = {}
        extreme_row = QWidget()
        extreme_row_layout = QHBoxLayout(extreme_row)
        extreme_row_layout.setContentsMargins(0, 0, 0, 0)
        extreme_row_layout.setSpacing(6)
        extreme_label = QLabel("Extent:")
        extreme_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        extreme_row_layout.addWidget(extreme_label)
        for extreme in DISTANCE_EXTREME_ORDER:
            rb = QRadioButton(DISTANCE_EXTREME_LABELS[extreme])
            rb.toggled.connect(self._make_extreme_handler(extreme))
            self._extreme_group.addButton(rb)
            self._extreme_buttons[extreme] = rb
            extreme_row_layout.addWidget(rb)
        extreme_row_layout.addStretch(1)
        self._extreme_widget = extreme_row

        self._dimension_section.add_spanning_widget(self._dimension_distance)
        self._dimension_section.add_spanning_widget(self._mode_widget)
        self._dimension_section.add_spanning_widget(self._extreme_widget)
        root.addWidget(self._dimension_section)

    def _build_selection_blocks(self, root: QVBoxLayout) -> None:
        """Three independent collapsible Selection cards (1 / 2 / 3)."""
        self._selection1_block = SelectionBlock("Selection 1")
        self._selection2_block = SelectionBlock("Selection 2")
        # Third selection block — only made visible for 3-point angle
        # dims; always hidden for distance / single-edge previews so the
        # panel doesn't show an empty card for the common case.
        self._selection3_block = SelectionBlock("Selection 3")
        root.addWidget(self._selection1_block)
        root.addWidget(self._selection2_block)
        root.addWidget(self._selection3_block)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_state(self, state: MeasurementPanelState) -> None:
        """Render *state* — the sole UI-state entrypoint used by the controller."""
        self._state = state
        self._updating = True
        try:
            self._apply_precision(state)
            self._apply_pin(state)
            self._apply_clear(state)
            self._apply_dimension(state)
            self._apply_selections(state)
            self._apply_placeholder(state)
        finally:
            self._updating = False

    # ------------------------------------------------------------------
    # set_state helpers (one per UI region so the top-level stays readable)
    # ------------------------------------------------------------------

    def _apply_precision(self, state: MeasurementPanelState) -> None:
        idx = self._precision_combo.findData(int(state.precision_decimals))
        if idx >= 0 and idx != self._precision_combo.currentIndex():
            self._precision_combo.setCurrentIndex(idx)

    def _apply_pin(self, state: MeasurementPanelState) -> None:
        self._btn_pin.setEnabled(state.has_active_measurement)
        self._btn_pin.setChecked(state.pinned)
        self._btn_pin.setText("Pinned" if state.pinned else "Pin")

    def _apply_clear(self, state: MeasurementPanelState) -> None:
        # Clear + Undo — both are enabled whenever there's something
        # the user could step back from: picks in flight or a committed
        # active dim. Clear wipes the active dim; Undo walks back one
        # step (see ``_on_measurement_panel_undo``).
        toolbar_enabled = (
            state.has_active_measurement
            or state.selection1 is not None
        )
        self._btn_clear.setEnabled(toolbar_enabled)
        self._btn_undo.setEnabled(toolbar_enabled)

    def _apply_dimension(self, state: MeasurementPanelState) -> None:
        """Dimension section visibility + headline label + Mode radios."""
        show_distance = (
            state.has_active_measurement and state.distance_mm is not None
        )
        self._dimension_section.setVisible(show_distance)
        if not show_distance:
            return
        self._dimension_distance.setText(
            self._format_measurement_label(
                state.distance_mm or 0.0, state.active_method,
                state.precision_decimals, state.dim_kind,
            ),
        )
        # Mode radios only apply to two-anchor DISTANCE (X/Y/Z/3D) and
        # ANGLE (Min/Max). For LENGTH / RADIUS / DIAMETER previews
        # there's no projection choice to make — hide the whole row.
        if state.dim_kind == MeasurementType.DISTANCE:
            show_mode = True
            relevant_methods: tuple[MeasurementMethod, ...] = METHOD_ORDER
        elif state.dim_kind == MeasurementType.ANGLE:
            show_mode = True
            relevant_methods = ANGLE_METHOD_ORDER
        else:
            show_mode = False
            relevant_methods = ()
        self._mode_widget.setVisible(show_mode)
        if show_mode:
            allowed = set(state.available_methods or relevant_methods)
            for method, rb in self._mode_buttons.items():
                is_relevant = method in relevant_methods
                rb.setVisible(is_relevant)
                rb.setEnabled(is_relevant and method in allowed)
                rb.setChecked(method == state.active_method)

        # Extent row (Minimum / Maximum). Only visible for edge-
        # involving two-anchor DISTANCE dims; hidden for LENGTH /
        # RADIUS / DIAMETER / ANGLE and for vertex-only distances.
        show_extreme = (
            state.dim_kind == MeasurementType.DISTANCE
            and state.extreme_available
        )
        self._extreme_widget.setVisible(show_extreme)
        if show_extreme:
            for extreme, rb in self._extreme_buttons.items():
                rb.setChecked(extreme == state.active_extreme)

    def _apply_selections(self, state: MeasurementPanelState) -> None:
        self._selection1_block.set_info(state.selection1, state.precision_decimals)
        self._selection2_block.set_info(state.selection2, state.precision_decimals)
        # Selection 3 is only present for 3-point angle dims; hide the
        # whole block (header + content) when ``state.selection3`` is
        # ``None`` so distance / 2-line angle dims keep their two-block
        # layout unchanged.
        has_sel3 = state.selection3 is not None
        self._selection3_block.setVisible(has_sel3)
        if has_sel3:
            self._selection3_block.set_info(
                state.selection3, state.precision_decimals,
            )

    def _apply_placeholder(self, state: MeasurementPanelState) -> None:
        empty = (
            not state.has_active_measurement
            and state.selection1 is None
            and state.selection2 is None
            and state.selection3 is None
        )
        self._placeholder.setVisible(empty)

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def format_distance(value_mm: float, decimals: int) -> str:
        """Format *value_mm* with the given decimal count (clamped to 0..8)."""
        d = max(0, min(8, int(decimals)))
        return f"{float(value_mm):.{d}f} mm"

    @staticmethod
    def format_angle_deg(value_deg: float, decimals: int) -> str:
        """Format *value_deg* as ``"45.32°"`` (no mm, degree sign suffix)."""
        d = max(0, min(8, int(decimals)))
        return f"{float(value_deg):.{d}f}\u00b0"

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
        axis = METHOD_LABELS.get(method, "")
        return f"Distance {axis}: {formatted}" if axis else f"Distance {formatted}"

    @classmethod
    def _format_measurement_label(
        cls,
        value_mm: float,
        method: MeasurementMethod | None,
        decimals: int,
        kind: MeasurementType,
    ) -> str:
        """Panel-side label router for the active dim.

        * ``DISTANCE`` → ``"Distance 200 mm"`` (with axis prefix on projections).
        * ``LENGTH`` → ``"Length 200 mm"`` (single-edge line / freeform preview).
        * ``RADIUS`` → ``"R 12.345 mm"`` (arc preview).
        * ``DIAMETER`` → ``"Ø 24.691 mm"`` (closed-circle preview).
        * ``ANGLE`` → ``"Angle 45.32°"`` (two non-parallel straight edges).
          The caller passes the *already-selected* min/max value via
          ``value_mm`` (the field is reused as a generic headline value;
          we format it as degrees here rather than mm because
          ``kind == ANGLE``).

        The caller always passes ``method=None`` (or ``FREE``) for the
        three non-distance, non-angle kinds — they have no projection
        axis to show.
        """
        if kind == MeasurementType.ANGLE:
            return f"Angle {cls.format_angle_deg(value_mm, decimals)}"
        formatted = cls.format_distance(value_mm, decimals)
        if kind == MeasurementType.LENGTH:
            return f"Length {formatted}"
        if kind == MeasurementType.RADIUS:
            return f"R {formatted}"
        if kind == MeasurementType.DIAMETER:
            return f"\u00d8 {formatted}"
        return cls._format_distance_label(value_mm, method, decimals)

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

    def _make_extreme_handler(self, extreme: MeasurementMethod):
        def handler(checked: bool) -> None:
            if self._updating or not checked:
                return
            if extreme == self._state.active_extreme:
                return
            self.extreme_changed.emit(extreme)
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
