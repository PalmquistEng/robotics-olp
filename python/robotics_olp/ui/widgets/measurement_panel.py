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
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from robotics_olp.domain.model.measurement import (
    MeasurementCoordinateSystem,
    MeasurementMethod,
    MeasurementType,
)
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

COORD_SYSTEM_ORDER: tuple[MeasurementCoordinateSystem, ...] = (
    MeasurementCoordinateSystem.WORLD,
    MeasurementCoordinateSystem.LOCAL,
)
COORD_SYSTEM_LABELS: dict[MeasurementCoordinateSystem, str] = {
    MeasurementCoordinateSystem.WORLD: "World",
    MeasurementCoordinateSystem.LOCAL: "Local",
}
from robotics_olp.ui.widgets.property_section import PropertySection

# ---------------------------------------------------------------------------
# Layout constants — tweak these to resize / re-space the Measurement panel.
#
# All values are in device-independent pixels (px) unless noted. The panel
# applies them in ``__init__`` / the ``_build_*`` helpers, so a reload of
# the panel (switch out of and back into Measure mode, or restart the app)
# is enough to see the effect.
# ---------------------------------------------------------------------------

# Outer padding around the whole panel content (left, top, right, bottom).
# This is the gap between the scroll viewport and the first/last section.
PANEL_CONTENT_MARGIN_PX: int = 6

# Vertical gap between top-level blocks: the header group (toolbar +
# Precision + Coordinate System), the Dimension card, and each Selection
# card. Does NOT affect spacing *inside* the header group — see
# ``HEADER_GROUP_SPACING_PX`` for that.
PANEL_SECTION_SPACING_PX: int = 10

# Vertical spacing inside the grouped header (Undo/Clear/Pin row,
# Precision row, Coordinate System row). Kept tight so the three rows
# read as one cluster above the first section card.
HEADER_GROUP_SPACING_PX: int = 0

# Horizontal spacing between the Undo / Clear / Pin buttons.
TOOLBAR_BUTTON_SPACING_PX: int = 6

# Extra horizontal padding added to the widest toolbar button label
# ("Pinned") to size every toolbar button uniformly. Covers native button
# chrome so the text isn't tight against the border.
TOOLBAR_BUTTON_PADDING_PX: int = 28

# Horizontal spacing between the row label ("Precision" /
# "Coordinate System") and its combo box.
HEADER_ROW_LABEL_COMBO_SPACING_PX: int = 6

# Extra padding added to the widest header-row label when computing the
# shared label-column width. Gives breathing room between the label text
# and the combo box that follows it.
HEADER_ROW_LABEL_PADDING_PX: int = 8

# Extra horizontal padding added to the combo sample text
# ("0.123456789") to cover the dropdown-arrow chrome across Fusion /
# macOS / Windows styles. ~40 px is a safe cross-platform value.
HEADER_COMBO_CHROME_PADDING_PX: int = 40

# Sample string used to size the Precision / Coordinate System combos.
# Picking a string one digit longer than the widest real option
# ("0.12345678") leaves a small margin so the combo doesn't resize as
# the user cycles entries.
HEADER_COMBO_SAMPLE_TEXT: str = "0.123456789"

# Top margin inside each PropertySection's content area — i.e. the gap
# between the ``▼ Title`` header button and the first row. Applied via
# ``PropertySection.set_content_top_margin`` to the Dimension card and
# every Selection card. The shared PropertySection default is 10 px; a
# smaller value tightens the panel, a larger value makes it breathier.
SECTION_CONTENT_TOP_MARGIN_PX: int = 10

# Vertical padding (top == bottom) applied to each section's
# ``▼ Title`` / ``▶ Title`` header button. Kept symmetric so the header
# text is vertically centered inside the bordered card, whether the
# section is expanded or collapsed. Lower = shorter / tighter header,
# higher = roomier. The shared PropertySection default is 6 px; 4 px
# gives a noticeably more compact measurement panel.
SECTION_HEADER_VPAD_PX: int = 4

# Horizontal spacing between the "Mode:" / "Extent:" label and its
# radio buttons inside the Dimension card.
DIMENSION_RADIO_ROW_SPACING_PX: int = 6

# Minimum point-size and size-bump for the bold headline value
# ("Distance 200.000 mm" etc.) inside the Dimension card. Final size is
# ``max(MIN_POINT_SIZE, default_font_pt + BUMP)``.
DIMENSION_VALUE_FONT_MIN_PT: int = 11
DIMENSION_VALUE_FONT_BUMP_PT: int = 1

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
    coord_system_changed = Signal(object)    # MeasurementCoordinateSystem (World / Local)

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
        root.setContentsMargins(
            PANEL_CONTENT_MARGIN_PX, PANEL_CONTENT_MARGIN_PX,
            PANEL_CONTENT_MARGIN_PX, PANEL_CONTENT_MARGIN_PX,
        )
        root.setSpacing(PANEL_SECTION_SPACING_PX)

        # Toolbar + Precision + Coordinate System share a tight inner
        # stack so the label/combo rows sit visually next to the
        # Undo/Clear/Pin buttons; the root's PANEL_SECTION_SPACING_PX
        # is preserved between this grouped header and the Dimension
        # section below.
        header = QVBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(HEADER_GROUP_SPACING_PX)
        self._build_toolbar(header)
        # Shared label column width keeps the two combos horizontally
        # aligned regardless of which label happens to be longer.
        label_w = self._header_label_column_width()
        self._build_precision_row(header, label_w)
        self._build_coord_system_row(header, label_w)
        root.addLayout(header)

        self._build_dimension_section(root)
        self._build_selection_blocks(root)

        self._placeholder = QLabel("No measurement selected")
        self._placeholder.setStyleSheet("color: #808080; font-style: italic;")
        root.addWidget(self._placeholder)
        root.addStretch(1)

        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._build_shortcuts()
        self.set_state(MeasurementPanelState())

    # ------------------------------------------------------------------
    # Constructor helpers
    # ------------------------------------------------------------------

    def _build_toolbar(self, root: QVBoxLayout) -> None:
        """Undo / Clear / Pin buttons — symmetrical width based on widest label."""
        row = QHBoxLayout()
        row.setSpacing(TOOLBAR_BUTTON_SPACING_PX)

        self._btn_undo = QPushButton("Undo")
        self._btn_undo.setToolTip(
            "Step back one pick — cancel the last selection, re-open the "
            "previous measurement, or demote a 3-point angle to its 2-point "
            "distance  (Backspace)",
        )
        self._btn_undo.clicked.connect(self.undo_requested.emit)

        self._btn_clear = QPushButton("Clear")
        self._btn_clear.setToolTip(
            "Remove the currently selected measurement or cancel an "
            "in-flight pick  (Esc)",
        )
        self._btn_clear.clicked.connect(self.clear_requested.emit)

        self._btn_pin = QPushButton("Pin")
        self._btn_pin.setCheckable(True)
        self._btn_pin.setToolTip(
            "Pin this measurement so the next two-click commit doesn't "
            "replace it  (Enter)",
        )
        self._btn_pin.clicked.connect(self._on_pin_clicked)

        # "Pinned" is the widest label these buttons show; pad for
        # native chrome so the label isn't tight against the border.
        btn_fm = self._btn_clear.fontMetrics()
        btn_min_w = max(
            btn_fm.horizontalAdvance(s) for s in ("Undo", "Clear", "Pinned")
        ) + TOOLBAR_BUTTON_PADDING_PX
        for btn in (self._btn_undo, self._btn_clear, self._btn_pin):
            btn.setMinimumWidth(btn_min_w)
            row.addWidget(btn)
        row.addStretch(1)
        root.addLayout(row)

    def _header_label_column_width(self) -> int:
        """Shared label-column width so Precision + Coord System combos align.

        Uses the widest of the two row labels so either row defines the
        column width; extra padding gives breathing room between label
        and combo.
        """
        fm = self.fontMetrics()
        widest = max(
            fm.horizontalAdvance("Precision"),
            fm.horizontalAdvance("Coordinate System"),
        )
        return widest + HEADER_ROW_LABEL_PADDING_PX

    def _build_precision_row(self, root: QVBoxLayout, label_w: int) -> None:
        """Precision dropdown on its own line so the full label ("0.12345678") fits."""
        row = QHBoxLayout()
        row.setSpacing(HEADER_ROW_LABEL_COMBO_SPACING_PX)
        lbl = QLabel("Precision")
        lbl.setFixedWidth(label_w)
        row.addWidget(lbl)

        self._precision_combo = QComboBox()
        for label, decimals in PRECISION_OPTIONS:
            self._precision_combo.addItem(label, decimals)
        self._precision_combo.setCurrentIndex(3)  # default: 3 decimals
        self._precision_combo.currentIndexChanged.connect(self._on_precision_changed)
        self._precision_combo.setToolTip(
            "Decimal places shown in the measurement label",
        )
        # Fixed width — sized from HEADER_COMBO_SAMPLE_TEXT (one digit
        # wider than the widest real precision option, "0.12345678") so
        # the combo doesn't resize as the user cycles entries and
        # always leaves a small margin between text and dropdown arrow.
        # HEADER_COMBO_CHROME_PADDING_PX covers the dropdown arrow +
        # combo chrome across Fusion / macOS / Windows.
        fm = self._precision_combo.fontMetrics()
        combo_w = (
            fm.horizontalAdvance(HEADER_COMBO_SAMPLE_TEXT)
            + HEADER_COMBO_CHROME_PADDING_PX
        )
        self._precision_combo.setFixedWidth(combo_w)
        self._precision_combo.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed,
        )
        row.addWidget(self._precision_combo, 0)
        row.addStretch(1)
        root.addLayout(row)

    def _build_coord_system_row(self, root: QVBoxLayout, label_w: int) -> None:
        """Coordinate System dropdown (World / Local) below the Precision row."""
        row = QHBoxLayout()
        row.setSpacing(HEADER_ROW_LABEL_COMBO_SPACING_PX)
        lbl = QLabel("Coordinate System")
        lbl.setFixedWidth(label_w)
        row.addWidget(lbl)
        combo = QComboBox()
        for cs in COORD_SYSTEM_ORDER:
            combo.addItem(COORD_SYSTEM_LABELS[cs], cs)
        combo.setCurrentIndex(0)
        combo.currentIndexChanged.connect(self._on_coord_system_changed)
        combo.setToolTip(
            "Frame for displayed coordinates, projected distances and the "
            "3D dimension-line direction. Anchors stay in world coordinates.",
        )
        combo.setFixedWidth(
            combo.fontMetrics().horizontalAdvance(HEADER_COMBO_SAMPLE_TEXT)
            + HEADER_COMBO_CHROME_PADDING_PX,
        )
        combo.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._coord_system_combo = combo
        row.addWidget(combo, 0)
        row.addStretch(1)
        root.addLayout(row)

    def _build_dimension_section(self, root: QVBoxLayout) -> None:
        """Dimension card: headline distance / angle value + Mode radios."""
        self._dimension_section = PropertySection("Dimension")
        self._dimension_section.set_content_top_margin(
            SECTION_CONTENT_TOP_MARGIN_PX,
            header_vpad_px=SECTION_HEADER_VPAD_PX,
        )
        self._dimension_distance = QLabel("—")
        dist_font = self._dimension_distance.font()
        dist_font.setBold(True)
        dist_font.setPointSize(
            max(
                DIMENSION_VALUE_FONT_MIN_PT,
                dist_font.pointSize() + DIMENSION_VALUE_FONT_BUMP_PT,
            ),
        )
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
        mode_row_layout.setSpacing(DIMENSION_RADIO_ROW_SPACING_PX)
        mode_row_label = QLabel("Mode:")
        mode_row_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        mode_row_layout.addWidget(mode_row_label)
        # Hotkey letter per method, shown in the radio tooltip so the user
        # can discover shortcuts by hovering the button. Mirrors the
        # keys registered in :meth:`_build_shortcuts`; update both places
        # together if the mapping ever changes.
        method_hotkeys: dict[MeasurementMethod, str] = {
            MeasurementMethod.PROJECTED_X: "X",
            MeasurementMethod.PROJECTED_Y: "Y",
            MeasurementMethod.PROJECTED_Z: "Z",
            MeasurementMethod.FREE: "D",
            MeasurementMethod.MIN: "M",
            MeasurementMethod.MAX: "M",
        }
        for method in (*METHOD_ORDER, *ANGLE_METHOD_ORDER):
            rb = QRadioButton(METHOD_LABELS[method])
            rb.toggled.connect(self._make_method_handler(method))
            self._mode_group.addButton(rb)
            self._mode_buttons[method] = rb
            hotkey = method_hotkeys.get(method)
            if hotkey is not None:
                rb.setToolTip(f"Shortcut: {hotkey}")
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
        extreme_row_layout.setSpacing(DIMENSION_RADIO_ROW_SPACING_PX)
        extreme_label = QLabel("Extent:")
        extreme_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        extreme_row_layout.addWidget(extreme_label)
        for extreme in DISTANCE_EXTREME_ORDER:
            rb = QRadioButton(DISTANCE_EXTREME_LABELS[extreme])
            rb.toggled.connect(self._make_extreme_handler(extreme))
            rb.setToolTip("Shortcut: M (toggle Minimum / Maximum)")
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
        for block in (
            self._selection1_block,
            self._selection2_block,
            self._selection3_block,
        ):
            block.set_content_top_margin(
                SECTION_CONTENT_TOP_MARGIN_PX,
                header_vpad_px=SECTION_HEADER_VPAD_PX,
            )
            root.addWidget(block)

    # ------------------------------------------------------------------
    # Keyboard shortcuts
    # ------------------------------------------------------------------

    def _build_shortcuts(self) -> None:
        """Register measurement-mode keyboard shortcuts.

        All shortcuts are parented to this panel with
        :attr:`Qt.ShortcutContext.WindowShortcut`, which means:

        * They fire regardless of which widget in the main window
          currently has keyboard focus (viewport, assembly tree,
          measurement panel, toolbar button, etc.).
        * They stop firing automatically when the panel is hidden,
          which is exactly when measurement mode is toggled off —
          so ``Esc`` / ``Enter`` / ``X`` / ``Y`` / ``Z`` / ``D`` /
          ``M`` / ``Backspace`` behave normally outside the tool.

        Each handler bails out if focus is in a text-entry widget
        (``QLineEdit`` / ``QTextEdit`` / ``QPlainTextEdit`` /
        ``QAbstractSpinBox`` / editable ``QComboBox``), so the
        shortcuts never steal keystrokes from real typing even if
        future UI adds such inputs.
        """
        def _bind(seq: str, slot) -> QShortcut:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.setAutoRepeat(False)
            sc.activated.connect(slot)
            return sc

        # Enter / Return both trigger Pin (covers the numpad Enter key).
        _bind("Return", self._shortcut_pin)
        _bind("Enter", self._shortcut_pin)
        _bind("Esc", self._shortcut_clear)
        _bind("Backspace", self._shortcut_undo)
        _bind("X", lambda: self._shortcut_method(MeasurementMethod.PROJECTED_X))
        _bind("Y", lambda: self._shortcut_method(MeasurementMethod.PROJECTED_Y))
        _bind("Z", lambda: self._shortcut_method(MeasurementMethod.PROJECTED_Z))
        _bind("D", lambda: self._shortcut_method(MeasurementMethod.FREE))
        _bind("M", self._shortcut_toggle_min_max)

    @staticmethod
    def _shortcut_in_text_input() -> bool:
        """True when a text-entry widget currently holds focus.

        Used to suppress single-letter shortcuts (``X``, ``Y``, ``Z``,
        ``D``, ``M``) so the user can still type literal text when a
        future dialog or inline editor gains focus while measurement
        mode is active. ``Enter`` / ``Esc`` / ``Backspace`` are
        suppressed by the same check — they'd be surprising inside a
        text field even though measurement mode is on.
        """
        fw = QApplication.focusWidget()
        if fw is None:
            return False
        if isinstance(fw, (QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox)):
            return True
        if isinstance(fw, QComboBox) and fw.isEditable():
            return True
        return False

    def _shortcut_pin(self) -> None:
        if self._shortcut_in_text_input():
            return
        if self._btn_pin.isEnabled():
            self.pin_requested.emit()

    def _shortcut_clear(self) -> None:
        if self._shortcut_in_text_input():
            return
        if self._btn_clear.isEnabled():
            self.clear_requested.emit()

    def _shortcut_undo(self) -> None:
        if self._shortcut_in_text_input():
            return
        if self._btn_undo.isEnabled():
            self.undo_requested.emit()

    def _shortcut_method(self, method: MeasurementMethod) -> None:
        """Emit ``method_changed`` for *method* if that radio is live.

        Respects the Mode row's current availability: if the radio
        isn't visible (wrong dim kind) or is disabled (method not in
        ``available_methods``), the shortcut is silently ignored.
        """
        if self._shortcut_in_text_input():
            return
        rb = self._mode_buttons.get(method)
        if rb is None or not rb.isVisible() or not rb.isEnabled():
            return
        if rb.isChecked():
            # Pressing the shortcut for the already-active method is a
            # no-op — avoids re-emitting and re-running the projection
            # pipeline for no visible change.
            return
        self.method_changed.emit(method)

    def _shortcut_toggle_min_max(self) -> None:
        """Toggle Min ↔ Max for whichever radio row is currently live.

        Two rows can host Min/Max:

        * The angle dim's Mode row uses ``MIN`` / ``MAX`` methods —
          emits ``method_changed``.
        * An edge-involving distance dim's Extent row uses the
          separate ``extreme_*`` radios — emits ``extreme_changed``.

        Only one of those is visible at a time, so ``M`` is an
        unambiguous toggle that follows whichever semantics apply to
        the active dim. If neither row is visible the shortcut is a
        no-op.
        """
        if self._shortcut_in_text_input():
            return
        if self._extreme_widget.isVisible():
            min_rb = self._extreme_buttons.get(MeasurementMethod.MIN)
            max_rb = self._extreme_buttons.get(MeasurementMethod.MAX)
            if min_rb is None or max_rb is None:
                return
            target = (
                MeasurementMethod.MAX if min_rb.isChecked() else MeasurementMethod.MIN
            )
            rb = self._extreme_buttons.get(target)
            if rb is not None and rb.isEnabled():
                self.extreme_changed.emit(target)
            return
        min_rb = self._mode_buttons.get(MeasurementMethod.MIN)
        max_rb = self._mode_buttons.get(MeasurementMethod.MAX)
        if (
            min_rb is None
            or max_rb is None
            or not min_rb.isVisible()
            or not max_rb.isVisible()
        ):
            return
        target = MeasurementMethod.MAX if min_rb.isChecked() else MeasurementMethod.MIN
        rb = self._mode_buttons.get(target)
        if rb is not None and rb.isEnabled():
            self.method_changed.emit(target)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_state(self, state: MeasurementPanelState) -> None:
        """Render *state* — the sole UI-state entrypoint used by the controller."""
        self._state = state
        self._updating = True
        try:
            self._apply_precision(state)
            self._apply_coord_system(state)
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

    def _apply_coord_system(self, state: MeasurementPanelState) -> None:
        idx = self._coord_system_combo.findData(state.coord_system)
        if idx >= 0 and idx != self._coord_system_combo.currentIndex():
            self._coord_system_combo.setCurrentIndex(idx)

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

    def _on_coord_system_changed(self, index: int) -> None:
        if self._updating:
            return
        raw = self._coord_system_combo.itemData(index)
        if raw is None:
            return
        # ``MeasurementCoordinateSystem`` is a ``str`` enum, which
        # PySide6 unwraps to a plain ``str`` when round-tripped through
        # ``QVariant``. Re-coerce so downstream ``isinstance`` checks
        # and per-measurement stamping see the enum member again.
        try:
            cs = (
                raw if isinstance(raw, MeasurementCoordinateSystem)
                else MeasurementCoordinateSystem(raw)
            )
        except ValueError:
            return
        self.coord_system_changed.emit(cs)

    def _on_pin_clicked(self, _checked: bool) -> None:
        if self._updating:
            return
        self.pin_requested.emit()
