"""Section (cutting-plane) side panel — replaces Properties while Section mode is on.

State-driven, mirroring the Measurement panel pattern:

* The controller (:class:`SectionMixin` on ``MainController``) owns
  the list of :class:`SectionPlaneState` and rebuilds a snapshot after
  every user interaction.
* This widget renders that snapshot and emits Qt signals on edits
  (spinner, flip, enable, cap, create, remove). Pure view, no logic.

The panel has two parts:

1. **Create** group: a "Pick…" arm-toggle (the next viewport
   clicks define a plane via face / circular edge / 2 straight
   edges / 3 points), "World X / Y / Z" axis shortcuts (create a
   plane through the scene bbox centre), and "Clear all".
2. **Active sections** list: one row per plane, showing a name +
   offset spinner + flip + cap + enable + remove.

Sections are optional — a user can also just pick a face and tweak
the offset; no need to "commit" like the Measurement panel.
"""

from __future__ import annotations

from uuid import UUID

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from robotics_olp.domain.model.section import SectionPlaneState, SectionSource

# Panel layout constants (keep in sync with MeasurementPanel spacing).
_PANEL_MARGIN_PX = 6
_SECTION_SPACING_PX = 10
_BUTTON_SPACING_PX = 6
_ROW_SPACING_PX = 6


class _SectionRow(QWidget):
    """Single row in the active-sections list for one ``SectionPlaneState``.

    Owns its signal wiring; emits aggregate signals via the parent
    panel so the controller has a single subscription surface.
    """

    offset_changed = Signal(object, float)     # (UUID, mm)
    flip_toggled = Signal(object)              # (UUID,)
    enabled_changed = Signal(object, bool)     # (UUID, on)
    cap_changed = Signal(object, bool)         # (UUID, on)
    preview_changed = Signal(object, bool)     # (UUID, show_gizmo)
    remove_requested = Signal(object)          # (UUID,)

    def __init__(self, state: SectionPlaneState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._sid = state.id
        self._updating = False

        frame = QFrame(self)
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(frame)

        root = QVBoxLayout(frame)
        root.setContentsMargins(6, 4, 6, 6)
        root.setSpacing(_ROW_SPACING_PX)

        # --- header row: enable checkbox + name + remove ---
        header = QHBoxLayout()
        header.setSpacing(_BUTTON_SPACING_PX)
        self._enabled = QCheckBox()
        self._enabled.setToolTip("Enable / disable this section plane")
        self._enabled.toggled.connect(self._on_enabled_toggled)
        header.addWidget(self._enabled)
        self._name = QLabel(state.name)
        font = self._name.font()
        font.setBold(True)
        self._name.setFont(font)
        header.addWidget(self._name, 1)
        self._btn_remove = QPushButton("Remove")
        self._btn_remove.setToolTip("Delete this section plane")
        self._btn_remove.clicked.connect(self._on_remove_clicked)
        header.addWidget(self._btn_remove)
        root.addLayout(header)

        # --- offset row: label + spinner + flip button ---
        offset_row = QHBoxLayout()
        offset_row.setSpacing(_BUTTON_SPACING_PX)
        offset_row.addWidget(QLabel("Offset (mm)"))
        self._offset = QDoubleSpinBox()
        self._offset.setRange(-1_000_000.0, 1_000_000.0)
        self._offset.setDecimals(3)
        self._offset.setSingleStep(1.0)
        self._offset.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._offset.valueChanged.connect(self._on_offset_changed)
        self._offset.setToolTip(
            "Shift the plane along its normal. Positive = along the arrow.",
        )
        offset_row.addWidget(self._offset, 1)
        self._btn_flip = QPushButton("Flip")
        self._btn_flip.setToolTip("Reverse the plane normal (swap the kept half)")
        self._btn_flip.clicked.connect(lambda: self.flip_toggled.emit(self._sid))
        offset_row.addWidget(self._btn_flip)
        root.addLayout(offset_row)

        # --- cap checkbox ---
        cap_row = QHBoxLayout()
        cap_row.setSpacing(_BUTTON_SPACING_PX)
        self._cap = QCheckBox("Show cap (filled cut)")
        self._cap.setToolTip("Fill the intersection between the plane and solids")
        self._cap.toggled.connect(self._on_cap_toggled)
        cap_row.addWidget(self._cap)
        cap_row.addStretch(1)
        # OK / Show-plane toggle: hides the translucent gizmo so the
        # user can view the section "clean" while clipping + cap stay
        # active. Re-clicking brings the gizmo back.
        self._btn_commit = QPushButton("OK")
        self._btn_commit.setCheckable(True)
        self._btn_commit.setToolTip(
            "Confirm: hide the cutting-plane gizmo for a clean section "
            "view. Clipping and cap fill stay live. Click again to "
            "show the plane.",
        )
        self._btn_commit.clicked.connect(self._on_commit_clicked)
        cap_row.addWidget(self._btn_commit)
        root.addLayout(cap_row)

        self.set_state(state)

    def set_state(self, state: SectionPlaneState) -> None:
        """Sync widget values to *state* without re-emitting signals."""
        self._updating = True
        try:
            self._sid = state.id
            self._name.setText(state.name)
            self._enabled.setChecked(state.enabled)
            self._cap.setChecked(state.cap_on)
            if abs(self._offset.value() - state.offset_mm) > 1e-9:
                self._offset.setValue(float(state.offset_mm))
            committed = not state.preview_visible
            self._btn_commit.setChecked(committed)
            self._btn_commit.setText("Show plane" if committed else "OK")
        finally:
            self._updating = False

    # -- signal handlers ------------------------------------------------

    def _on_offset_changed(self, value: float) -> None:
        if self._updating:
            return
        self.offset_changed.emit(self._sid, float(value))

    def _on_enabled_toggled(self, on: bool) -> None:
        if self._updating:
            return
        self.enabled_changed.emit(self._sid, bool(on))

    def _on_cap_toggled(self, on: bool) -> None:
        if self._updating:
            return
        self.cap_changed.emit(self._sid, bool(on))

    def _on_commit_clicked(self) -> None:
        if self._updating:
            return
        committed = self._btn_commit.isChecked()
        self.preview_changed.emit(self._sid, not committed)

    def _on_remove_clicked(self) -> None:
        self.remove_requested.emit(self._sid)


class SectionPanel(QWidget):
    """Side panel for managing section planes.

    Signals are emitted on user interaction; the controller drives
    :meth:`set_sections` after every change.
    """

    pick_face_requested = Signal()
    create_axis_requested = Signal(object)     # SectionSource (WORLD_AXIS_{X|Y|Z})
    clear_all_requested = Signal()

    # Per-row aggregates; the controller subscribes here rather than to
    # each row directly (rows are created / destroyed on every update).
    section_offset_changed = Signal(object, float)
    section_flip_requested = Signal(object)
    section_enabled_changed = Signal(object, bool)
    section_cap_changed = Signal(object, bool)
    section_preview_changed = Signal(object, bool)
    section_remove_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(self._scroll)

        content = QWidget()
        self._scroll.setWidget(content)

        root = QVBoxLayout(content)
        root.setContentsMargins(
            _PANEL_MARGIN_PX, _PANEL_MARGIN_PX,
            _PANEL_MARGIN_PX, _PANEL_MARGIN_PX,
        )
        root.setSpacing(_SECTION_SPACING_PX)

        self._build_create_group(root)

        self._sections_container = QVBoxLayout()
        self._sections_container.setContentsMargins(0, 0, 0, 0)
        self._sections_container.setSpacing(_SECTION_SPACING_PX)
        root.addLayout(self._sections_container)

        self._placeholder = QLabel(
            "No section planes yet.\n"
            "Press “Pick…” and click a face / circle edge / 2 edges / 3 "
            "points, or choose an axis below.",
        )
        self._placeholder.setStyleSheet("color: #808080; font-style: italic;")
        self._placeholder.setWordWrap(True)
        root.addWidget(self._placeholder)

        root.addStretch(1)

        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

        self._rows: dict[UUID, _SectionRow] = {}

    # ------------------------------------------------------------------
    # Layout helpers
    # ------------------------------------------------------------------

    def _build_create_group(self, root: QVBoxLayout) -> None:
        pick_row = QHBoxLayout()
        pick_row.setSpacing(_BUTTON_SPACING_PX)
        self._btn_pick = QPushButton("Pick…")
        self._btn_pick.setCheckable(True)
        self._btn_pick.setToolTip(
            "Arm a one-shot pick: the next viewport clicks create a section "
            "plane.\n"
            "  • Click a flat face → plane = face plane\n"
            "  • Click a circular / arc edge → plane = circle plane\n"
            "  • Click two non-parallel straight edges → plane = (d₁ × d₂)\n"
            "  • Click three non-collinear vertices / POIs → plane through "
            "the points\n"
            "Status bar guides you through multi-step selections.",
        )
        self._btn_pick.clicked.connect(self._on_pick_clicked)
        pick_row.addWidget(self._btn_pick, 1)

        self._btn_clear_all = QPushButton("Clear all")
        self._btn_clear_all.setToolTip("Remove every section plane")
        self._btn_clear_all.clicked.connect(self.clear_all_requested.emit)
        pick_row.addWidget(self._btn_clear_all)

        root.addLayout(pick_row)

        axis_row = QHBoxLayout()
        axis_row.setSpacing(_BUTTON_SPACING_PX)
        axis_row.addWidget(QLabel("Axis:"))
        for label, src in (
            ("X", SectionSource.WORLD_AXIS_X),
            ("Y", SectionSource.WORLD_AXIS_Y),
            ("Z", SectionSource.WORLD_AXIS_Z),
        ):
            btn = QPushButton(label)
            btn.setToolTip(
                f"Create a section plane with normal = world +{label}, "
                "passing through the scene center.",
            )
            btn.setMaximumWidth(40)
            btn.clicked.connect(
                lambda _checked=False, s=src: self.create_axis_requested.emit(s)
            )
            axis_row.addWidget(btn)
        axis_row.addStretch(1)
        root.addLayout(axis_row)

    # ------------------------------------------------------------------
    # Controller-facing API
    # ------------------------------------------------------------------

    def set_sections(self, sections: list[SectionPlaneState]) -> None:
        """Rebuild the rows to match *sections* (insert / update / remove)."""
        present_ids = {s.id for s in sections}

        for sid in list(self._rows.keys()):
            if sid not in present_ids:
                row = self._rows.pop(sid)
                self._sections_container.removeWidget(row)
                row.setParent(None)
                row.deleteLater()

        for state in sections:
            row = self._rows.get(state.id)
            if row is None:
                row = _SectionRow(state, parent=self)
                row.offset_changed.connect(self.section_offset_changed.emit)
                row.flip_toggled.connect(self.section_flip_requested.emit)
                row.enabled_changed.connect(self.section_enabled_changed.emit)
                row.cap_changed.connect(self.section_cap_changed.emit)
                row.preview_changed.connect(self.section_preview_changed.emit)
                row.remove_requested.connect(self.section_remove_requested.emit)
                self._rows[state.id] = row
                self._sections_container.addWidget(row)
            else:
                row.set_state(state)

        self._placeholder.setVisible(not sections)

    def set_pick_face_armed(self, armed: bool) -> None:
        """Toggle the Pick-face button's checked state from the controller.

        Controller flips this on when it enters the "waiting for face
        click" mode and off once a face has been consumed (or the user
        re-clicks the button to cancel).
        """
        if self._btn_pick.isChecked() != armed:
            self._btn_pick.blockSignals(True)
            self._btn_pick.setChecked(armed)
            self._btn_pick.blockSignals(False)

    # ------------------------------------------------------------------
    # Signal handlers
    # ------------------------------------------------------------------

    def _on_pick_clicked(self) -> None:
        self.pick_face_requested.emit()
