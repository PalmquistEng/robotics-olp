"""Modal progress dialog shown during model loading."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QEventLoop, Qt, QTimer, Slot
from PySide6.QtGui import QPainter, QPen, QColor
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QVBoxLayout, QWidget


class _Spinner(QWidget):
    """Animated arc spinner drawn with QPainter."""

    _ARC_SPAN = 80
    _STEP_DEG = 10

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._angle = 0
        self.setFixedSize(28, 28)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(30)

    def _tick(self) -> None:
        self._angle = (self._angle + self._STEP_DEG) % 360
        self.update()

    def paintEvent(self, _event: object) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(70, 130, 210), 3.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        margin = 4
        rect = self.rect().adjusted(margin, margin, -margin, -margin)
        p.drawArc(rect, self._angle * 16, self._ARC_SPAN * 16)
        p.end()


class LoadingProgressDialog(QDialog):
    """Non-closable modal dialog that displays a spinner and a status message."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Loading Model")
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.WindowTitleHint
        )
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setMinimumWidth(340)

        self._spinner = _Spinner()
        self._label = QLabel("Preparing...")
        self._label.setWordWrap(True)
        self._label.setMinimumWidth(260)

        row = QHBoxLayout()
        row.addWidget(self._spinner)
        row.addWidget(self._label, 1)

        layout = QVBoxLayout(self)
        layout.addLayout(row)
        self.setLayout(layout)

    def closeEvent(self, event: object) -> None:  # noqa: N802
        event.ignore()  # type: ignore[union-attr]

    def keyPressEvent(self, event: object) -> None:  # noqa: N802
        pass

    @Slot(str)
    def set_message(self, text: str) -> None:
        """Update the status line and force an immediate repaint.

        The post-load phase (``_build_tree`` → ``viewer.load_assembly``
        → ``fit_all``) runs synchronously on the main thread, so a
        plain ``setText`` would not actually show up until the whole
        phase finished — leaving the user staring at the previous
        message ("Finalizing import…") for the entire duration. We
        pump events briefly (excluding user input to avoid re-entrancy
        through menus / shortcuts) so the label updates and the
        spinner's QTimer gets a tick in, keeping the dialog visibly
        alive while long work runs.
        """
        self._label.setText(text)
        QCoreApplication.processEvents(
            QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents,
            10,
        )
