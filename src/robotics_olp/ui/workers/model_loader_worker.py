"""Background worker that runs model loading off the main thread."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from robotics_olp.config.models import CadConfig


class LoadModelWorker(QObject):
    """Runs :func:`load_model` on a ``QThread``.

    Signals
    -------
    progress(str)
        User-friendly status message for each pipeline step.
    finished(object)
        Emitted with the loaded ``Assembly`` on success.
    error(str)
        Emitted with an error message on failure.
    heal_prompt_needed(object)
        Emitted when an IGES file needs a heal/no-heal decision.
        The main thread must call :meth:`set_heal_response` to unblock.
    """

    progress = Signal(str)
    finished = Signal(object)
    error = Signal(str)
    heal_prompt_needed = Signal(object)

    def __init__(
        self,
        path: str | Path,
        config: CadConfig,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._path = path
        self._config = config
        self._heal_event = threading.Event()
        self._heal_decision = False

    def set_heal_response(self, do_heal: bool) -> None:
        """Called from the main thread after the heal dialog is dismissed."""
        self._heal_decision = do_heal
        self._heal_event.set()

    def run(self) -> None:
        """Entry point executed on the worker thread."""
        from robotics_olp.app.services.model_loader import load_model

        def _heal_prompt(topo_stats: object) -> bool:
            self.heal_prompt_needed.emit(topo_stats)
            self._heal_event.wait()
            self._heal_event.clear()
            return self._heal_decision

        def _progress(msg: str) -> None:
            self.progress.emit(msg)

        try:
            assembly = load_model(
                self._path,
                config=self._config,
                heal_prompt=_heal_prompt,
                progress=_progress,
            )
            self.finished.emit(assembly)
        except Exception as exc:
            self.error.emit(str(exc))
