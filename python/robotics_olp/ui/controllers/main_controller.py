"""Main controller: wires UI signals to app services and the AIS viewer."""

from __future__ import annotations

import logging
import time
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

E = TypeVar("E", bound=Enum)

from PySide6.QtCore import QEvent, QObject, QSettings, QThread, Qt
from PySide6.QtGui import QAction, QMouseEvent, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QFileDialog, QMessageBox, QStyleFactory

from robotics_olp.config.models import AppConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.selection import (
    InspectionMode,
    PickMode,
    PickResult,
    ProjectionMode,
    SelectionScope,
    ViewMode,
    ViewPreset,
    VisibilityMode,
)
from robotics_olp.domain.measurement.interaction_state_machine import MeasurementPickState
from robotics_olp.domain.selection.state_machine import Action, EventType, SelectionEvent
from robotics_olp.domain.services.material_library import MaterialLibrary
from robotics_olp.domain.services.snap_resolver import SnapResolver

from robotics_olp.ui.controllers.material_mixin import MaterialMixin
from robotics_olp.ui.controllers.measurement_coord_system_mixin import (
    MeasurementCoordSystemMixin,
)
from robotics_olp.ui.controllers.measurement_mixin import MeasurementMixin
from robotics_olp.ui.controllers.measurement_panel_mixin import MeasurementPanelMixin
from robotics_olp.ui.controllers.measurement_tree_mixin import MeasurementTreeMixin
from robotics_olp.ui.controllers.properties_mixin import PropertiesMixin
from robotics_olp.ui.controllers.section_mixin import SectionMixin
from robotics_olp.ui.controllers.selection_mixin import SelectionMixin
from robotics_olp.ui.controllers.tree_delegate import TreeDelegate
from robotics_olp.ui.controllers.tree_mixin import TreeMixin
from robotics_olp.ui.controllers.viewport_context_mixin import ViewportContextMenuMixin

if TYPE_CHECKING:
    from robotics_olp.infrastructure.occ_viewer.viewer import OccViewer
    from robotics_olp.ui.main_window import MainWindow

log = logging.getLogger(__name__)


class MainController(
    QObject,
    TreeMixin,
    MeasurementTreeMixin,
    MeasurementPanelMixin,
    MeasurementCoordSystemMixin,
    MeasurementMixin,
    SectionMixin,
    SelectionMixin,
    PropertiesMixin,
    MaterialMixin,
    ViewportContextMenuMixin,
):
    """Connects MainWindow signals to the app layer and the AIS viewer."""

    def __init__(
        self,
        window: MainWindow,
        viewer: OccViewer,
        config: AppConfig,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._window = window
        self._viewer = viewer
        self._config = config
        self._assembly: Assembly | None = None
        self._tree_model: QStandardItemModel | None = None
        self._instance_items: dict[object, QStandardItem] = {}
        self._assembly_items: dict[object, QStandardItem] = {}
        self._measurement_tree_root: QStandardItem | None = None
        self._measurement_tree_items: dict = {}
        self._instance_lookup: dict[object, ComponentInstance] = {}
        self._parent_chain_cache: dict[object, list[Assembly]] = {}
        self._assembly_parent_chain_cache: dict[object, list[Assembly]] = {}
        self._updating_tree = False
        self._last_hover_key: tuple[object, ...] | None = None
        self._last_hover_pos: tuple[int, int] | None = None
        self._last_hover_result: PickResult | None = None
        self._last_hover_time: float = 0.0
        self._selection_key: tuple[object, ...] | None = None
        self._last_property_pick_result: PickResult | None = None
        self._selection_scope = SelectionScope.GLOBAL
        self._active_node_id: object | None = None
        self._visibility_mode = VisibilityMode.NORMAL
        self._inspection_mode = InspectionMode.OFF
        self._view_mode = ViewMode.SHADED_WITH_EDGES
        self._tree_hover_item: QStandardItem | None = None
        self._tree_selection_item: QStandardItem | None = None
        self._material_library = MaterialLibrary()

        self._selecting_from_viewport = False

        self._measurement_mode_active = False
        self._measurement_pick_state = MeasurementPickState.IDLE
        self._measurement_first_pick: PickResult | None = None
        h = self._config.viewer.highlight
        self._snap_resolver_instance = SnapResolver(
            viewer.get_poi_cache(),
            snap_radius_px=h.snap_radius_px,
            lock_radius_px=h.lock_radius_px,
            snap_radius_fallback_px=h.snap_radius_fallback_px,
        )
        self._measurement_hover_time = 0.0

        self._ensure_measurement_panel_state()
        self._ensure_section_state()
        self._connect_signals()
        self._connect_measurement_panel()
        self._connect_section_panel()
        self._viewer.set_section_config(self._config.viewer.section)

        # Sync viewer projection to match the UI default (Orthographic checked on startup)
        checked = self._window.projection_group.checkedAction()
        if checked:
            mode = self._resolve_enum(checked.data(), ProjectionMode)
            if mode is not None:
                self._viewer.set_orthographic(mode == ProjectionMode.ORTHOGRAPHIC)

    @staticmethod
    def _resolve_enum(raw: object, enum_cls: type[E]) -> E | None:
        """Reconstruct an enum from QAction.data().

        PySide6 downcasts ``str``-based enums (``class Foo(str, Enum)``)
        to plain ``str`` when stored in a QVariant via ``setData()``.
        This helper converts the plain string back to the enum member.
        """
        if isinstance(raw, enum_cls):
            return raw
        try:
            return enum_cls(raw)
        except (ValueError, KeyError):
            return None

    def _connect_signals(self) -> None:
        """Wire window and viewport signals to controller methods."""
        w = self._window
        w.action_open.triggered.connect(self._on_open)
        w.action_exit.triggered.connect(self._on_exit)
        w.viewport.pick_requested.connect(self._on_pick)
        w.viewport.hover_requested.connect(self._on_hover)
        w.viewport.hover_cleared.connect(self._on_hover_clear)
        w.viewport.right_click_requested.connect(self._on_viewport_right_click)

        w.action_fit_all.triggered.connect(self._on_fit_all)
        w.projection_group.triggered.connect(self._on_projection_changed)
        w.view_presets_menu.triggered.connect(self._on_view_preset)
        w.view_mode_group.triggered.connect(self._on_view_mode_changed)
        w.action_inspection_mode.triggered.connect(self._on_inspection_toggled)
        w.action_measurement_mode.triggered.connect(self._on_measurement_toggled)
        w.action_section_mode.triggered.connect(self._on_section_toggled)

        w.assembly_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        w.assembly_tree.customContextMenuRequested.connect(self._on_tree_context_menu)
        tree = w.assembly_tree
        tree.setRootIsDecorated(True)
        tree.setIndentation(20)
        tree.setHeaderHidden(True)
        tree.setAnimated(True)
        tree.setUniformRowHeights(True)
        tree.setExpandsOnDoubleClick(True)
        fusion = QStyleFactory.create("Fusion")
        if fusion is not None:
            tree.setStyle(fusion)
        tree.setMouseTracking(True)
        tree.viewport().setMouseTracking(True)
        tree.installEventFilter(self)
        tree.viewport().installEventFilter(self)
        tree.setItemDelegate(TreeDelegate(tree))
        icons_dir = Path(__file__).resolve().parent.parent / "icons"
        eye_svg = icons_dir / "eye.svg"
        eye_closed_svg = icons_dir / "eye_closed.svg"
        indicator_qss = ""
        if eye_svg.is_file() and eye_closed_svg.is_file():
            # QSS resolves `file:` URLs incorrectly (cwd + "file:/..."). Use a
            # normal absolute path in url("...") instead.
            def _qss_image_url(p: Path) -> str:
                s = p.resolve().as_posix().replace('"', '\\"')
                return f'url("{s}")'

            indicator_qss = (
                "QTreeView::indicator { width: 18px; height: 18px; }"
                f"QTreeView::indicator:checked {{ image: {_qss_image_url(eye_svg)}; }}"
                f"QTreeView::indicator:unchecked {{ image: {_qss_image_url(eye_closed_svg)}; }}"
            )
        tree.setStyleSheet(
            "QTreeView {"
            "  background-color: #ffffff;"
            "  color: #333333;"
            "  border: none;"
            "  show-decoration-selected: 0;"
            "}"
            "QTreeView::item { padding: 2px 6px; background: transparent; }"
            "QTreeView::item:selected { background: transparent; color: inherit; }"
            "QTreeView::item:hover { background: transparent; }"
            + indicator_qss
        )

    # -- AIS: push selection to viewport from state machine actions ----------

    def _execute_action(self, action: Action, payload: object) -> None:
        """Extend mixin action handling to sync selection to the AIS viewport.

        The SelectionMixin calls set_selection_highlight(None) for every
        instance-mode pick (a legacy pattern), discarding the actual
        PickResult.  We intercept SET_SELECTION_HIGHLIGHT here where the
        original payload is still available, and push the selection to AIS
        — but only when the event originated from Python (tree click, etc.),
        not from an AIS viewport callback (where AIS already has the state).
        """
        if action == Action.SET_SELECTION_HIGHLIGHT and not self._viewer._ais_drives_selection:
            if payload is not None and isinstance(payload, PickResult):
                self._viewer.scene_controller.set_selection({payload.instance_id})
            else:
                self._viewer.scene_controller.clear_selection()

        super()._execute_action(action, payload)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        tree = self._window.assembly_tree
        viewport = tree.viewport()
        if obj is not tree and obj is not viewport:
            return super().eventFilter(obj, event)
        if event.type() == QEvent.Type.Leave:
            self._clear_tree_hover()
            return super().eventFilter(obj, event)
        if event.type() != QEvent.Type.MouseMove or not isinstance(event, QMouseEvent):
            return super().eventFilter(obj, event)
        if hasattr(event, "position"):
            pos = event.position().toPoint()
        else:
            pos = event.pos()
        if obj is viewport:
            viewport_pos = pos
        else:
            viewport_pos = viewport.mapFrom(tree, pos)
        self._on_tree_hover(viewport_pos)
        return super().eventFilter(obj, event)

    # -- Menu actions ------------------------------------------------------

    def _on_open(self) -> None:
        from robotics_olp.ui.widgets.progress_dialog import LoadingProgressDialog
        from robotics_olp.ui.workers.model_loader_worker import LoadModelWorker

        # Open the dialog in the directory of the last file the user
        # loaded, so repeat-opens land in the same folder. Invalid /
        # missing entries fall back to Qt's default (user's home).
        settings = QSettings()
        last_dir = settings.value("io/last_open_dir", "", type=str)
        start_dir = last_dir if last_dir and Path(last_dir).is_dir() else ""

        path, _ = QFileDialog.getOpenFileName(
            self._window.widget,
            "Open CAD File",
            start_dir,
            "CAD Files (*.step *.stp *.iges *.igs *.stl *.gltf *.glb "
            "*.wrl *.vrml *.obj *.brep *.brp);;"
            "STEP Files (*.step *.stp);;"
            "IGES Files (*.iges *.igs);;"
            "STL Files (*.stl);;"
            "glTF Files (*.gltf *.glb);;"
            "VRML Files (*.wrl *.vrml);;"
            "OBJ Files (*.obj);;"
            "BREP Files (*.brep *.brp);;"
            "All Files (*)",
        )
        if not path:
            return

        # Remember the directory of the just-chosen file for next time.
        settings.setValue("io/last_open_dir", str(Path(path).parent))

        self._load_path = path
        self._progress_dialog = LoadingProgressDialog(self._window.widget)

        self._load_thread = QThread()
        self._load_worker = LoadModelWorker(path, self._config.cad)
        self._load_worker.moveToThread(self._load_thread)

        self._load_thread.started.connect(self._load_worker.run)
        self._load_worker.progress.connect(self._progress_dialog.set_message)
        self._load_worker.heal_prompt_needed.connect(self._ask_heal_and_respond)
        self._load_worker.finished.connect(self._on_model_loaded)
        self._load_worker.error.connect(self._on_load_error)
        self._load_worker.finished.connect(self._load_thread.quit)
        self._load_worker.error.connect(self._load_thread.quit)

        self._load_thread.start()
        self._progress_dialog.show()

    def _ask_heal_and_respond(self, topo: object) -> None:
        """Show the IGES heal dialog on the main thread, then unblock the worker."""
        from robotics_olp.geometry.iges import IGESTopologyStats

        if not isinstance(topo, IGESTopologyStats):
            self._load_worker.set_heal_response(False)
            return

        parts: list[str] = []
        if topo.n_solids:
            parts.append(f"{topo.n_solids} solid(s)\n")
        if topo.n_open_shells:
            parts.append(f"{topo.n_open_shells} open shell(s)\n")
        if topo.n_loose_faces:
            parts.append(f"{topo.n_loose_faces} unconnected face(s)\n")
        summary = ", ".join(parts)
        text = (
            f"This IGES file contains: \n{summary}\n"
            "Healing may be attempted (sewing + solid building). "
            "Results depend on the geometry.\n\n"
            "Do you want to heal the model?"
        )
        result = QMessageBox.question(
            self._window.widget,
            "IGES Import",
            text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        self._load_worker.set_heal_response(result == QMessageBox.StandardButton.Yes)

    def _on_model_loaded(self, assembly: object) -> None:
        """Handle a successfully loaded Assembly on the main thread."""
        from robotics_olp.domain.model.assembly import Assembly as AssemblyType

        if not isinstance(assembly, AssemblyType):
            self._cleanup_loader()
            return

        t0 = time.perf_counter()
        self._progress_dialog.set_message("Building assembly tree\u2026")
        self._assembly = assembly
        self._build_tree()
        t_tree = time.perf_counter()

        self._progress_dialog.set_message("Preparing 3D view\u2026")
        self._viewer.load_assembly(
            self._assembly,
            progress=self._progress_dialog.set_message,
        )
        t_load = time.perf_counter()
        self._viewer.set_view_mode(self._view_mode, from_load=True)
        t_mode = time.perf_counter()
        self._viewer.set_measurement_topology_picking(False)
        self._reset_measurement_interaction()
        self._clear_committed_measurements()
        # Panel-mixin state (active id, pinned ids) must be cleared alongside the
        # domain dict so the Measurement panel doesn't reference a stale model.
        self._active_measurement_id = None
        self._pinned_measurement_ids = set()
        if self._measurement_mode_active:
            self._measurement_mode_active = False
            act = self._window.action_measurement_mode
            act.blockSignals(True)
            act.setChecked(False)
            act.blockSignals(False)
            # Mode was off'd silently — swap the panel back to Properties to match.
            swap = getattr(self._window, "set_measurement_panel_active", None)
            if swap is not None:
                swap(False)
        self._update_measurement_panel()
        self._snap_resolver_instance.clear_lock()
        # load_assembly cleared any section planes on the viewer; drop
        # stale panel rows and turn off Section mode so the user isn't
        # staring at a section state from the previous model.
        if getattr(self, "_section_mode_active", False):
            self._section_mode_active = False
            sact = getattr(self._window, "action_section_mode", None)
            if sact is not None and sact.isChecked():
                sact.blockSignals(True)
                sact.setChecked(False)
                sact.blockSignals(False)
            swap = getattr(self._window, "set_section_panel_active", None)
            if swap is not None:
                swap(False)
        # Defensively clear any pending arm state + plane-creation
        # accumulator so stale picks from the previous model don't
        # carry over.
        self._section_pick_face_armed = False
        accum = getattr(self, "_section_pick_accum", None)
        if accum is not None:
            accum.reset()
        kept = getattr(self, "_section_kept_picks", None)
        if kept is not None:
            kept.clear()
        self._refresh_section_panel()
        self._progress_dialog.set_message("Fitting view\u2026")
        self._viewer.fit_all()
        t_fit = time.perf_counter()

        log.info(
            "Post-import UI timing: assembly_tree=%.3fs viewer.load_assembly=%.3fs "
            "set_view_mode=%.3fs fit_all=%.3fs total=%.3fs",
            t_tree - t0,
            t_load - t_tree,
            t_mode - t_load,
            t_fit - t_mode,
            t_fit - t0,
        )

        self._cleanup_loader()
        self._window.widget.statusBar().showMessage(
            f"Loaded {self._load_path}", 5000,
        )

    def _on_load_error(self, message: str) -> None:
        """Handle a loading failure on the main thread."""
        self._cleanup_loader()
        QMessageBox.critical(self._window.widget, "Import Error", message)

    def _cleanup_loader(self) -> None:
        """Stop the worker thread and clean up references."""
        if hasattr(self, "_progress_dialog") and self._progress_dialog is not None:
            self._progress_dialog.close()
            self._progress_dialog.deleteLater()
            self._progress_dialog = None  # type: ignore[assignment]
        if hasattr(self, "_load_thread") and self._load_thread is not None:
            self._load_thread.quit()
            self._load_thread.wait()
            self._load_thread.deleteLater()
            self._load_thread = None  # type: ignore[assignment]
        if hasattr(self, "_load_worker") and self._load_worker is not None:
            self._load_worker.deleteLater()
            self._load_worker = None  # type: ignore[assignment]

    def _on_exit(self) -> None:
        self._window.close()

    # -- View commands -----------------------------------------------------

    def _on_fit_all(self) -> None:
        self._viewer.fit_all()

    def _on_projection_changed(self, action: QAction) -> None:
        mode = self._resolve_enum(action.data(), ProjectionMode)
        if mode is None:
            return
        ortho = mode == ProjectionMode.ORTHOGRAPHIC
        self._viewer.set_orthographic(ortho)
        self._window.widget.statusBar().showMessage(f"Projection: {mode.value}", 3000)

    def _on_view_preset(self, action: QAction) -> None:
        preset = self._resolve_enum(action.data(), ViewPreset)
        if preset is None:
            return
        self._viewer.set_view_preset(preset)
        self._window.widget.statusBar().showMessage(f"View: {action.text()}", 3000)

    def _on_view_mode_changed(self, action: QAction) -> None:
        mode = self._resolve_enum(action.data(), ViewMode)
        if mode is not None:
            self._view_mode = mode
            self._viewer.set_view_mode(mode)
            self._window.widget.statusBar().showMessage(
                f"View mode: {action.text()}", 3000
            )

    def _on_inspection_toggled(self) -> None:
        self._dispatch_selection_event(SelectionEvent(type=EventType.TOGGLE_INSPECTION))

    def _on_measurement_toggled(self) -> None:
        self._measurement_mode_active = self._window.action_measurement_mode.isChecked()
        # Section and Measurement modes share the left-bottom panel and
        # compete for pick events — treat them as mutually exclusive.
        if self._measurement_mode_active:
            sect = getattr(self._window, "action_section_mode", None)
            if sect is not None and sect.isChecked():
                sect.setChecked(False)
                handler = getattr(self, "_on_section_toggled", None)
                if handler is not None:
                    handler()
        if not self._measurement_mode_active:
            self._snap_resolver_instance.clear_lock()
            self._viewer.set_measurement_topology_picking(False)
            self._reset_measurement_interaction()
            self._viewer.clear_snap()
            self._apply_ghost_for_scope()
        else:
            self._measurement_pick_state = MeasurementPickState.IDLE
            self._measurement_first_pick = None
            self._measurement_shown_anchors = []
            self._viewer.clear_measurement_anchor_highlights()
            self._viewer.set_snap_hover_and_points(None, [], None)
            self._viewer.set_hover_highlight(None)
            self._viewer.set_measurement_topology_picking(True)
            self._measurement_prev_shift = False
            self._window.widget.statusBar().showMessage(
                "Measurement: hover vertex / edge / face; hold Shift for midpoint, arc center, or surface center; two anchors; empty click clears.",
                6000,
            )
        # Swap the left-bottom panel between Properties and Measurement so the user
        # sees mode-appropriate controls (radio projection selector, Clear / Pin,
        # precision) while picking. Panel state is refreshed inside the helper.
        self._set_measurement_panel_mode(self._measurement_mode_active)
