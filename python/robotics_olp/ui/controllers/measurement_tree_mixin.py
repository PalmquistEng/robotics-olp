"""Assembly-tree "Measurements" branch: list + show/hide for committed dims.

A single top-level row ("Measurements") is appended to the assembly
tree and mirrors :attr:`_committed_measurements`. Each row:

* carries a :class:`MeasurementTreeRef` marker in ``Qt.UserRole`` so the
  shared ``model.itemChanged`` handler (``TreeMixin._on_item_changed``)
  can dispatch visibility toggles to
  :meth:`_on_measurement_tree_item_changed`;
* uses the ``measure_distance.svg`` / ``measure_angle.svg`` icons based
  on :class:`MeasurementType`; and
* reuses :meth:`_topology_label_for` from the panel mixin to produce
  descriptive text (e.g. ``"Vertex \u00b7 Edge midpoint \u2014 42.3 mm"``).

Show / hide toggles the row's checkbox, which paints as the
``eye`` / ``eye_closed`` QSS indicator icons already configured on the
tree in :class:`MainController._connect_signals`. Hiding a measurement
calls ``viewer.set_measurement_visible(mid, False)`` which erases the
AIS objects without removing them from ``_committed_measurements`` or
the viewer's display dict; re-checking restores them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QIcon, QStandardItem
from PySide6.QtWidgets import QMenu, QMessageBox

from robotics_olp.domain.model.measurement import (
    Measurement,
    MeasurementMethod,
    MeasurementType,
)

log = logging.getLogger(__name__)

_ICONS_DIR = Path(__file__).resolve().parent.parent / "icons"


def _load_icon(name: str) -> QIcon:
    path = _ICONS_DIR / f"{name}.svg"
    return QIcon(str(path)) if path.exists() else QIcon()


ICON_MEASUREMENT_ROOT = _load_icon("measurement")
ICON_MEASUREMENT_DISTANCE = _load_icon("measure_distance")
ICON_MEASUREMENT_ANGLE = _load_icon("measure_angle")

# Middle dot joining multiple topology labels, em-dash separating the
# topology summary from the headline value.
_TOPO_SEP = " \u00b7 "
_VALUE_SEP = " \u2014 "

# Axis prefix shown on projected distance rows, mirroring the 3D label.
_TREE_AXIS_PREFIX: dict[MeasurementMethod, str] = {
    MeasurementMethod.PROJECTED_X: "X",
    MeasurementMethod.PROJECTED_Y: "Y",
    MeasurementMethod.PROJECTED_Z: "Z",
}


@dataclass(frozen=True)
class MeasurementTreeRef:
    """Marker stored as ``Qt.UserRole`` data on a measurement tree row."""

    measurement_id: UUID


@dataclass(frozen=True)
class MeasurementsRootMarker:
    """Sentinel placed on the "Measurements" root row.

    Lets the tree delegate recognise the row and render its icon at a
    smaller size than the assembly root (the ``measurement.svg`` artwork
    has a larger natural viewBox and overruns the row height otherwise).
    """


MEASUREMENTS_ROOT = MeasurementsRootMarker()


class MeasurementTreeMixin:
    """Owns the "Measurements" branch in the assembly tree.

    Composed onto :class:`MainController`; relies on
    :class:`TreeMixin` for ``_tree_model`` / ``_updating_tree`` /
    ``_window.assembly_tree``, and on
    :class:`MeasurementPanelStateMixin` for
    ``_topology_label_for`` / ``_face_surface_info_for_pick``.
    """

    _measurement_tree_root: QStandardItem | None
    _measurement_tree_items: dict[UUID, QStandardItem]

    # ------------------------------------------------------------------
    # State bootstrap
    # ------------------------------------------------------------------
    def _ensure_measurement_tree_state(self) -> None:
        if not hasattr(self, "_measurement_tree_root"):
            self._measurement_tree_root = None
        if not hasattr(self, "_measurement_tree_items"):
            self._measurement_tree_items = {}

    # ------------------------------------------------------------------
    # Sync entry point
    # ------------------------------------------------------------------
    def _sync_measurement_tree(self) -> None:
        """Reconcile the "Measurements" branch with ``_committed_measurements``.

        Creates the root row on first commit, removes it when the set
        becomes empty, and otherwise adds / removes / relabels child
        rows incrementally. Wrapped in the ``_updating_tree`` guard so
        the ``setCheckState`` calls don't loop back through
        ``_on_item_changed``.
        """
        self._ensure_measurement_tree_state()
        model = getattr(self, "_tree_model", None)
        if model is None:
            return
        committed: dict[UUID, Measurement] = (
            getattr(self, "_committed_measurements", None) or {}
        )

        self._updating_tree = True
        root_just_created = False
        try:
            if not committed:
                self._remove_measurement_tree_root(model)
                return

            root = self._measurement_tree_root
            if root is None:
                root = self._ensure_measurement_tree_root(model)
                root_just_created = True
            hidden_ids: set[UUID] = self._hidden_measurement_ids_snapshot()

            # Drop rows whose measurement no longer exists.
            for mid in list(self._measurement_tree_items.keys()):
                if mid not in committed:
                    item = self._measurement_tree_items.pop(mid)
                    parent = item.parent() or root
                    parent.removeRow(item.row())

            # Add / refresh rows for everything in the committed dict.
            for mid, m in committed.items():
                item = self._measurement_tree_items.get(mid)
                created = item is None
                if created:
                    item = QStandardItem()
                    item.setCheckable(True)
                    item.setEditable(False)
                    item.setData(
                        MeasurementTreeRef(mid), Qt.ItemDataRole.UserRole,
                    )
                    root.appendRow(item)
                    self._measurement_tree_items[mid] = item
                item.setText(self._measurement_tree_label(m))
                item.setIcon(self._measurement_tree_icon(m))
                checked = Qt.CheckState.Unchecked if mid in hidden_ids \
                    else Qt.CheckState.Checked
                if item.checkState() != checked:
                    item.setCheckState(checked)

            # Root eye reflects the aggregate: unchecked only when *every*
            # child is hidden. Partial hides leave it checked so toggling
            # the root can re-show everything in one click.
            all_hidden = bool(committed) and all(
                mid in hidden_ids for mid in committed
            )
            root_state = (
                Qt.CheckState.Unchecked if all_hidden else Qt.CheckState.Checked
            )
            if root.checkState() != root_state:
                root.setCheckState(root_state)
        finally:
            self._updating_tree = False

        # Only auto-expand the root the first time we create it — a
        # subsequent sync (e.g. relabel after precision change) should
        # respect a user's manual collapse.
        if root_just_created:
            self._expand_measurement_tree_root(model)

    # ------------------------------------------------------------------
    # Root row lifecycle
    # ------------------------------------------------------------------
    def _ensure_measurement_tree_root(self, model) -> QStandardItem:
        root = self._measurement_tree_root
        if root is not None:
            return root
        root = QStandardItem("Measurements")
        # The header itself is the group-level show / hide toggle: the
        # QSS-styled checkbox paints as eye / eye_closed and the
        # ``_on_item_changed`` branch below propagates the new state to
        # every child. No decorative icon — the eye is the affordance.
        root.setCheckable(True)
        root.setCheckState(Qt.CheckState.Checked)
        root.setEditable(False)
        root.setData(MEASUREMENTS_ROOT, Qt.ItemDataRole.UserRole)
        font = root.font()
        font.setBold(True)
        root.setFont(font)
        model.invisibleRootItem().appendRow(root)
        self._measurement_tree_root = root
        return root

    def _remove_measurement_tree_root(self, model) -> None:
        root = self._measurement_tree_root
        if root is None:
            return
        parent = root.parent() or model.invisibleRootItem()
        parent.removeRow(root.row())
        self._measurement_tree_root = None
        self._measurement_tree_items.clear()

    def _expand_measurement_tree_root(self, model) -> None:
        root = self._measurement_tree_root
        if root is None:
            return
        tree = self._window.assembly_tree
        idx = model.indexFromItem(root)
        if idx.isValid():
            tree.expand(idx)

    # ------------------------------------------------------------------
    # Label + icon formatting
    # ------------------------------------------------------------------
    def _measurement_tree_icon(self, m: Measurement) -> QIcon:
        kind = m.values[0].type if m.values else None
        if kind == MeasurementType.ANGLE:
            return ICON_MEASUREMENT_ANGLE
        return ICON_MEASUREMENT_DISTANCE

    def _measurement_tree_label(self, m: Measurement) -> str:
        """Short 'clever' label: ``"<topo1> \u00b7 <topo2> \u2014 <value>"``.

        Single-ref kinds (LENGTH / RADIUS / DIAMETER) prefix the value
        with ``Length`` / ``R`` / ``\u00d8``. ANGLE dims report the MIN
        value (degrees); distance-like dims use the first stored value
        in millimetres.
        """
        kind = m.values[0].type if m.values else None
        refs = [r for r in (m.ref1, m.ref2, m.ref3) if r is not None]
        topos = [self._pick_topology_short(r) for r in refs]
        value_str = self._measurement_tree_value_str(m)

        if not topos:
            return value_str or "Measurement"

        head = _TOPO_SEP.join(topos)
        if len(topos) == 1:
            if kind == MeasurementType.DIAMETER:
                return f"{head}{_VALUE_SEP}\u00d8 {value_str}"
            if kind == MeasurementType.RADIUS:
                return f"{head}{_VALUE_SEP}R {value_str}"
            # LENGTH falls through to the plain "<topo> \u2014 <value>" form.
        if value_str:
            return f"{head}{_VALUE_SEP}{value_str}"
        return head

    def _pick_topology_short(self, pick) -> str:
        """Short topology label for *pick* (e.g. ``"Vertex"`` / ``"Plane"``)."""
        label_for = getattr(self, "_topology_label_for", None)
        if label_for is None:
            return "?"
        face_fn = getattr(self, "_face_surface_info_for_pick", None)
        face_info = face_fn(pick) if face_fn is not None else None
        try:
            return label_for(pick, face_info)
        except (TypeError, AttributeError):
            return "?"

    def _measurement_tree_value_str(self, m: Measurement) -> str:
        """Headline value formatted at *this dim's* current precision.

        Reflects the viewer's live state (projection axis, MIN / MAX
        toggle) so the tree row updates when the user re-configures
        a measurement post-commit, not just at creation time.

        * ANGLE dims: pick the stored value whose method matches the
          currently displayed extreme (MIN or MAX).
        * Two-anchor distance dims: recompute the projected distance
          from the viewer's current endpoints + method so axis toggles
          are reflected. Axis is prefixed (``X:``, ``Y:``, ``Z:``)
          when projected.
        * Single-anchor dims (LENGTH / RADIUS / DIAMETER): the stored
          value is fixed (derived from the edge) — use it as-is.
        """
        if not m.values:
            return ""
        resolver = getattr(self, "_precision_for", None)
        if resolver is not None:
            d = int(resolver(m.id))
        else:
            fallback = getattr(self, "_measurement_panel_precision", 2)
            d = max(0, min(8, int(fallback)))
        kind = m.values[0].type
        if kind == MeasurementType.ANGLE:
            return self._angle_tree_value_str(m, d)
        if kind == MeasurementType.DISTANCE and m.ref2 is not None:
            return self._distance_tree_value_str(m, d)
        return f"{float(m.values[0].value):.{d}f} mm"

    def _angle_tree_value_str(self, m: Measurement, d: int) -> str:
        """Angle row text, tracking the viewer's MIN / MAX toggle."""
        viewer = getattr(self, "_viewer", None)
        method_fn = getattr(viewer, "measurement_method", None) if viewer else None
        current = method_fn(m.id) if method_fn is not None else None
        if current not in (MeasurementMethod.MIN, MeasurementMethod.MAX):
            current = MeasurementMethod.MIN
        chosen = next(
            (v for v in m.values if v.method == current),
            m.values[0],
        )
        return f"{float(chosen.value):.{d}f}\u00b0"

    def _distance_tree_value_str(self, m: Measurement, d: int) -> str:
        """Distance row text, tracking the viewer's projection + extreme + CS.

        World anchors are always the source of truth; for measurements
        displayed in a part-local coordinate system we re-project onto
        the CS's axis in world space rather than onto the world X/Y/Z.
        """
        viewer = getattr(self, "_viewer", None)
        method_fn = getattr(viewer, "measurement_method", None) if viewer else None
        endpoints_fn = (
            getattr(viewer, "measurement_endpoints", None) if viewer else None
        )
        method = method_fn(m.id) if method_fn is not None else None
        if method is None:
            method = MeasurementMethod.FREE
        endpoints = endpoints_fn(m.id) if endpoints_fn is not None else None
        project = getattr(self, "_projected_distance_mm", None)
        axis_fn = getattr(self, "_axis_world_dir_for_measurement", None)
        axis_world_dir = axis_fn(m, method) if axis_fn is not None else None
        proj_axis = getattr(self, "_projected_distance_along_axis", None)
        if endpoints is not None:
            p1, p2 = endpoints
            if axis_world_dir is not None and proj_axis is not None:
                value = float(proj_axis(p1, p2, axis_world_dir))
            elif project is not None:
                value = float(project(p1, p2, method))
            else:
                value = float(m.values[0].value)
        else:
            value = float(m.values[0].value)
        axis = _TREE_AXIS_PREFIX.get(method)
        formatted = f"{value:.{d}f} mm"
        return f"{axis}: {formatted}" if axis else formatted

    # ------------------------------------------------------------------
    # Checkbox → viewer visibility
    # ------------------------------------------------------------------
    def _on_measurement_tree_item_changed(
        self, measurement_id: UUID, visible: bool,
    ) -> None:
        """Eye-icon toggle: hide / show the dim in the viewer."""
        setter = getattr(self._viewer, "set_measurement_visible", None)
        if setter is None:
            return
        try:
            setter(measurement_id, visible)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("set_measurement_visible failed", exc_info=True)

    def _on_measurement_tree_root_toggled(self, visible: bool) -> None:
        """Toggle the eye on the "Measurements" row → fan out to children.

        Mirrors the new state on every child row (so their own eye icons
        update) and calls ``viewer.set_measurement_visible`` for each,
        guarded by the ``_updating_tree`` flag so the cascading
        ``setCheckState`` doesn't re-enter ``_on_item_changed``.
        """
        self._ensure_measurement_tree_state()
        setter = getattr(self._viewer, "set_measurement_visible", None)
        committed: dict[UUID, Measurement] = (
            getattr(self, "_committed_measurements", None) or {}
        )
        target = Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked

        prev = getattr(self, "_updating_tree", False)
        self._updating_tree = True
        try:
            for mid in committed:
                item = self._measurement_tree_items.get(mid)
                if item is not None and item.checkState() != target:
                    item.setCheckState(target)
                if setter is not None:
                    try:
                        setter(mid, visible)
                    except (TypeError, RuntimeError, AttributeError):
                        log.debug(
                            "set_measurement_visible failed", exc_info=True,
                        )
        finally:
            self._updating_tree = prev

    def _hidden_measurement_ids_snapshot(self) -> set[UUID]:
        """Best-effort snapshot of hidden ids from the viewer (empty if unknown)."""
        fn = getattr(self._viewer, "hidden_measurement_ids", None)
        if fn is None:
            return set()
        try:
            return set(fn())
        except (TypeError, RuntimeError, AttributeError):
            return set()

    # ------------------------------------------------------------------
    # Right-click context menu
    # ------------------------------------------------------------------
    def _measurement_tree_context_menu(
        self, viewport_pos: QPoint, item: QStandardItem,
    ) -> bool:
        """Show the right-click menu for a measurement row.

        Called from :meth:`MaterialMixin._on_tree_context_menu` when the
        clicked row carries a :class:`MeasurementTreeRef` payload. Offers
        a single "Delete" action that asks for confirmation and then
        delegates to :meth:`_remove_committed_measurement` so the panel
        and viewer stay in sync with the tree.

        Returns ``True`` when the click was handled here (so the caller
        can short-circuit its default geometry-row menu).
        """
        ref = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(ref, MeasurementTreeRef):
            return False
        committed: dict[UUID, Measurement] = (
            getattr(self, "_committed_measurements", None) or {}
        )
        if ref.measurement_id not in committed:
            return False

        tree = self._window.assembly_tree
        menu = QMenu(self._window.widget)
        delete_action = menu.addAction("Delete")
        chosen = menu.exec(tree.viewport().mapToGlobal(viewport_pos))
        if chosen is not delete_action:
            return True

        measurement = committed[ref.measurement_id]
        label = self._measurement_tree_label(measurement) or "this measurement"
        prompt = f"Delete measurement?\n\n{label}"
        reply = QMessageBox.question(
            self._window.widget,
            "Delete measurement",
            prompt,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return True

        remover = getattr(self, "_remove_committed_measurement", None)
        if remover is None:
            log.warning("delete skipped: _remove_committed_measurement missing")
            return True
        remover(ref.measurement_id)
        return True
