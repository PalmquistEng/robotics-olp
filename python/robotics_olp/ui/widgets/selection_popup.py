"""Siemens-style selection popup: shows all pickable hits under cursor for explicit choice."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QPoint
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import QMenu

from robotics_olp.domain.model.selection import PickMode, PickResult

if TYPE_CHECKING:
    from collections.abc import Callable


def _format_row(result: PickResult, instance_name: str) -> str:
    """Format a single row: 'Face #12 – InstanceName' or 'Instance – InstanceName'."""
    if result.mode == PickMode.INSTANCE:
        return f"Instance – {instance_name}"
    if result.mode == PickMode.FACE and result.face_index is not None:
        return f"Face #{result.face_index} – {instance_name}"
    if result.mode == PickMode.EDGE and result.edge_index is not None:
        bits = [f"Edge #{result.edge_index}"]
        if result.edge_curve_type:
            bits.append(result.edge_curve_type)
        if result.edge_length_mm is not None:
            bits.append(f"{result.edge_length_mm:.2f} mm")
        return f"{' · '.join(bits)} – {instance_name}"
    if result.mode == PickMode.VERTEX and result.vertex_index is not None:
        return f"Vertex #{result.vertex_index} – {instance_name}"
    if result.mode == PickMode.POI and result.source_face_index is not None:
        return f"POI (surface center) on face #{result.source_face_index} – {instance_name}"
    if result.mode == PickMode.POI and result.source_edge_index is not None:
        k = result.poi_kind or "poi"
        return f"POI ({k}) on edge #{result.source_edge_index} – {instance_name}"
    return f"{result.mode.name} – {instance_name}"


def show_selection_popup(
    results: list[PickResult],
    global_pos: tuple[int, int],
    instance_name_fn: Callable[[object], str],
    *,
    on_hover: Callable[[PickResult | None], None] | None = None,
) -> PickResult | None:
    """Show a popup menu of pick results; return the chosen one or None if cancelled."""
    if not results:
        return None

    menu = QMenu()
    menu.setTitle("Select Object")
    bold = QFont()
    bold.setBold(True)

    # Use triggered signal with captured index - avoids exec() return value issues
    chosen: list[PickResult | None] = [None]

    for i, result in enumerate(results):
        name = instance_name_fn(result.instance_id)
        text = _format_row(result, name)
        action = menu.addAction(text)
        if result.mode == PickMode.INSTANCE:
            action.setFont(bold)
        action.triggered.connect(lambda checked=False, idx=i: chosen.__setitem__(0, results[idx]))

    if on_hover:

        def _on_hovered(action: QAction | None) -> None:
            if action is not None:
                idx = menu.actions().index(action)
                if 0 <= idx < len(results):
                    on_hover(results[idx])
                    return
            on_hover(None)

        menu.hovered.connect(_on_hovered)
        menu.aboutToHide.connect(lambda: on_hover(None))

    menu.exec(QPoint(global_pos[0], global_pos[1]))

    return chosen[0] if chosen[0] is not None else None
