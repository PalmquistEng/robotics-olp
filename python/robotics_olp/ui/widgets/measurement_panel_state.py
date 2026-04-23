"""Data model + per-selection block widget for the Measurement side panel.

The Measurement panel is split into two modules:

* :mod:`measurement_panel_state` (this file) — dataclasses the controller
  builds (:class:`SelectionInfo`, :class:`MeasurementPanelState`), the
  static method / precision lookup tables, the collapsible
  :class:`_SelectionBlock` widget, and small presentation helpers.
* :mod:`measurement_panel` — the :class:`MeasurementPanel` widget that
  renders a :class:`MeasurementPanelState` snapshot.

Keeping the data model + block widget in their own module keeps the
panel class under the 500-line budget while letting the controller
import the lightweight state dataclasses without pulling the full panel.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtWidgets import QVBoxLayout, QWidget

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import SurfaceType
from robotics_olp.domain.model.measurement import (
    MeasurementCoordinateSystem,
    MeasurementMethod,
    MeasurementType,
)
from robotics_olp.ui.widgets.property_section import PropertySection


@dataclass(frozen=True)
class FaceSurfaceInfo:
    """Analytic info about the surface under a FACE / face-POI pick.

    Populated for picks whose owning B-Rep face has a known analytic
    type. Fields left ``None`` are simply not rendered (keeps rows
    concise and surface-specific). ``axis_dir`` / ``plane_normal`` are
    unit direction vectors in world space; ``axis_point`` is a world
    coord on the centreline (used for cylinders / cones).
    """

    surface_type: SurfaceType
    area_mm2: float | None = None
    radius_mm: float | None = None
    minor_radius_mm: float | None = None
    cone_half_angle_deg: float | None = None
    plane_normal: Point3 | None = None
    axis_dir: Point3 | None = None
    axis_point: Point3 | None = None


@dataclass(frozen=True)
class SelectionInfo:
    """Human-readable info for one anchor (Selection 1 / Selection 2 / Selection 3).

    ``edge_length_mm`` / ``edge_radius_mm`` / ``edge_center_mm`` are
    populated when the pick is an EDGE that was classified as a supported
    single-edge measurement (line / arc / circle / freeform). The
    selection block renders them as additional rows in place of X/Y/Z
    when a coord isn't available (which is the normal case for edge
    picks — there's no single "the" world point).

    ``face_surface`` is populated for FACE picks (and for POI-on-face
    picks i.e. surface-centre POIs) and carries the analytic surface
    summary — type, radius / diameter, area, axis direction, etc.
    """

    topology_label: str          # e.g. "Vertex", "Edge Midpoint", "Line", "Arc"
    part_name: str               # display name of the owning ComponentInstance
    coord_mm: Point3 | None      # world-space anchor coord, or None
    edge_length_mm: float | None = None
    edge_radius_mm: float | None = None
    edge_center_mm: Point3 | None = None
    face_surface: FaceSurfaceInfo | None = None


@dataclass(frozen=True)
class MeasurementPanelState:
    """Immutable snapshot of everything the panel needs to render one frame.

    ``active_method`` / ``distance_mm`` / ``selection2`` are ``None``
    until there is a committed measurement; ``selection1`` is populated
    after the first pick. ``pinned`` reflects whether the active
    measurement is marked as "keep after commit". ``precision_decimals``
    and ``available_methods`` let the panel sync its toolbar + radio
    widgets with controller state.
    """

    selection1: SelectionInfo | None = None
    selection2: SelectionInfo | None = None
    # Populated only for 3-point angle dims (apex pick is ``selection2``,
    # outer legs are ``selection1`` / ``selection3``). For all other dim
    # kinds this stays ``None`` and the panel hides the third block.
    selection3: SelectionInfo | None = None
    distance_mm: float | None = None
    active_method: MeasurementMethod | None = None
    pinned: bool = False
    precision_decimals: int = 3
    has_active_measurement: bool = False
    available_methods: tuple[MeasurementMethod, ...] = field(default=())
    # Flavour of the active dimension. DISTANCE is the two-pick case
    # (Mode radios shown); LENGTH / RADIUS / DIAMETER are single-edge
    # previews (Mode row hidden, label prefix changes — "Length …",
    # "R …", "Ø …"). ANGLE is min/max selector.
    dim_kind: MeasurementType = MeasurementType.DISTANCE
    # Distance extreme selector: MIN (default — closest-pair) or MAX
    # (farthest-pair). Only meaningful for edge-involving distance
    # dims; for vertex-to-vertex the two answers are identical and the
    # panel hides the radios via ``extreme_available`` below.
    active_extreme: MeasurementMethod = MeasurementMethod.MIN
    extreme_available: bool = False
    # Display coordinate system for this snapshot. When no measurement
    # is active this is the *default* (applied to NEW measurements);
    # once a measurement is selected it's the per-measurement choice
    # (stamped at commit time, mutable only via the panel while that
    # dim stays active).
    coord_system: MeasurementCoordinateSystem = MeasurementCoordinateSystem.WORLD


# Radio button order matches the user's UX spec: X, Y, Z, 3D for
# distance; Min, Max for angle. The panel rebuilds the mode row on
# demand so only the relevant set of radios is visible for the active
# dim kind.
METHOD_ORDER: tuple[MeasurementMethod, ...] = (
    MeasurementMethod.PROJECTED_X,
    MeasurementMethod.PROJECTED_Y,
    MeasurementMethod.PROJECTED_Z,
    MeasurementMethod.FREE,
)

ANGLE_METHOD_ORDER: tuple[MeasurementMethod, ...] = (
    MeasurementMethod.MIN,
    MeasurementMethod.MAX,
)

# Extreme selector row for edge-involving distance dims. Reuses the
# MIN / MAX enum values but spells them out in full so the distance
# row reads as "Minimum / Maximum" rather than the shorter "Min / Max"
# of the angle row (different row, different visual weight).
DISTANCE_EXTREME_ORDER: tuple[MeasurementMethod, ...] = (
    MeasurementMethod.MIN,
    MeasurementMethod.MAX,
)

DISTANCE_EXTREME_LABELS: dict[MeasurementMethod, str] = {
    MeasurementMethod.MIN: "Minimum",
    MeasurementMethod.MAX: "Maximum",
}

METHOD_LABELS: dict[MeasurementMethod, str] = {
    MeasurementMethod.PROJECTED_X: "X",
    MeasurementMethod.PROJECTED_Y: "Y",
    MeasurementMethod.PROJECTED_Z: "Z",
    MeasurementMethod.FREE: "3D",
    MeasurementMethod.MIN: "Min",
    MeasurementMethod.MAX: "Max",
}

# Precision dropdown: label → decimal count. "0.1234"-style preview
# makes it obvious to the user what the output will look like, which is
# easier to scan than "N decimals".
PRECISION_OPTIONS: tuple[tuple[str, int], ...] = (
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


def topology_caption(label: str) -> str:
    """Title-case the topology label so section text reads like ``Edge Midpoint``
    rather than ``Edge midpoint``, matching the user's spec.
    """
    if not label:
        return label
    return " ".join(word[:1].upper() + word[1:] for word in label.split(" "))


class SelectionBlock(QWidget):
    """Collapsible per-selection section.

    Wraps a :class:`PropertySection` so the Measurement panel's
    selection blocks look and behave exactly like the cards in the
    Properties panel.

    Content format matches the user's spec:

    * First row (full-width): ``Edge Midpoint (Part A)`` — topology +
      part name.
    * Then one row per axis: ``X: 100``, ``Y: 200``, ``Z: 300``.

    The section starts **collapsed** and retains whatever expanded state
    the user chooses — we don't re-collapse on content updates.
    """

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(0)

        self._section = PropertySection(title)
        self._section.set_expanded(False)
        layout.addWidget(self._section)

    def set_content_top_margin(
        self, px: int, header_vpad_px: int = 4,
    ) -> None:
        """Forward to the wrapped :class:`PropertySection` for header-gap tuning."""
        self._section.set_content_top_margin(px, header_vpad_px=header_vpad_px)

    def set_info(self, info: SelectionInfo | None, decimals: int) -> None:
        """Render *info*, formatting coords / edge metrics with *decimals* digits.

        Hides the whole section when *info* is ``None``; otherwise
        rebuilds the rows from scratch so the content always mirrors the
        latest pick. Edge picks that were classified as a supported
        single-edge preview (line / arc / circle / freeform) populate
        ``edge_*`` fields on *info* — when any of those are present we
        swap the X/Y/Z rows for a dedicated set of edge-specific rows
        (``Length``, ``Radius``, ``Center X/Y/Z``) instead of showing
        empty dashes.
        """
        if info is None:
            self.setVisible(False)
            return
        self.setVisible(True)

        self._section.clear()

        topology_txt = topology_caption(info.topology_label)
        if info.part_name:
            topology_txt = f"{topology_txt} ({info.part_name})"
        self._section.add_spanning_text(topology_txt, bold=True)

        d = max(0, min(8, int(decimals)))
        has_edge_metrics = (
            info.edge_length_mm is not None
            or info.edge_radius_mm is not None
            or info.edge_center_mm is not None
        )
        if has_edge_metrics:
            if info.edge_radius_mm is not None:
                self._section.add_row(
                    "Radius", f"{float(info.edge_radius_mm):.{d}f} mm",
                )
            if info.edge_length_mm is not None:
                self._section.add_row(
                    "Length", f"{float(info.edge_length_mm):.{d}f} mm",
                )
            if info.edge_center_mm is not None:
                cx, cy, cz = info.edge_center_mm
                self._section.add_row("Center X", f"{float(cx):.{d}f} mm")
                self._section.add_row("Center Y", f"{float(cy):.{d}f} mm")
                self._section.add_row("Center Z", f"{float(cz):.{d}f} mm")
            return
        if info.coord_mm is None:
            self._section.add_row("X", "—")
            self._section.add_row("Y", "—")
            self._section.add_row("Z", "—")
        else:
            x, y, z = info.coord_mm
            self._section.add_row("X", f"{float(x):.{d}f} mm")
            self._section.add_row("Y", f"{float(y):.{d}f} mm")
            self._section.add_row("Z", f"{float(z):.{d}f} mm")
        if info.face_surface is not None:
            _append_face_surface_rows(self._section, info.face_surface, d)


def _fmt_mm(value: float | None, decimals: int, unit: str = "mm") -> str:
    if value is None:
        return "—"
    return f"{float(value):.{decimals}f} {unit}"


def _fmt_deg(value: float | None, decimals: int) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{decimals}f}°"


def _append_face_surface_rows(
    section: PropertySection, surf: FaceSurfaceInfo, decimals: int,
) -> None:
    """Append surface-specific rows below the clicked-coord X/Y/Z block.

    Scalar-only readout (type / radius / diameter / half-angle / minor
    radius / area). Direction vectors (plane normal, axis) are
    intentionally omitted — the raw unit-vector form is rarely what a
    CAM programmer reaches for, and the part orientation is already
    visible in the 3D view.
    """
    stype = surf.surface_type
    section.add_row("Surface", stype.value)
    if surf.radius_mm is not None:
        section.add_row("Radius", _fmt_mm(surf.radius_mm, decimals))
        if stype in (SurfaceType.CYLINDER, SurfaceType.SPHERE):
            section.add_row("Diameter", _fmt_mm(2.0 * surf.radius_mm, decimals))
    if surf.minor_radius_mm is not None:
        section.add_row("Minor Radius", _fmt_mm(surf.minor_radius_mm, decimals))
    if surf.cone_half_angle_deg is not None:
        section.add_row("Half Angle", _fmt_deg(surf.cone_half_angle_deg, decimals))
    if surf.area_mm2 is not None:
        section.add_row("Area", _fmt_mm(surf.area_mm2, decimals, "mm²"))
