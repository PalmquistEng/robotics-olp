"""Linear (DISTANCE / LENGTH) measurement rendering + projected extension lines.

Owns ``add_distance_measurement``, its rebuild
(:meth:`_rebuild_dimension_geometry`, which dispatches to the radial /
angle rebuilds when the entry's kind is non-linear), and the extension
line builder (:meth:`_rebuild_extensions`) used by projected modes to
bridge each original anchor to the projected dim line.

Sibling of :class:`OccViewerMeasurementRadialMixin` and
:class:`OccViewerMeasurementAngleMixin` under the facade
:class:`OccViewerMeasurementDisplayMixin`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from uuid import UUID

from OCC.Core.gp import gp_Pnt

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.measurement import MeasurementMethod, MeasurementType
from robotics_olp.domain.model.selection import PickResult
from robotics_olp.infrastructure.occ_viewer.shape_display import rgba_to_quantity_color
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_helpers import (
    _DimensionDisplay,
    _axis_direction,
    _build_line_compound,
    _make_dotdash_wire_ais,
    _make_shaded_ais,
    _make_wire_ais,
    _push_to_topmost,
)

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerHighlightConfig

log = logging.getLogger(__name__)


class OccViewerMeasurementDistanceMixin:
    """Linear dim rendering (line + two arrows + label + extension lines)."""

    def add_distance_measurement(
        self,
        measurement_id: UUID,
        p1_world: Point3,
        p2_world: Point3,
        label_text: str,
        anchors: list[tuple[PickResult, Point3 | None]] | None = None,
        method: MeasurementMethod = MeasurementMethod.FREE,
        kind: MeasurementType = MeasurementType.DISTANCE,
    ) -> None:
        """Display a distance / length dimension (line + arrows + text).

        *anchors* — optional ``(PickResult, world_point)`` pairs drawn as
        persistent overlays tied to this measurement id.

        *method* — ``FREE`` draws between the original picks;
        ``PROJECTED_X/Y/Z`` draws an axis-aligned dim through the picks'
        midpoint with solid extension lines back to each pick.

        *kind* — ``DISTANCE`` (default) or ``LENGTH`` for a single-edge
        length preview. Visual is identical; the tag lets the UI tell
        "edge length" apart from "two-pick distance".
        """
        displays = self._ensure_measurement_displays()
        if measurement_id in displays:
            self.remove_measurement(measurement_id)

        h: ViewerHighlightConfig = self._highlight
        ctx = self._viewport.context
        line_q = rgba_to_quantity_color(h.measurement_dim_line_color)

        # Coincident anchors (d≈0) used to bail out here, but the
        # commit path now allows 0 mm dims (e.g. two coaxial bores) so
        # they appear in the measurement tree. _rebuild_dimension_geometry
        # handles the degenerate branch — line is erased, arrows are
        # suppressed for FREE method, and only the label + anchor
        # crosses remain on screen.

        line_ais = _make_wire_ais(
            _build_line_compound(gp_Pnt(0, 0, 0), gp_Pnt(1, 0, 0)),
            line_q,
            float(h.measurement_dim_line_px),
        )
        try:
            ctx.Display(line_ais, False)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("dim line Display failed", exc_info=True)
            return
        try:
            ctx.Deactivate(line_ais)
        except (TypeError, RuntimeError, AttributeError):
            pass
        _push_to_topmost(ctx, line_ais)

        arrow_ais = _make_shaded_ais(
            _build_line_compound(gp_Pnt(0, 0, 0), gp_Pnt(1, 0, 0)), line_q,
        )
        try:
            ctx.Display(arrow_ais, False)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("dim arrows Display failed", exc_info=True)
        try:
            ctx.Deactivate(arrow_ais)
        except (TypeError, RuntimeError, AttributeError):
            pass
        _push_to_topmost(ctx, arrow_ais)

        entry = _DimensionDisplay(
            p1=p1_world,
            p2=p2_world,
            text=label_text,
            line_ais=line_ais,
            arrow_ais=arrow_ais,
            method=method,
            anchors=list(anchors) if anchors else [],
            kind=kind if kind in (MeasurementType.DISTANCE, MeasurementType.LENGTH)
            else MeasurementType.DISTANCE,
        )
        displays[measurement_id] = entry
        self._rebuild_dimension_geometry(entry)
        # Build anchor overlays in the committed (inactive / black) style.
        # The controller immediately follows up with set_measurement_active
        # so the momentary black flash is invisible in practice.
        if entry.anchors:
            self._rebuild_anchor_overlays_for(entry, active=False)
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def add_measurement_center_lines(
        self,
        measurement_id: UUID,
        segments: list[tuple[Point3, Point3]],
    ) -> None:
        """Attach dot-dash center lines to *measurement_id* (e.g. axis-to-axis).

        Each segment is a pair of world points; they render as thin
        dot-dash wires in the extension-line color and are torn down
        with the rest of the dim on ``remove_measurement`` /
        ``clear_measurements`` via ``entry.extra_ais``. No-op when the
        measurement id is unknown or *segments* is empty.
        """
        if not segments:
            return
        displays = self._ensure_measurement_displays()
        entry = displays.get(measurement_id)
        if entry is None:
            return
        ctx = self._viewport.context
        h: ViewerHighlightConfig = self._highlight
        color_q = rgba_to_quantity_color(h.measurement_dim_extension_line_color)
        width = float(h.measurement_dim_extension_line_px)
        for a, b in segments:
            dx = float(b[0]) - float(a[0])
            dy = float(b[1]) - float(a[1])
            dz = float(b[2]) - float(a[2])
            if (dx * dx + dy * dy + dz * dz) < 1e-12:
                continue
            shape = _build_line_compound(
                gp_Pnt(float(a[0]), float(a[1]), float(a[2])),
                gp_Pnt(float(b[0]), float(b[1]), float(b[2])),
            )
            ais = _make_dotdash_wire_ais(shape, color_q, width)
            try:
                ctx.Display(ais, False)
            except (TypeError, RuntimeError, AttributeError):
                log.debug("center line Display failed", exc_info=True)
                continue
            try:
                ctx.Deactivate(ais)
            except (TypeError, RuntimeError, AttributeError):
                pass
            _push_to_topmost(ctx, ais)
            entry.extra_ais.append(ais)
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def _rebuild_dimension_geometry(
        self, entry: _DimensionDisplay,
    ) -> None:
        """Rebuild line + arrows + extensions + text for *entry* in place.

        Dispatches to the radial / angle rebuilds when *entry.kind* is
        non-linear; otherwise rebuilds the line + arrows between the
        effective endpoints (respecting ``entry.method``) and the text.
        """
        if entry.kind in (MeasurementType.RADIUS, MeasurementType.DIAMETER):
            self._rebuild_radial_dimension_geometry(entry)
            return
        if entry.kind == MeasurementType.ANGLE:
            self._rebuild_angle_dimension_geometry(entry)
            return
        ctx = self._viewport.context
        h: ViewerHighlightConfig = self._highlight
        line_q = rgba_to_quantity_color(h.measurement_dim_line_color)
        text_q = rgba_to_quantity_color(h.measurement_dim_text_color)

        e1, e2 = entry.effective_endpoints()
        dx = float(e2[0]) - float(e1[0])
        dy = float(e2[1]) - float(e1[1])
        dz = float(e2[2]) - float(e1[2])
        degenerate = (dx * dx + dy * dy + dz * dz) < 1e-12
        pe1 = gp_Pnt(float(e1[0]), float(e1[1]), float(e1[2]))
        pe2 = gp_Pnt(float(e2[0]), float(e2[1]), float(e2[2]))

        # Projected dim can collapse to zero length when two picks share the
        # projected-axis coord. BRepBuilderAPI_MakeEdge raises on zero-length
        # edges; hide the line but still render arrows tip-to-tip at the
        # shared midpoint along the projection axis (mirroring a "0 mm" dim).
        if degenerate:
            if entry.line_ais is not None:
                try:
                    ctx.Erase(entry.line_ais, False)
                except (TypeError, RuntimeError, AttributeError):
                    pass
            axis_dir = _axis_direction(entry.method, entry.axis_world_dir)
            if axis_dir is not None and entry.arrow_ais is not None:
                arrow_shape, _ = self._build_arrow_compound_for(
                    pe1, pe2, direction_override=axis_dir,
                )
                try:
                    entry.arrow_ais.SetShape(arrow_shape)
                    entry.arrow_ais.SetColor(line_q)
                    try:
                        ctx.Display(entry.arrow_ais, False)
                    except (TypeError, RuntimeError, AttributeError):
                        pass
                    ctx.Redisplay(entry.arrow_ais, False)
                    _push_to_topmost(ctx, entry.arrow_ais)
                except (TypeError, RuntimeError, AttributeError):
                    log.debug("degenerate arrow rebuild failed", exc_info=True)
                entry.short_on_screen = True
            else:
                if entry.arrow_ais is not None:
                    try:
                        ctx.Erase(entry.arrow_ais, False)
                    except (TypeError, RuntimeError, AttributeError):
                        pass
                entry.short_on_screen = False
        else:
            line_shape = _build_line_compound(pe1, pe2)
            try:
                entry.line_ais.SetShape(line_shape)
                entry.line_ais.SetColor(line_q)
                try:
                    ctx.Display(entry.line_ais, False)
                except (TypeError, RuntimeError, AttributeError):
                    pass
                ctx.Redisplay(entry.line_ais, False)
                _push_to_topmost(ctx, entry.line_ais)
            except (TypeError, RuntimeError, AttributeError):
                log.debug("dim line rebuild failed", exc_info=True)

            arrow_shape, short = self._build_arrow_compound_for(pe1, pe2)
            try:
                entry.arrow_ais.SetShape(arrow_shape)
                entry.arrow_ais.SetColor(line_q)
                try:
                    ctx.Display(entry.arrow_ais, False)
                except (TypeError, RuntimeError, AttributeError):
                    pass
                ctx.Redisplay(entry.arrow_ais, False)
                _push_to_topmost(ctx, entry.arrow_ais)
            except (TypeError, RuntimeError, AttributeError):
                log.debug("arrow rebuild failed", exc_info=True)
            entry.short_on_screen = short

        self._rebuild_extensions(entry)
        self._rebuild_text(entry, text_q)

    def _rebuild_extensions(self, entry: _DimensionDisplay) -> None:
        """Remove any existing extension lines; for projected modes, draw fresh ones.

        Solid thin black extensions starting ``gap`` past the pick cross
        and overshooting the dim line slightly — classic drafting style.
        Pixel values convert to mm at the anchor's depth for zoom
        stability.
        """
        ctx = self._viewport.context
        for ais in entry.extension_ais:
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
        entry.extension_ais = []

        if entry.method == MeasurementMethod.FREE:
            return

        h: ViewerHighlightConfig = self._highlight
        ext_q = rgba_to_quantity_color(h.measurement_dim_extension_line_color)
        ext_width = float(h.measurement_dim_extension_line_px)
        # Gap is measured from the cross's outer edge: offset by the cross
        # arm length so the configured value reads as "visible space".
        gap_px = float(h.measurement_dim_extension_gap_px) + float(
            h.measurement_committed_anchor_arm_px,
        )
        overshoot_px = float(h.measurement_dim_extension_overshoot_px)

        e1, e2 = entry.effective_endpoints()
        for anchor_w, endpoint_w in ((entry.p1, e1), (entry.p2, e2)):
            dx = float(endpoint_w[0]) - float(anchor_w[0])
            dy = float(endpoint_w[1]) - float(anchor_w[1])
            dz = float(endpoint_w[2]) - float(anchor_w[2])
            seg_len = (dx * dx + dy * dy + dz * dz) ** 0.5
            if seg_len < 1e-9:
                continue  # anchor lies on the dim line (identity projection)

            pa_world = gp_Pnt(
                float(anchor_w[0]), float(anchor_w[1]), float(anchor_w[2]),
            )
            mm_per_px = self._world_mm_per_pixel_at(pa_world)
            gap_mm = gap_px * mm_per_px
            overshoot_mm = overshoot_px * mm_per_px
            if seg_len <= gap_mm:
                continue

            nx = dx / seg_len
            ny = dy / seg_len
            nz = dz / seg_len
            start = (
                float(anchor_w[0]) + nx * gap_mm,
                float(anchor_w[1]) + ny * gap_mm,
                float(anchor_w[2]) + nz * gap_mm,
            )
            end = (
                float(endpoint_w[0]) + nx * overshoot_mm,
                float(endpoint_w[1]) + ny * overshoot_mm,
                float(endpoint_w[2]) + nz * overshoot_mm,
            )

            pa = gp_Pnt(*start)
            pb = gp_Pnt(*end)
            shape = _build_line_compound(pa, pb)
            ais = _make_wire_ais(shape, ext_q, ext_width)
            try:
                ctx.Display(ais, False)
            except (TypeError, RuntimeError, AttributeError):
                log.debug("extension line display failed", exc_info=True)
                continue
            try:
                ctx.Deactivate(ais)
            except (TypeError, RuntimeError, AttributeError):
                pass
            _push_to_topmost(ctx, ais)
            entry.extension_ais.append(ais)
