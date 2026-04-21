"""Radial (RADIUS / DIAMETER) measurement rendering.

Owns ``add_radial_measurement`` and its rebuild
(:meth:`_rebuild_radial_dimension_geometry`) which draws a short
outward leader + a single inward-pointing arrow at the arc midpoint,
with a label past the leader tip. Paired with the distance + angle
mixins under :class:`OccViewerMeasurementDisplayMixin`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from uuid import UUID

from OCC.Core.Graphic3d import (
    Graphic3d_HTA_LEFT,
    Graphic3d_VTA_CENTER,
)
from OCC.Core.gp import gp_Pnt, gp_Vec

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.measurement import MeasurementMethod, MeasurementType
from robotics_olp.domain.model.selection import PickResult
from robotics_olp.infrastructure.occ_viewer.shape_display import rgba_to_quantity_color
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_helpers import (
    _DimensionDisplay,
    _build_line_compound,
    _build_single_arrow_compound,
    _erase_text_structure,
    _make_shaded_ais,
    _make_text_structure,
    _make_wire_ais,
    _push_to_topmost,
    _scaled,
    _vec_len,
)

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerHighlightConfig

log = logging.getLogger(__name__)


class OccViewerMeasurementRadialMixin:
    """RADIUS / DIAMETER measurement rendering."""

    def add_radial_measurement(
        self,
        measurement_id: UUID,
        kind: MeasurementType,
        center_world: Point3,
        mid_world: Point3,
        normal_world: Point3,
        radius_mm: float,
        label_text: str,
        anchors: list[tuple[PickResult, Point3 | None]] | None = None,
    ) -> None:
        """Display a radial (RADIUS / DIAMETER) dimension for an arc / circle.

        Visual: a single arrow pointing inward from outside the curve to
        its midpoint, with a label anchored past the outer tip of the
        leader — classic mechanical-drawing radial dim style. The caller
        bakes the ``"R"`` / ``"Ø"`` prefix into *label_text*; *kind* is
        stored so rebuilds stay consistent.
        """
        if kind not in (MeasurementType.RADIUS, MeasurementType.DIAMETER):
            raise ValueError(
                f"add_radial_measurement: kind must be RADIUS or DIAMETER, got {kind!r}",
            )
        displays = self._ensure_measurement_displays()
        if measurement_id in displays:
            self.remove_measurement(measurement_id)

        h: ViewerHighlightConfig = self._highlight
        ctx = self._viewport.context
        line_q = rgba_to_quantity_color(h.measurement_dim_line_color)

        line_ais = _make_wire_ais(
            _build_line_compound(gp_Pnt(0, 0, 0), gp_Pnt(1, 0, 0)),
            line_q,
            float(h.measurement_dim_line_px),
        )
        try:
            ctx.Display(line_ais, False)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("radial leader Display failed", exc_info=True)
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
            log.debug("radial arrow Display failed", exc_info=True)
        try:
            ctx.Deactivate(arrow_ais)
        except (TypeError, RuntimeError, AttributeError):
            pass
        _push_to_topmost(ctx, arrow_ais)

        entry = _DimensionDisplay(
            p1=center_world,
            p2=mid_world,
            text=label_text,
            line_ais=line_ais,
            arrow_ais=arrow_ais,
            method=MeasurementMethod.FREE,
            anchors=list(anchors) if anchors else [],
            kind=kind,
            radial_center=center_world,
            radial_mid=mid_world,
            radial_normal=normal_world,
            radial_radius_mm=float(radius_mm),
        )
        displays[measurement_id] = entry
        self._rebuild_dimension_geometry(entry)
        if entry.anchors:
            self._rebuild_anchor_overlays_for(entry, active=False)
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def _rebuild_radial_dimension_geometry(
        self, entry: _DimensionDisplay,
    ) -> None:
        """Build leader + single arrow + label for a RADIUS / DIAMETER entry.

        Leader runs outward from the arc midpoint along the circle-plane
        outward direction; arrow tip sits at the arc midpoint pointing
        inward; label sits just past the leader's outer tip. All lengths
        pixel-based so the arrow stays same on-screen size across zooms.

        Silently no-ops if ``radial_center`` / ``radial_mid`` is missing.
        """
        ctx = self._viewport.context
        h: ViewerHighlightConfig = self._highlight
        line_q = rgba_to_quantity_color(h.measurement_dim_line_color)
        text_q = rgba_to_quantity_color(h.measurement_dim_text_color)

        entry.extension_ais = []

        if entry.radial_center is None or entry.radial_mid is None:
            return

        cx, cy, cz = entry.radial_center
        mx, my, mz = entry.radial_mid
        rvec = gp_Vec(
            float(mx) - float(cx),
            float(my) - float(cy),
            float(mz) - float(cz),
        )
        if _vec_len(rvec) < 1e-9:
            return
        if entry.radial_normal is not None:
            nvec = gp_Vec(
                float(entry.radial_normal[0]),
                float(entry.radial_normal[1]),
                float(entry.radial_normal[2]),
            )
            if _vec_len(nvec) > 1e-9:
                nvec.Normalize()
                along_n = nvec.Dot(rvec)
                rvec = gp_Vec(
                    rvec.X() - along_n * nvec.X(),
                    rvec.Y() - along_n * nvec.Y(),
                    rvec.Z() - along_n * nvec.Z(),
                )
                if _vec_len(rvec) < 1e-9:
                    return
        rvec.Normalize()

        mid_pnt = gp_Pnt(float(mx), float(my), float(mz))
        mm_per_px = self._world_mm_per_pixel_at(mid_pnt)
        arrow_len_mm = max(0.05, float(h.measurement_dim_arrow_length_px) * mm_per_px)
        arrow_hw_mm = max(
            0.025, float(h.measurement_dim_arrow_half_width_px) * mm_per_px,
        )
        leader_extra_mm = arrow_len_mm

        arrow_base = mid_pnt.Translated(_scaled(rvec, arrow_len_mm))
        leader_outer = arrow_base.Translated(_scaled(rvec, leader_extra_mm))

        leader_shape = _build_line_compound(arrow_base, leader_outer)
        try:
            entry.line_ais.SetShape(leader_shape)
            entry.line_ais.SetColor(line_q)
            try:
                ctx.Display(entry.line_ais, False)
            except (TypeError, RuntimeError, AttributeError):
                pass
            ctx.Redisplay(entry.line_ais, False)
            _push_to_topmost(ctx, entry.line_ais)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("radial leader rebuild failed", exc_info=True)

        view_dir = gp_Vec(self._viewport.view.Camera().Direction())
        arrow_shape = _build_single_arrow_compound(
            mid_pnt, rvec, view_dir, arrow_len_mm, arrow_hw_mm,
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
            log.debug("radial arrow rebuild failed", exc_info=True)

        offset_mm = float(h.measurement_dim_text_offset_px) * mm_per_px
        text_anchor = leader_outer.Translated(_scaled(rvec, offset_mm))
        _erase_text_structure(entry.text_struct)
        entry.text_struct = None
        entry.text_aspect_ref = None
        struc_mgr = self._struc_mgr()
        if struc_mgr is not None:
            struct, aspect = _make_text_structure(
                struc_mgr,
                text_anchor,
                entry.text,
                text_q,
                float(h.measurement_dim_text_height_px),
                Graphic3d_HTA_LEFT,
                Graphic3d_VTA_CENTER,
            )
            entry.text_struct = struct
            entry.text_aspect_ref = aspect
