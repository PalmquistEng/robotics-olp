"""Committed measurement dimensions — facade over the concern-split mixins.

Lifecycle + active state + camera rescale + render helpers live here;
render logic is split into four sibling mixins (distance / radial /
angle / hit-test).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from uuid import UUID

from OCC.Core.Graphic3d import (
    Graphic3d_HTA_CENTER,
    Graphic3d_HTA_LEFT,
    Graphic3d_VTA_BOTTOM,
    Graphic3d_VTA_CENTER,
)
from OCC.Core.Quantity import Quantity_Color
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.gp import gp_Pnt, gp_Vec

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.measurement import MeasurementMethod, MeasurementType
from robotics_olp.infrastructure.occ_viewer.shape_display import rgba_to_quantity_color
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_angle_mixin import (
    OccViewerMeasurementAngleMixin,
)
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_distance_mixin import (
    OccViewerMeasurementDistanceMixin,
)
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_helpers import (
    _DimensionDisplay,
    _axis_direction,
    _build_arrow_compound,
    _erase_text_structure,
    _make_text_structure,
    _push_to_topmost,
    _scaled,
    _screen_perp_world,
    _vec_len,
)
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_hittest_mixin import (
    OccViewerMeasurementHitTestMixin,
)
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_radial_mixin import (
    OccViewerMeasurementRadialMixin,
)
from robotics_olp.infrastructure.occ_viewer.viewer_measurement_visibility_mixin import (
    OccViewerMeasurementVisibilityMixin,
)

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerHighlightConfig

log = logging.getLogger(__name__)


class OccViewerMeasurementDisplayMixin(
    OccViewerMeasurementDistanceMixin,
    OccViewerMeasurementRadialMixin,
    OccViewerMeasurementAngleMixin,
    OccViewerMeasurementHitTestMixin,
    OccViewerMeasurementVisibilityMixin,
):
    """Committed dimensions — the public facade.

    Holds the dim dict + active-id state, camera-rescale pass, label
    mutators, and shared render helpers used by the renderer mixins.
    """

    _measurement_displays: dict[UUID, _DimensionDisplay]
    # Active committed id → anchor overlays drawn in selection green
    # (others in committed black). ``None`` while mid-pick or empty.
    _active_measurement_id: UUID | None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _ensure_measurement_displays(self) -> dict[UUID, _DimensionDisplay]:
        d = getattr(self, "_measurement_displays", None)
        if d is None:
            d = {}
            self._measurement_displays = d
        if not hasattr(self, "_active_measurement_id"):
            self._active_measurement_id = None
        return d

    def _struc_mgr(self) -> Any | None:
        try:
            return self._viewport.display.struc_mgr
        except (AttributeError, TypeError, RuntimeError):
            return None

    def _tear_down_entry(self, entry: _DimensionDisplay) -> None:
        ctx = self._viewport.context
        for ais in (
            entry.line_ais,
            entry.arrow_ais,
            *entry.extension_ais,
            *entry.extra_ais,
            *entry.anchor_overlays,
        ):
            if ais is None:
                continue
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
        _erase_text_structure(entry.text_struct)
        entry.text_struct = None
        entry.text_aspect_ref = None
        entry.extension_ais = []
        entry.anchor_overlays = []
        entry.anchor_tunes = []

    def clear_measurements(self) -> None:
        """Remove every committed dim (line, arrows, text, anchors)."""
        ctx = self._viewport.context
        for entry in list(self._ensure_measurement_displays().values()):
            self._tear_down_entry(entry)
        self._measurement_displays = {}
        self._ensure_hidden_measurement_ids().clear()
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def remove_measurement(self, measurement_id: UUID) -> None:
        """Remove the dim for *measurement_id* if present."""
        displays = self._ensure_measurement_displays()
        entry = displays.pop(measurement_id, None)
        self._ensure_hidden_measurement_ids().discard(measurement_id)
        if entry is None:
            return
        self._tear_down_entry(entry)
        ctx = self._viewport.context
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    # ------------------------------------------------------------------
    # Active state + anchor overlays
    # ------------------------------------------------------------------
    def set_measurement_active(self, active_id: UUID | None) -> None:
        """Restyle anchor overlays: active (selection-green) vs inactive (black)."""
        displays = self._ensure_measurement_displays()
        if self._active_measurement_id == active_id and displays:
            return
        self._active_measurement_id = active_id
        if not displays:
            return
        for mid, entry in displays.items():
            if not entry.anchors:
                continue
            self._rebuild_anchor_overlays_for(entry, active=(mid == active_id))
        try:
            self._viewport.context.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def _rebuild_anchor_overlays_for(
        self, entry: _DimensionDisplay, *, active: bool,
    ) -> None:
        """Tear down + rebuild *entry*'s anchor overlays (active → green / inactive → black)."""
        builder = getattr(self, "build_measurement_anchor_overlays", None)
        if builder is None or not entry.anchors:
            return
        ctx = self._viewport.context
        for ais in entry.anchor_overlays:
            if ais is None:
                continue
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError):
                pass
        entry.anchor_overlays = []
        entry.anchor_tunes = []

        h: ViewerHighlightConfig = self._highlight
        try:
            from robotics_olp.infrastructure.occ_viewer.viewer_highlight import (
                AnchorOverlayStyle,
            )
            color_rgba = (
                tuple(h.selection_topology_wire) if active
                else tuple(h.measurement_committed_anchor_color)
            )
            style = AnchorOverlayStyle(
                color_rgba=color_rgba,
                arm_px=float(h.measurement_committed_anchor_arm_px),
                line_px=float(h.measurement_committed_anchor_line_px),
            )
            overlays, tunes = builder(entry.anchors, style=style)
            entry.anchor_overlays = overlays
            entry.anchor_tunes = tunes
        except (TypeError, RuntimeError, AttributeError):
            log.debug("anchor overlay rebuild failed", exc_info=True)

    # ------------------------------------------------------------------
    # Camera rescale
    # ------------------------------------------------------------------
    def refresh_measurement_displays_scale(self) -> None:
        """Rebuild arrow / text geometry for the current camera.

        Dim line runs between fixed world endpoints; arrows are sized
        in pixels and must rebuild, and the short-segment flip can flip
        between frames.
        """
        displays = self._ensure_measurement_displays()
        if not displays:
            return
        hidden = self._ensure_hidden_measurement_ids()
        ctx = self._viewport.context
        h: ViewerHighlightConfig = self._highlight
        line_q = rgba_to_quantity_color(h.measurement_dim_line_color)
        text_q = rgba_to_quantity_color(h.measurement_dim_text_color)
        for mid, entry in displays.items():
            if mid in hidden:
                continue
            if entry.kind in (MeasurementType.RADIUS, MeasurementType.DIAMETER):
                self._rebuild_radial_dimension_geometry(entry)
                continue
            if entry.kind == MeasurementType.ANGLE:
                self._rebuild_angle_dimension_geometry(entry)
                continue
            e1, e2 = entry.effective_endpoints()
            dx = float(e2[0]) - float(e1[0])
            dy = float(e2[1]) - float(e1[1])
            dz = float(e2[2]) - float(e1[2])
            if (dx * dx + dy * dy + dz * dz) < 1e-12:
                # Degenerate projection — rebuild collapsed-dim arrows along the
                # projection axis so they stay tip-to-tip at the midpoint.
                axis_dir = _axis_direction(entry.method, entry.axis_world_dir)
                pe1 = gp_Pnt(float(e1[0]), float(e1[1]), float(e1[2]))
                pe2 = gp_Pnt(float(e2[0]), float(e2[1]), float(e2[2]))
                if axis_dir is not None and entry.arrow_ais is not None:
                    arrow_shape, _ = self._build_arrow_compound_for(
                        pe1, pe2, direction_override=axis_dir,
                    )
                    try:
                        entry.arrow_ais.SetShape(arrow_shape)
                        entry.arrow_ais.SetColor(line_q)
                        ctx.Redisplay(entry.arrow_ais, False)
                        _push_to_topmost(ctx, entry.arrow_ais)
                    except (TypeError, RuntimeError, AttributeError):
                        log.debug("degenerate arrow refresh failed", exc_info=True)
                    entry.short_on_screen = True
                else:
                    entry.short_on_screen = False
                self._rebuild_extensions(entry)
                self._rebuild_text(entry, text_q)
                continue
            pe1 = gp_Pnt(float(e1[0]), float(e1[1]), float(e1[2]))
            pe2 = gp_Pnt(float(e2[0]), float(e2[1]), float(e2[2]))
            arrow_shape, short = self._build_arrow_compound_for(pe1, pe2)
            try:
                entry.arrow_ais.SetShape(arrow_shape)
                entry.arrow_ais.SetColor(line_q)
                ctx.Redisplay(entry.arrow_ais, False)
                _push_to_topmost(ctx, entry.arrow_ais)
            except (TypeError, RuntimeError, AttributeError):
                log.debug("arrow rebuild failed", exc_info=True)
            entry.short_on_screen = short
            self._rebuild_extensions(entry)
            self._rebuild_text(entry, text_q)
        try:
            ctx.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    # ------------------------------------------------------------------
    # Label / projection mutators + metadata lookup
    # ------------------------------------------------------------------
    def set_measurement_projection(
        self,
        measurement_id: UUID,
        method: MeasurementMethod,
        label_text: str,
        anchors_world: tuple[Point3, Point3] | None = None,
        axis_world_dir: Point3 | None = None,
    ) -> None:
        """Switch an existing committed dim to a new projection method.

        When *anchors_world* is provided we also re-stamp the two
        ``entry.anchors`` slots so the on-screen green / black anchor
        crosses follow the recomputed edge-slide positions (otherwise
        the dim line moves but the crosses stay parked on the original
        MIN-3D points).

        *axis_world_dir* is the explicit world-space direction for the
        projection axis (e.g. a part's local X in world coords for a
        measurement displayed in the Local coordinate system). Pass
        ``None`` to keep the world-axis behaviour derived from *method*.
        """
        displays = self._ensure_measurement_displays()
        entry = displays.get(measurement_id)
        if entry is None:
            return
        entry.method = method
        entry.text = label_text
        # Always re-stamp the axis override (``None`` clears it); the
        # axis direction is a display choice tied to the *current* CS,
        # not an intrinsic property of the anchors.
        entry.axis_world_dir = axis_world_dir
        if anchors_world is not None:
            entry.p1, entry.p2 = anchors_world
            if len(entry.anchors) >= 2:
                pick1, _ = entry.anchors[0]
                pick2, _ = entry.anchors[1]
                entry.anchors[0] = (pick1, anchors_world[0])
                entry.anchors[1] = (pick2, anchors_world[1])
                self._rebuild_anchor_overlays_for(
                    entry, active=(self._active_measurement_id == measurement_id),
                )
        self._rebuild_dimension_geometry(entry)
        try:
            self._viewport.context.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def set_measurement_label(
        self, measurement_id: UUID, label_text: str,
    ) -> None:
        """Replace the text on an existing dim without touching kind / geometry."""
        displays = self._ensure_measurement_displays()
        entry = displays.get(measurement_id)
        if entry is None:
            return
        entry.text = label_text
        self._rebuild_dimension_geometry(entry)
        try:
            self._viewport.context.UpdateCurrentViewer()
        except (TypeError, RuntimeError):
            pass

    def measurement_method(
        self, measurement_id: UUID,
    ) -> MeasurementMethod | None:
        entry = self._ensure_measurement_displays().get(measurement_id)
        return entry.method if entry is not None else None

    def measurement_endpoints(
        self, measurement_id: UUID,
    ) -> tuple[Point3, Point3] | None:
        """Return the **original** picks (``p1``, ``p2``) for *measurement_id*."""
        entry = self._ensure_measurement_displays().get(measurement_id)
        if entry is None:
            return None
        return entry.p1, entry.p2

    def measurement_distance_extreme(
        self, measurement_id: UUID,
    ) -> MeasurementMethod | None:
        """Return the persisted MIN / MAX extent for *measurement_id*, or ``None``."""
        entry = self._ensure_measurement_displays().get(measurement_id)
        return entry.distance_extreme if entry is not None else None

    def set_measurement_distance_extreme(
        self, measurement_id: UUID, extreme: MeasurementMethod,
    ) -> None:
        """Persist MIN / MAX on the display entry (anchors / label drive rebuild)."""
        if extreme not in (MeasurementMethod.MIN, MeasurementMethod.MAX):
            return
        entry = self._ensure_measurement_displays().get(measurement_id)
        if entry is None:
            return
        entry.distance_extreme = extreme

    # ------------------------------------------------------------------
    # Render helpers (shared between the linear + radial / angle rebuilds)
    # ------------------------------------------------------------------
    def _rebuild_text(
        self, entry: _DimensionDisplay, text_color: Quantity_Color,
    ) -> None:
        """Destroy any previous text struct; draw a fresh one at the current anchor."""
        _erase_text_structure(entry.text_struct)
        entry.text_struct = None
        entry.text_aspect_ref = None
        struc_mgr = self._struc_mgr()
        if struc_mgr is None:
            return
        anchor, height_px, halign, valign = self._dim_label_layout(entry)
        if anchor is None:
            return
        struct, aspect = _make_text_structure(
            struc_mgr, anchor, entry.text, text_color, height_px, halign, valign,
        )
        entry.text_struct = struct
        entry.text_aspect_ref = aspect

    def _dim_screen_length_px(
        self, p1: gp_Pnt, p2: gp_Pnt,
    ) -> float | None:
        pw1 = (float(p1.X()), float(p1.Y()), float(p1.Z()))
        pw2 = (float(p2.X()), float(p2.Y()), float(p2.Z()))
        s1 = (
            self.project_world_to_screen(pw1)
            if hasattr(self, "project_world_to_screen") else None
        )
        s2 = (
            self.project_world_to_screen(pw2)
            if hasattr(self, "project_world_to_screen") else None
        )
        if s1 is None or s2 is None:
            return None
        dx = float(s1[0]) - float(s2[0])
        dy = float(s1[1]) - float(s2[1])
        return (dx * dx + dy * dy) ** 0.5

    def _build_arrow_compound_for(
        self,
        p1: gp_Pnt,
        p2: gp_Pnt,
        direction_override: gp_Vec | None = None,
    ) -> tuple[TopoDS_Compound, bool]:
        h: ViewerHighlightConfig = self._highlight
        view = self._viewport.view
        cam = view.Camera()
        view_dir = gp_Vec(cam.Direction())

        mid_w = gp_Pnt(
            0.5 * (p1.X() + p2.X()),
            0.5 * (p1.Y() + p2.Y()),
            0.5 * (p1.Z() + p2.Z()),
        )
        mm_per_px = self._world_mm_per_pixel_at(mid_w)
        arrow_len_mm = max(0.05, float(h.measurement_dim_arrow_length_px) * mm_per_px)
        arrow_hw_mm = max(
            0.025, float(h.measurement_dim_arrow_half_width_px) * mm_per_px,
        )

        screen_len = self._dim_screen_length_px(p1, p2)
        threshold = float(h.measurement_dim_short_threshold_px)
        short = screen_len is not None and screen_len < threshold
        # When the endpoints coincide (``direction_override`` supplies the
        # axis for a collapsed projected dim), never flip: we want the two
        # arrows tip-to-tip at the shared midpoint, not fanning outward.
        if direction_override is not None and (
            screen_len is None or screen_len < 1e-6
        ):
            short = False
        comp = _build_arrow_compound(
            p1,
            p2,
            view_dir,
            arrow_len_mm,
            arrow_hw_mm,
            flipped=short,
            direction_override=direction_override,
        )
        return comp, short

    def _dim_label_layout(
        self, entry: _DimensionDisplay,
    ) -> tuple[gp_Pnt | None, float, int, int]:
        """Return (anchor, pixel text height, HTA, VTA) for the dim label.

        Long segment → centred above midpoint, shifted along screen-perp.
        Short segment → left-justified past p2, offset by one arrow
        length + text offset.
        """
        h: ViewerHighlightConfig = self._highlight
        view = self._viewport.view
        cam = view.Camera()
        view_dir = gp_Vec(cam.Direction())

        e1, e2 = entry.effective_endpoints()
        p1 = gp_Pnt(float(e1[0]), float(e1[1]), float(e1[2]))
        p2 = gp_Pnt(float(e2[0]), float(e2[1]), float(e2[2]))
        mid_w = gp_Pnt(
            0.5 * (p1.X() + p2.X()),
            0.5 * (p1.Y() + p2.Y()),
            0.5 * (p1.Z() + p2.Z()),
        )
        mm_per_px = self._world_mm_per_pixel_at(mid_w)
        height_px = float(h.measurement_dim_text_height_px)
        offset_mm = float(h.measurement_dim_text_offset_px) * mm_per_px

        d = gp_Vec(p1, p2)
        if _vec_len(d) < 1e-9:
            # Zero-length dim — use the projection axis direction (if any)
            # so the label lands beside the collapsed arrows instead of
            # dead-centre between them.
            axis_dir = _axis_direction(entry.method, entry.axis_world_dir)
            if axis_dir is None:
                return mid_w, height_px, Graphic3d_HTA_CENTER, Graphic3d_VTA_CENTER
            d = gp_Vec(axis_dir.X(), axis_dir.Y(), axis_dir.Z())
        d.Normalize()
        perp = _screen_perp_world(d, view_dir)

        if entry.short_on_screen:
            along = float(h.measurement_dim_arrow_length_px) * mm_per_px + offset_mm
            anchor = p2.Translated(_scaled(d, along))
            return anchor, height_px, Graphic3d_HTA_LEFT, Graphic3d_VTA_CENTER

        anchor = mid_w.Translated(_scaled(perp, offset_mm))
        return anchor, height_px, Graphic3d_HTA_CENTER, Graphic3d_VTA_BOTTOM
