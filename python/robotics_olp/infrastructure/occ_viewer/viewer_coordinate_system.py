"""Scene-root AIS trihedron: world assembly axes vs isolated instance local frame."""

from __future__ import annotations

import logging
import math
from typing import Any

from OCC.Core.Prs3d import (
    Prs3d_DatumAttribute_ShadingConeLengthPercent,
    Prs3d_DatumAttribute_ShadingConeRadiusPercent,
)
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.gp import gp_Ax2, gp_Pnt

log = logging.getLogger(__name__)

# OCCT ``Prs3d_DatumAspect`` shaded-axis defaults (``AIS_Trihedron`` stock cones).
_DEFAULT_DATUM_CONE_LENGTH_PCT = 0.1
_DEFAULT_DATUM_CONE_RADIUS_PCT = 0.04
# Tip length / axis = this × ``arrow_tip_length_scale`` (matches earlier custom-cone visual; OCCT ``ShadingConeLengthPercent``).
_TIP_LENGTH_FRAC_PER_UNIT_SCALE = 0.085

# Final axis length *= this (style knob after geometry-based sizing).
_SCENE_CSYS_LENGTH_SCALE = 0.15
# Axis length ≈ this fraction of the largest world AABB side over visible bodies.
_SCENE_CSYS_EXTENT_FRACTION = 1.0
# Mild camera factor on top of geometry scale (see ``_scene_csys_arrow_length_mm``).
_SCENE_CSYS_CAM_SCALE_MIN = 0.78
_SCENE_CSYS_CAM_SCALE_MAX = 1.28
# Label height grows sublinearly with axis length ``tri.Size()`` (large axes from
# high ``_SCENE_CSYS_EXTENT_FRACTION`` must not blow up X/Y/Z text).
_SCENE_CSYS_LABEL_HEIGHT_FACTOR = 2.0
_SCENE_CSYS_LABEL_BASE = 10.0
_SCENE_CSYS_LABEL_SQRT_COEFF = 1.65
_SCENE_CSYS_LABEL_HEIGHT_MIN = 12.0
_SCENE_CSYS_LABEL_HEIGHT_MAX = 44.0
# Extra scale on computed label height (user-tunable readability).
_SCENE_CSYS_LABEL_HEIGHT_SCALE = 0.7


def _tri_datum_set_shading_cone_pct(tri: Any, length_pct: float, radius_pct: float) -> None:
    da = tri.Attributes().DatumAspect()
    da.SetAttribute(Prs3d_DatumAttribute_ShadingConeLengthPercent, float(length_pct))
    da.SetAttribute(Prs3d_DatumAttribute_ShadingConeRadiusPercent, float(radius_pct))


def _tri_datum_reset_shading_cone_pct(tri: Any) -> None:
    _tri_datum_set_shading_cone_pct(tri, _DEFAULT_DATUM_CONE_LENGTH_PCT, _DEFAULT_DATUM_CONE_RADIUS_PCT)


def _tri_set_draw_arrows(tri: Any, draw: bool = True) -> None:
    tri.SetDrawArrows(draw)


class OccViewerCoordinateSystemMixin:
    """Display AIS_Trihedron at world origin or at the active / sole isolated instance transform."""

    def _scene_csys_redisplay_trihedron(self, tri: Any) -> None:
        self._viewport.context.Redisplay(tri, self._scene_axes_config.datum_display_mode == "shaded")

    def _scene_csys_remove(self) -> None:
        ais = getattr(self, "_scene_csys_trihedron", None)
        if ais is None:
            return
        self._viewport.context.Remove(ais, False)
        self._scene_csys_trihedron = None

    def _scene_csys_target_location(self) -> TopLoc_Location:
        """World assembly → identity; single isolated body → that AIS location; else focused-in-isolate."""
        visible = self._isolation_visible_ids
        ctx = self._viewport.context
        if visible is None:
            return TopLoc_Location()
        if len(visible) == 1:
            uid = next(iter(visible))
            body = self._uuid_to_ais.get(uid)
            if body is None:
                return TopLoc_Location()
            return ctx.Location(body)
        if self._focused_uid is not None and self._focused_uid in visible:
            body = self._uuid_to_ais.get(self._focused_uid)
            if body is not None:
                return ctx.Location(body)
        return TopLoc_Location()

    def vertex_part_local_to_active_csys(
        self,
        instance_id: object,
        part_local_xyz: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        """Map a B-rep / AIS part-local point into the scene trihedron frame.

        Part-local matches the stored ``Vertex.position`` (solid definition space).
        The active frame is the same as ``_scene_csys_target_location``: world when
        not isolated, otherwise the visible instance (or focused instance) AIS
        placement—i.e. the axes drawn in the viewport.
        """
        import numpy as np

        from robotics_olp.geometry.transform import occ_location_to_4x4

        x, y, z = part_local_xyz
        ais = self._uuid_to_ais.get(instance_id)
        if ais is None:
            return (float(x), float(y), float(z))
        ctx = self._viewport.context
        T_wp = occ_location_to_4x4(ctx.Location(ais))
        p_w = T_wp @ np.array([x, y, z, 1.0], dtype=np.float64)
        T_wa = occ_location_to_4x4(self._scene_csys_target_location())
        try:
            T_inv = np.linalg.inv(T_wa)
        except np.linalg.LinAlgError:
            return (float(p_w[0]), float(p_w[1]), float(p_w[2]))
        p_a = T_inv @ p_w
        return (float(p_a[0]), float(p_a[1]), float(p_a[2]))

    def _scene_csys_shape_in_world(self, ais: Any, loc: TopLoc_Location) -> Any:
        """Part-local AIS shape placed in world space (same convention as ``ctx.SetLocation``)."""
        try:
            sh = ais.Shape()
        except (AttributeError, TypeError, RuntimeError):
            return None
        if sh is None:
            return None
        try:
            if sh.IsNull():
                return None
        except (AttributeError, TypeError):
            return None
        try:
            return sh.Moved(loc)
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform

            bt = BRepBuilderAPI_Transform(sh, loc.Transformation(), True)
            return bt.Shape()
        except (ImportError, TypeError, RuntimeError, AttributeError):
            return sh

    def _scene_csys_world_extent_mm(self) -> float | None:
        """Largest world AABB edge length (mm) over AIS bodies: full assembly or isolated set."""
        try:
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
        except ImportError:
            return None
        visible = self._isolation_visible_ids
        ctx = self._viewport.context
        box = Bnd_Box()
        box.SetGap(0.0)
        n = 0
        for _uid, ais in self._uuid_to_ais.items():
            if visible is not None and _uid not in visible:
                continue
            loc = ctx.Location(ais)
            shw = self._scene_csys_shape_in_world(ais, loc)
            if shw is None:
                continue
            try:
                brepbndlib.Add(shw, box, False)
            except (TypeError, RuntimeError):
                continue
            n += 1
        if n == 0 or box.IsVoid():
            return None
        try:
            x_min, y_min, z_min, x_max, y_max, z_max = box.Get()
        except (TypeError, RuntimeError, ValueError):
            return None
        dx = float(x_max - x_min)
        dy = float(y_max - y_min)
        dz = float(z_max - z_min)
        m = max(dx, dy, dz)
        return m if m > 1e-9 else None

    def _scene_csys_arrow_length_mm(self, loc: TopLoc_Location) -> float:
        """Axis length from visible geometry extent, with a mild camera distance tweak."""
        cfg = self._scene_axes_config
        fallback = max(1.0, float(cfg.length))
        extent = self._scene_csys_world_extent_mm()
        if extent is None:
            extent = fallback
        geom = extent * float(_SCENE_CSYS_EXTENT_FRACTION)
        geom = max(4.0, min(4000.0, geom))
        try:
            world = gp_Pnt(0.0, 0.0, 0.0).Transformed(loc.Transformation())
            view = self._viewport.view
            cam = view.Camera()
            eye = cam.Eye()
            d = cam.Direction()
            vx = float(world.X() - eye.X())
            vy = float(world.Y() - eye.Y())
            vz = float(world.Z() - eye.Z())
            dist = abs(vx * float(d.X()) + vy * float(d.Y()) + vz * float(d.Z()))
            if dist < 1e-9:
                dist = float(cam.Distance())
            t = min(1.0, max(0.0, dist / 6000.0))
            cam_scale = _SCENE_CSYS_CAM_SCALE_MIN + (
                (_SCENE_CSYS_CAM_SCALE_MAX - _SCENE_CSYS_CAM_SCALE_MIN) * t
            )
        except Exception:
            log.debug("scene csys camera scale failed", exc_info=True)
            cam_scale = 1.0
        return float(geom * cam_scale * _SCENE_CSYS_LENGTH_SCALE)

    def _scene_csys_apply_axis_colors(self, tri: Any) -> None:
        """RGB X/Y/Z from ``ViewerOriginAxesConfig`` (datum wire mode)."""
        cfg = self._scene_axes_config
        try:
            from robotics_olp.infrastructure.occ_viewer.shape_display import rgba_to_quantity_color
        except ImportError:
            return
        cx = rgba_to_quantity_color(cfg.x_color)
        cy = rgba_to_quantity_color(cfg.y_color)
        cz = rgba_to_quantity_color(cfg.z_color)
        try:
            from OCC.Core.Prs3d import Prs3d_DP_XAxis, Prs3d_DP_YAxis, Prs3d_DP_ZAxis

            tri.SetDatumPartColor(Prs3d_DP_XAxis, cx)
            tri.SetDatumPartColor(Prs3d_DP_YAxis, cy)
            tri.SetDatumPartColor(Prs3d_DP_ZAxis, cz)
            try:
                from OCC.Core.Prs3d import Prs3d_DP_XArrow, Prs3d_DP_YArrow, Prs3d_DP_ZArrow

                tri.SetDatumPartColor(Prs3d_DP_XArrow, cx)
                tri.SetDatumPartColor(Prs3d_DP_YArrow, cy)
                tri.SetDatumPartColor(Prs3d_DP_ZArrow, cz)
            except (ImportError, AttributeError, TypeError, RuntimeError):
                pass
            return
        except (ImportError, AttributeError, TypeError, RuntimeError):
            pass
        try:
            from OCC.Core.Prs3d import Prs3d_DatumParts

            tri.SetDatumPartColor(Prs3d_DatumParts.Prs3d_DP_XAxis, cx)
            tri.SetDatumPartColor(Prs3d_DatumParts.Prs3d_DP_YAxis, cy)
            tri.SetDatumPartColor(Prs3d_DatumParts.Prs3d_DP_ZAxis, cz)
            try:
                tri.SetDatumPartColor(Prs3d_DatumParts.Prs3d_DP_XArrow, cx)
                tri.SetDatumPartColor(Prs3d_DatumParts.Prs3d_DP_YArrow, cy)
                tri.SetDatumPartColor(Prs3d_DatumParts.Prs3d_DP_ZArrow, cz)
            except (AttributeError, TypeError, RuntimeError):
                pass
        except (ImportError, AttributeError, TypeError, RuntimeError):
            log.debug("scene csys axis colors not supported in this OCC build", exc_info=True)

    def _scene_csys_apply_datum_display_mode(self, tri: Any) -> None:
        """Wireframe vs shaded OCCT datum presentation."""
        cfg = self._scene_axes_config
        try:
            from OCC.Core.Prs3d import Prs3d_DM_Shaded, Prs3d_DM_WireFrame

            if cfg.datum_display_mode == "wireframe":
                tri.SetDatumDisplayMode(Prs3d_DM_WireFrame)
            else:
                tri.SetDatumDisplayMode(Prs3d_DM_Shaded)
        except (ImportError, TypeError, AttributeError, RuntimeError):
            pass

    def _scene_csys_sync_datum_shading(self, tri: Any) -> None:
        """Shaded mode: stock cone size via ``ShadingConeLengthPercent`` and ``ShadingConeRadiusPercent`` on ``DatumAspect``."""
        cfg = self._scene_axes_config
        if cfg.datum_display_mode != "shaded":
            _tri_datum_reset_shading_cone_pct(tri)
            _tri_set_draw_arrows(tri)
            return
        ts = max(0.25, min(8.0, float(cfg.arrow_tip_length_scale)))
        cone_pct = max(0.04, min(0.38, _TIP_LENGTH_FRAC_PER_UNIT_SCALE * ts))
        rs = max(0.25, min(4.0, float(cfg.arrow_tip_radius_scale)))
        radius_pct = max(0.015, min(0.14, _DEFAULT_DATUM_CONE_RADIUS_PCT * rs))
        _tri_set_draw_arrows(tri, True)
        _tri_datum_set_shading_cone_pct(tri, cone_pct, radius_pct)

    def _scene_csys_apply_line_width(self, tri: Any) -> None:
        """Screen-space line width from ``ViewerOriginAxesConfig.thickness`` (datum wire mode)."""
        w = float(self._scene_axes_config.thickness)
        if w <= 0.0:
            return
        try:
            from OCC.Core.Prs3d import Prs3d_DP_XAxis, Prs3d_DP_YAxis, Prs3d_DP_ZAxis

            da = tri.Attributes().DatumAspect()
            for part in (Prs3d_DP_XAxis, Prs3d_DP_YAxis, Prs3d_DP_ZAxis):
                da.LineAspect(part).SetWidth(w)
            return
        except (ImportError, AttributeError, TypeError, RuntimeError):
            pass
        try:
            from OCC.Core.Prs3d import Prs3d_DatumParts

            da = tri.Attributes().DatumAspect()
            for part in (
                Prs3d_DatumParts.Prs3d_DP_XAxis,
                Prs3d_DatumParts.Prs3d_DP_YAxis,
                Prs3d_DatumParts.Prs3d_DP_ZAxis,
            ):
                da.LineAspect(part).SetWidth(w)
        except (ImportError, AttributeError, TypeError, RuntimeError):
            log.debug("scene csys line width not supported in this OCC build", exc_info=True)

    def _scene_csys_apply_label_style(self, tri: Any) -> None:
        """X/Y/Z axis labels: black; text height tracks axis length but stays bounded."""
        try:
            sz = float(tri.Size())
        except (TypeError, AttributeError, RuntimeError):
            sz = 80.0
        sz = max(1.0, sz)
        # sqrt: readable growth for small/medium parts without huge glyphs on large axes.
        raw = (float(_SCENE_CSYS_LABEL_BASE) + math.sqrt(sz) * float(_SCENE_CSYS_LABEL_SQRT_COEFF)) * float(
            _SCENE_CSYS_LABEL_HEIGHT_FACTOR
        )
        h = min(float(_SCENE_CSYS_LABEL_HEIGHT_MAX), max(float(_SCENE_CSYS_LABEL_HEIGHT_MIN), raw))
        h *= float(_SCENE_CSYS_LABEL_HEIGHT_SCALE)
        try:
            from OCC.Core.Prs3d import Prs3d_DP_XAxis, Prs3d_DP_YAxis, Prs3d_DP_ZAxis
            from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_sRGB

            black = Quantity_Color(0.0, 0.0, 0.0, Quantity_TOC_sRGB)
            da = tri.Attributes().DatumAspect()
            for part in (Prs3d_DP_XAxis, Prs3d_DP_YAxis, Prs3d_DP_ZAxis):
                ta = da.TextAspect(part)
                ta.SetHeight(h)
                ta.SetColor(black)
            return
        except (ImportError, AttributeError, TypeError, RuntimeError):
            pass
        try:
            from OCC.Core.Prs3d import Prs3d_DatumParts
            from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_sRGB

            black = Quantity_Color(0.0, 0.0, 0.0, Quantity_TOC_sRGB)
            da = tri.Attributes().DatumAspect()
            for part in (
                Prs3d_DatumParts.Prs3d_DP_XAxis,
                Prs3d_DatumParts.Prs3d_DP_YAxis,
                Prs3d_DatumParts.Prs3d_DP_ZAxis,
            ):
                ta = da.TextAspect(part)
                ta.SetHeight(h)
                ta.SetColor(black)
        except (ImportError, AttributeError, TypeError, RuntimeError):
            try:
                from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_sRGB

                black = Quantity_Color(0.0, 0.0, 0.0, Quantity_TOC_sRGB)
                ta = tri.Attributes().DatumAspect().TextAspect()
                ta.SetHeight(h)
                ta.SetColor(black)
            except (ImportError, AttributeError, TypeError, RuntimeError):
                log.debug("scene csys label style not supported in this OCC build", exc_info=True)

    def _scene_csys_ensure(self) -> None:
        if getattr(self, "_scene_csys_trihedron", None) is not None:
            return
        if not self._scene_axes_config.enabled:
            return
        if self._assembly is None or not self._uuid_to_ais:
            return
        try:
            from OCC.Core.AIS import AIS_Trihedron
            from OCC.Core.Geom import Geom_Axis2Placement
            from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Top
        except ImportError:
            log.warning("AIS_Trihedron unavailable; scene coordinate axes disabled")
            return

        ctx = self._viewport.context
        geom = Geom_Axis2Placement(gp_Ax2())
        tri: Any = AIS_Trihedron(geom)
        self._scene_csys_apply_datum_display_mode(tri)
        try:
            tri.Attributes().SetOwnDatumAspects()
        except (TypeError, RuntimeError, AttributeError):
            pass
        try:
            ctx.SetZLayer(tri, Graphic3d_ZLayerId_Top, False)
        except (TypeError, AttributeError, RuntimeError):
            pass
        try:
            loc0 = self._scene_csys_target_location()
            tri.SetSize(self._scene_csys_arrow_length_mm(loc0))
            ctx.SetLocation(tri, loc0)
        except (TypeError, AttributeError, RuntimeError):
            loc0 = TopLoc_Location()
        self._scene_csys_apply_axis_colors(tri)
        self._scene_csys_apply_line_width(tri)
        self._scene_csys_apply_label_style(tri)
        ctx.Display(tri, False)
        self._scene_csys_sync_datum_shading(tri)
        self._scene_csys_redisplay_trihedron(tri)
        try:
            ctx.Deactivate(tri)
        except (TypeError, RuntimeError, AttributeError):
            pass
        self._scene_csys_trihedron = tri

    def _update_scene_coordinate_axes(self) -> None:
        """Place / scale the trihedron from isolation + focus; no-op if scene empty."""
        if not self._scene_axes_config.enabled:
            self._scene_csys_remove()
            return
        if self._assembly is None or not self._uuid_to_ais:
            self._scene_csys_remove()
            return
        self._scene_csys_ensure()
        tri = getattr(self, "_scene_csys_trihedron", None)
        if tri is None:
            return
        ctx = self._viewport.context
        loc = self._scene_csys_target_location()
        try:
            ctx.SetLocation(tri, loc)
            tri.SetSize(self._scene_csys_arrow_length_mm(loc))
            self._scene_csys_apply_axis_colors(tri)
            self._scene_csys_apply_line_width(tri)
            self._scene_csys_apply_label_style(tri)
            self._scene_csys_sync_datum_shading(tri)
            self._scene_csys_redisplay_trihedron(tri)
            ctx.UpdateCurrentViewer()
        except Exception:
            log.debug("update scene coordinate axes failed", exc_info=True)

    def _scene_csys_refresh_scale(self) -> None:
        """Update trihedron size after camera moves (with ``refresh_vertex_marker_scale``)."""
        tri = getattr(self, "_scene_csys_trihedron", None)
        if tri is None:
            return
        ctx = self._viewport.context
        loc = self._scene_csys_target_location()
        try:
            tri.SetSize(self._scene_csys_arrow_length_mm(loc))
            self._scene_csys_apply_axis_colors(tri)
            self._scene_csys_apply_line_width(tri)
            self._scene_csys_apply_label_style(tri)
            self._scene_csys_sync_datum_shading(tri)
            self._scene_csys_redisplay_trihedron(tri)
            ctx.UpdateCurrentViewer()
        except Exception:
            log.debug("scene csys refresh scale failed", exc_info=True)
