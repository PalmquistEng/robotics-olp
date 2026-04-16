"""Scene-root AIS trihedron: world assembly axes vs isolated instance local frame."""

from __future__ import annotations

import logging
from typing import Any

from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.gp import gp_Ax2, gp_Pnt

log = logging.getLogger(__name__)

# Trihedron length vs previous default (camera-scaled length is multiplied by this).
_SCENE_CSYS_LENGTH_SCALE = 0.25


class OccViewerCoordinateSystemMixin:
    """Display AIS_Trihedron at world origin or at the active / sole isolated instance transform."""

    def _scene_csys_remove(self) -> None:
        ais = getattr(self, "_scene_csys_trihedron", None)
        if ais is None:
            return
        ctx = self._viewport.context
        try:
            ctx.Remove(ais, False)
        except (TypeError, RuntimeError, AttributeError):
            pass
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

    def _scene_csys_arrow_length_mm(self, loc: TopLoc_Location) -> float:
        """Scale triad in model space from camera distance (approx. constant on-screen size)."""
        cfg = self._scene_axes_config
        base = float(cfg.length)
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
            scale = max(0.04, min(0.22, dist / 3500.0))
            raw = max(8.0, min(600.0, base * (1.0 + 12.0 * scale)))
            return raw * _SCENE_CSYS_LENGTH_SCALE
        except Exception:
            log.debug("scene csys size from camera failed", exc_info=True)
            return float(base) * _SCENE_CSYS_LENGTH_SCALE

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
            from OCC.Core.Prs3d import Prs3d_DM_WireFrame
        except ImportError:
            log.warning("AIS_Trihedron unavailable; scene coordinate axes disabled")
            return

        ctx = self._viewport.context
        geom = Geom_Axis2Placement(gp_Ax2())
        tri: Any = AIS_Trihedron(geom)
        try:
            tri.SetDatumDisplayMode(Prs3d_DM_WireFrame)
        except (TypeError, AttributeError, RuntimeError):
            pass
        try:
            ctx.SetZLayer(tri, Graphic3d_ZLayerId_Top, False)
        except (TypeError, AttributeError, RuntimeError):
            pass
        try:
            tri.SetSize(float(self._scene_axes_config.length) * _SCENE_CSYS_LENGTH_SCALE)
        except (TypeError, AttributeError, RuntimeError):
            pass
        self._scene_csys_apply_axis_colors(tri)
        self._scene_csys_apply_line_width(tri)
        ctx.Display(tri, False)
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
            ctx.Redisplay(tri, False)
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
            ctx.Redisplay(tri, False)
            ctx.UpdateCurrentViewer()
        except Exception:
            log.debug("scene csys refresh scale failed", exc_info=True)
