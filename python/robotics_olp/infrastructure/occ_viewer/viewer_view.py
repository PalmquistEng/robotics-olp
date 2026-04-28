"""Camera, fit, and view-mode switching (shaded / shaded+edges / wireframe)."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

import numpy as np

from OCC.Core.AIS import AIS_ColoredShape, AIS_Shaded, AIS_Shape, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_SOLID
from OCC.Core.GeomAbs import GeomAbs_Shape
from OCC.Core.Graphic3d import Graphic3d_Camera, Graphic3d_TOSM_PBR
from OCC.Core.Prs3d import Prs3d_LineAspect
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from OCC.Core.V3d import (
    V3d_Xneg,
    V3d_Xpos,
    V3d_XposYnegZpos,
    V3d_Yneg,
    V3d_Ypos,
    V3d_Zneg,
    V3d_Zpos,
)
from OCC.Core.gp import gp_Dir, gp_Pnt, gp_Vec

from robotics_olp.domain.model.selection import ViewMode, ViewPreset
from robotics_olp.geometry.transform import occ_location_to_4x4
from robotics_olp.infrastructure.occ_viewer.shape_display import seam_filtered_edge_compound
from robotics_olp.infrastructure.occ_viewer.viewer_constants import BLACK

log = logging.getLogger(__name__)


def _view_preset_proj_axis_xyz(preset: ViewPreset) -> tuple[float, float, float]:
    """Match ``V3d::GetProjAxis`` (Z-up / ``theIsYup=False``) from OCCT ``V3d.hxx``."""
    match preset:
        case ViewPreset.FRONT:
            return (0.0, -1.0, 0.0)  # V3d_Yneg
        case ViewPreset.BACK:
            return (0.0, 1.0, 0.0)  # V3d_Ypos
        case ViewPreset.RIGHT:
            return (1.0, 0.0, 0.0)  # V3d_Xpos
        case ViewPreset.LEFT:
            return (-1.0, 0.0, 0.0)  # V3d_Xneg
        case ViewPreset.TOP:
            return (0.0, 0.0, 1.0)  # V3d_Zpos
        case ViewPreset.BOTTOM:
            return (0.0, 0.0, -1.0)  # V3d_Zneg
        case ViewPreset.ISOMETRIC:
            return (1.0, -1.0, 1.0)  # V3d_XposYnegZpos
        case _:
            return (0.0, -1.0, 0.0)


def _view_preset_initial_up_xyz_zup(preset: ViewPreset) -> tuple[float, float, float]:
    """Match ``Graphic3d_Vec3d anUp`` tweaks in ``V3d_View::SetProj`` (Z-up)."""
    if preset == ViewPreset.TOP:
        return (0.0, 1.0, 0.0)
    if preset == ViewPreset.BOTTOM:
        return (0.0, -1.0, 0.0)
    return (0.0, 0.0, 1.0)


def _view_preset_proj_axis_xyz_isolate(preset: ViewPreset) -> tuple[float, float, float]:
    """Eye offset from center in *part local* for isolated instance views.

    OCCT world defaults use ``Y`` as the ``Front``/``Back`` viewing axis (XZ on screen).
    Many STEP/mechanical parts carry length or primary symmetry on **local Z** (as in the
    viewport trihedron). Here ``Front``/``Back`` look along ``±Z``; ``Top``/``Bottom``
    use ``±Y`` (the former world-style side elevations); ``Right``/``Left`` stay on ``±X``.
    """
    match preset:
        case ViewPreset.FRONT:
            return (0.0, 0.0, 1.0)
        case ViewPreset.BACK:
            return (0.0, 0.0, -1.0)
        case ViewPreset.RIGHT:
            return (1.0, 0.0, 0.0)
        case ViewPreset.LEFT:
            return (-1.0, 0.0, 0.0)
        case ViewPreset.TOP:
            return (0.0, -1.0, 0.0)
        case ViewPreset.BOTTOM:
            return (0.0, 1.0, 0.0)
        case ViewPreset.ISOMETRIC:
            return (1.0, -1.0, 1.0)
        case _:
            return (0.0, 0.0, 1.0)


def _view_preset_initial_up_for_back_axis(bx: float, by: float, bz: float) -> tuple[float, float, float]:
    """Initial camera up for Z-up viewer, matching ``V3d_View::SetProj`` rules for *back* axis."""
    ax, ay, az = abs(bx), abs(by), abs(bz)
    if az >= ax and az >= ay and az > 1e-6:
        return (0.0, 1.0, 0.0) if bz > 0 else (0.0, -1.0, 0.0)
    return (0.0, 0.0, 1.0)


def _view_preset_screen_up_orthogonal_to_view(view_dir_world: np.ndarray) -> gp_Dir:
    """Unit *screen up* perpendicular to view direction (into scene), for isometric / diagonal axes."""
    vd = np.asarray(view_dir_world, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(vd))
    if n < 1e-12:
        return gp_Dir(0.0, 0.0, 1.0)
    vd /= n
    for ref in (
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    ):
        c = np.cross(ref, vd)
        nc = float(np.linalg.norm(c))
        if nc > 1e-3:
            c /= nc
            return gp_Dir(float(c[0]), float(c[1]), float(c[2]))
    return gp_Dir(0.0, 0.0, 1.0)


def _view_preset_rotate_unit_dir(R: np.ndarray, x: float, y: float, z: float) -> gp_Dir:
    """Rotate a unit axis from part/trihedron frame into world (same 3×3 as ``occ_location_to_4x4``)."""
    v = np.array([x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return gp_Dir(0.0, -1.0, 0.0)
    v = R @ (v / n)
    n2 = float(np.linalg.norm(v))
    if n2 < 1e-12:
        return gp_Dir(0.0, -1.0, 0.0)
    v /= n2
    return gp_Dir(float(v[0]), float(v[1]), float(v[2]))


_VIEW_PRESET_V3D = {
    ViewPreset.FRONT: V3d_Yneg,
    ViewPreset.BACK: V3d_Ypos,
    ViewPreset.RIGHT: V3d_Xpos,
    ViewPreset.LEFT: V3d_Xneg,
    ViewPreset.TOP: V3d_Zpos,
    ViewPreset.BOTTOM: V3d_Zneg,
    ViewPreset.ISOMETRIC: V3d_XposYnegZpos,
}


class OccViewerViewMixin:
    """Orbit/pan/zoom stubs, fit, projection, presets, and ``set_view_mode``."""

    def _wireframe_body_should_show(self, uid: UUID) -> bool:
        """Respect tree hide and isolate when showing wireframe bodies or edge overlays."""
        iso = self._isolation_visible_ids
        hidden = self._manual_hidden_instance_ids
        return (iso is None or uid in iso) and uid not in hidden

    def orbit(self, dx: float, dy: float) -> None:
        pass

    def pan(self, dx: float, dy: float) -> None:
        pass

    def zoom(self, factor: float) -> None:
        pass

    def fit_all(self) -> None:
        self._viewport.display.FitAll()
        self.refresh_vertex_marker_scale()

    def fit_to_selection(self, instance_ids: set[UUID]) -> None:
        if not instance_ids:
            return
        ctx = self._viewport.context
        ctx.ClearSelected(False)
        for uid in instance_ids:
            ais = self._uuid_to_ais.get(uid)
            if ais is not None:
                ctx.AddOrRemoveSelected(ais, False)
        ctx.FitSelected(self._viewport.view, 0.05, True)
        ctx.ClearSelected(True)
        self.refresh_vertex_marker_scale()

    def set_orthographic(self, enabled: bool) -> None:
        """Toggle projection while keeping the same apparent zoom (view-plane height)."""
        view = self._viewport.view
        camera = view.Camera()
        dist = camera.Distance()
        vd_before = camera.ViewDimensions(dist)
        height_before = vd_before.Y()
        if enabled:
            camera.SetProjectionType(Graphic3d_Camera.Projection_Orthographic)
        else:
            camera.SetProjectionType(Graphic3d_Camera.Projection_Perspective)
        vd_after = camera.ViewDimensions(camera.Distance())
        h_after = vd_after.Y()
        if h_after > 1e-12 and height_before > 0:
            camera.SetScale(camera.Scale() * (height_before / h_after))
        view.Redraw()

    def set_view_preset(self, preset: ViewPreset) -> None:
        proj = _VIEW_PRESET_V3D.get(preset)
        if proj is None:
            return
        if self._view_preset_use_isolated_instance_frame():
            self._set_view_preset_instance_frame(preset, proj)
        else:
            self._viewport.view.SetProj(proj)
            self._viewport.display.FitAll()
        self.refresh_vertex_marker_scale()

    def _view_preset_use_isolated_instance_frame(self) -> bool:
        """Use instance-relative presets whenever anything is isolated (see trihedron / bbox center)."""
        # Do not gate on ``gp_Trsf.IsIdentity`` / ``Value(i,j)`` heuristics: pythonocc builds differ and
        # a too-eager identity check skipped the custom path entirely (world ``SetProj`` every time).
        return self._isolation_visible_ids is not None

    def _isolation_visible_bnd_box_world(self) -> Any | None:
        """Union world-space bbox over isolated instances, or *None* if empty."""
        try:
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
        except ImportError:
            return None
        visible = self._isolation_visible_ids
        if visible is None or not visible:
            return None
        ctx = self._viewport.context
        box = Bnd_Box()
        box.SetGap(0.0)
        n = 0
        for uid, ais in self._uuid_to_ais.items():
            if uid not in visible:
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
        return box

    def _isolation_visible_bbox_center_world(self) -> gp_Pnt | None:
        """World-space center of the union bbox over instances in the current isolate set."""
        box = self._isolation_visible_bnd_box_world()
        if box is None:
            return None
        try:
            x_min, y_min, z_min, x_max, y_max, z_max = box.Get()
        except (TypeError, RuntimeError, ValueError):
            return None
        return gp_Pnt(
            0.5 * (float(x_min) + float(x_max)),
            0.5 * (float(y_min) + float(y_max)),
            0.5 * (float(z_min) + float(z_max)),
        )

    def _set_view_preset_instance_frame(self, preset: ViewPreset, proj_fallback: object) -> None:
        """Orient presets in the instance / trihedron frame (see ``_view_preset_proj_axis_xyz_isolate``)."""
        loc = self._scene_csys_target_location()
        T = occ_location_to_4x4(loc)
        R = T[:3, :3]

        bx, by, bz = _view_preset_proj_axis_xyz_isolate(preset)
        a_bck_w = _view_preset_rotate_unit_dir(R, bx, by, bz)

        # Into-scene unit vector (eye → center) matches ``gp_Vec(eye, center)`` / ``-a_bck_w`` placement.
        view_dir_w = np.array([-a_bck_w.X(), -a_bck_w.Y(), -a_bck_w.Z()], dtype=np.float64)
        if preset == ViewPreset.ISOMETRIC:
            # OCCT ``V3d_XposYnegZpos`` uses default Z-up (0,0,1) before ``OrthogonalizeUp``; match that
            # in the part frame, then fall back if it is nearly parallel to the diagonal view ray.
            u_iso = R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            nu = float(np.linalg.norm(u_iso))
            if nu > 1e-12:
                u_iso /= nu
            vd = view_dir_w / max(float(np.linalg.norm(view_dir_w)), 1e-12)
            if nu < 1e-12 or abs(float(np.dot(u_iso, vd))) > 0.88:
                up_w = _view_preset_screen_up_orthogonal_to_view(vd)
            else:
                up_w = gp_Dir(float(u_iso[0]), float(u_iso[1]), float(u_iso[2]))
        else:
            ux, uy, uz = _view_preset_initial_up_for_back_axis(bx, by, bz)
            up_arr = R @ np.array([ux, uy, uz], dtype=np.float64)
            n_up = float(np.linalg.norm(up_arr))
            if n_up < 1e-12:
                up_arr = R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
                n_up = float(np.linalg.norm(up_arr))
            if n_up < 1e-12:
                up_w = gp_Dir(0.0, 0.0, 1.0)
            else:
                up_arr /= n_up
                up_w = gp_Dir(float(up_arr[0]), float(up_arr[1]), float(up_arr[2]))

        center = self._isolation_visible_bbox_center_world()
        if center is None:
            center = gp_Pnt(0.0, 0.0, 0.0).Transformed(loc.Transformation())

        view = self._viewport.view
        cam = view.Camera()
        dist = float(cam.Eye().Distance(cam.Center()))
        if dist < 1e-6:
            dist = 500.0

        eye = gp_Pnt(
            center.X() + a_bck_w.X() * dist,
            center.Y() + a_bck_w.Y() * dist,
            center.Z() + a_bck_w.Z() * dist,
        )
        oriented_ok = False
        try:
            # Primary: set eye, target, and direction explicitly (always consistent).
            cam.SetEye(eye)
            cam.SetCenter(center)
            cam.SetDirection(gp_Dir(gp_Vec(eye, center)))
            cam.SetUp(up_w)
            try:
                cam.OrthogonalizeUp()
            except (AttributeError, TypeError, RuntimeError):
                pass
            oriented_ok = True
        except (AttributeError, TypeError, RuntimeError):
            log.debug("Graphic3d_Camera preset failed, trying V3d_View", exc_info=True)
            try:
                view.SetAt(center.X(), center.Y(), center.Z())
                view.SetProj(a_bck_w.X(), a_bck_w.Y(), a_bck_w.Z())
                view.SetUp(up_w.X(), up_w.Y(), up_w.Z())
                view.SetEye(eye.X(), eye.Y(), eye.Z())
                oriented_ok = True
            except (AttributeError, TypeError, RuntimeError):
                log.debug("V3d_View instance-frame preset failed, falling back to world SetProj", exc_info=True)
                view.SetProj(proj_fallback)

        if oriented_ok:
            self._view_preset_fit_isolation_extent(view)
        else:
            self._viewport.display.FitAll()

    def _view_preset_fit_isolation_extent(self, view: Any) -> None:
        """Zoom so the isolated geometry fills the view while keeping the current orientation."""
        box = self._isolation_visible_bnd_box_world()
        if box is None:
            self._view_preset_z_fit(view)
            return
        try:
            view.FitAll(box, 0.05, True)
            return
        except TypeError:
            pass
        try:
            view.FitAll(box, 0.05)
            return
        except TypeError:
            pass
        try:
            cam = view.Camera()
            cam.ZFitAll(1.05, box, box)
            return
        except (AttributeError, TypeError, RuntimeError):
            pass
        self._view_preset_z_fit(view)

    def _view_preset_z_fit(self, view: Any) -> None:
        """Zoom to content without changing view direction (OCCT ``ZFitAll``)."""
        try:
            view.ZFitAll(1.05)
            return
        except TypeError:
            pass
        try:
            view.ZFitAll()
            return
        except (AttributeError, TypeError):
            pass
        self._viewport.display.FitAll()

    def update_camera(self) -> None:
        pass

    def get_qimage(self) -> None:
        return None

    def resize_offscreen(self, width: int, height: int) -> None:
        pass

    def _apply_face_boundary_on_instances(self, enabled: bool) -> None:
        """Toggle BRep face boundary lines on each AIS (root + per-face custom drawers)."""
        ctx = self._viewport.context
        for uid, ais in self._uuid_to_ais.items():
            ci = self._uuid_to_instance.get(uid)
            if ci is None or ci.part.occ_shape is None:
                continue
            shape = ci.part.occ_shape
            ais.Attributes().SetFaceBoundaryDraw(enabled)
            if enabled:
                ais.Attributes().SetFaceBoundaryUpperContinuity(GeomAbs_Shape.GeomAbs_G1)
            if isinstance(ais, AIS_ColoredShape):
                exp = TopExp_Explorer(shape, TopAbs_FACE)
                while exp.More():
                    face = topods.Face(exp.Current())
                    ca = ais.CustomAspects(face)
                    ca.SetFaceBoundaryDraw(enabled)
                    if enabled:
                        ca.SetFaceBoundaryUpperContinuity(GeomAbs_Shape.GeomAbs_G1)
                    exp.Next()
            ctx.Redisplay(ais, False)

    def _tear_down_custom_wireframe(self, ctx: Any) -> None:
        """Remove seam-filtered WF overlays and restore solid appearance (transparency + display mode)."""
        if not self._wf_edge_overlays:
            return
        for o in self._wf_edge_overlays.values():
            try:
                ctx.Erase(o, False)
            except Exception:
                pass
        iso = self._isolation_visible_ids
        hidden = self._manual_hidden_instance_ids
        for uid, ais_body in self._uuid_to_ais.items():
            ci = self._uuid_to_instance.get(uid)
            if ci is None:
                continue
            show = uid not in hidden and (iso is None or uid in iso)
            if show:
                try:
                    ctx.Display(ais_body, False)
                except Exception:
                    pass
            vis = ci.effective_visual()
            if vis.transparency > 0:
                ctx.SetTransparency(ais_body, vis.transparency, False)
            else:
                ctx.UnsetTransparency(ais_body, False)
            try:
                ais_body.SetDisplayMode(AIS_Shaded)
            except Exception:
                pass

    def _ensure_wireframe_edge_overlays(self, ctx: Any) -> None:
        """Lazily build one non-selectable ``AIS_Shape`` (edge compound) per instance."""
        if self._wf_edge_overlays:
            return
        for uid, ais_body in self._uuid_to_ais.items():
            ci = self._uuid_to_instance.get(uid)
            if ci is None or ci.part.occ_shape is None:
                continue
            comp = seam_filtered_edge_compound(ci.part.occ_shape)
            if comp is None:
                log.debug(
                    "Wireframe overlay skipped for instance %s: no edges after seam/smooth filter.",
                    uid,
                )
                continue
            wais = AIS_Shape(comp)
            ctx.SetColor(wais, BLACK, False)
            ctx.SetLocation(wais, ctx.Location(ais_body))
            try:
                ctx.Deactivate(wais)
            except Exception:
                pass
            # Section clipping is attached per-object (so it doesn't
            # also amputate overlays / trihedron / dimensions). Hook
            # any active section's clip plane onto this lazily-built
            # wireframe so it stays cut in sync with the body.
            attach = getattr(self, "attach_active_section_clips_to_ais", None)
            if callable(attach):
                attach(wais)
            self._wf_edge_overlays[uid] = wais

    def _activate_custom_wireframe(self, ctx: Any) -> None:
        """Wireframe via filtered edge compounds; body solids are erased so only edges draw.

        Bodies stay registered with the context (Erase hides presentation) so instance
        picking and topology focus keep working on the original AIS_Shape handles.
        """
        self._ensure_wireframe_edge_overlays(ctx)
        for uid, ais_body in self._uuid_to_ais.items():
            ci = self._uuid_to_instance.get(uid)
            if ci is None:
                continue
            vis = ci.effective_visual()
            overlay = self._wf_edge_overlays.get(uid)
            show = self._wireframe_body_should_show(uid)
            if overlay is not None:
                if show:
                    try:
                        ctx.UnsetTransparency(ais_body, False)
                    except Exception:
                        pass
                    try:
                        ais_body.SetDisplayMode(AIS_Shaded)
                    except Exception:
                        pass
                    try:
                        ctx.Erase(ais_body, False)
                    except Exception:
                        pass
                    try:
                        ctx.Display(overlay, False)
                    except Exception:
                        pass
                    try:
                        overlay.SetDisplayMode(AIS_WireFrame)
                    except Exception:
                        pass
                    try:
                        ctx.Deactivate(overlay)
                    except Exception:
                        pass
                else:
                    try:
                        ctx.Erase(overlay, False)
                    except Exception:
                        pass
                    try:
                        ctx.Erase(ais_body, False)
                    except Exception:
                        pass
            else:
                if not show:
                    try:
                        ctx.Erase(ais_body, False)
                    except Exception:
                        pass
                    continue
                pname = (
                    (ci.part.metadata.name if ci.part.metadata else None)
                    or str(ci.part.id)
                )
                log.warning(
                    "Wireframe: no filtered-edge overlay for instance %s (part=%s); "
                    "using native AIS wireframe for this body (all topological edges).",
                    uid,
                    pname,
                )
                if vis.transparency > 0:
                    ctx.SetTransparency(ais_body, vis.transparency, False)
                else:
                    ctx.UnsetTransparency(ais_body, False)
                try:
                    ais_body.SetDisplayMode(AIS_WireFrame)
                except Exception:
                    pass

    def _sync_wireframe_overlay_visibility(self) -> None:
        """After isolate/visibility/ghost, keep edge-only bodies erased when overlays are active."""
        if self._view_mode != ViewMode.WIREFRAME:
            return
        if not self._wf_overlay_instance_ids:
            return
        ctx = self._viewport.context
        self._ensure_wireframe_edge_overlays(ctx)
        for uid in self._wf_overlay_instance_ids:
            ais_body = self._uuid_to_ais.get(uid)
            overlay = self._wf_edge_overlays.get(uid)
            if ais_body is None or overlay is None:
                continue
            show = self._wireframe_body_should_show(uid)
            if show:
                try:
                    ctx.UnsetTransparency(ais_body, False)
                except Exception:
                    pass
                try:
                    ais_body.SetDisplayMode(AIS_Shaded)
                except Exception:
                    pass
                try:
                    ctx.Erase(ais_body, False)
                except Exception:
                    pass
                try:
                    ctx.Display(overlay, False)
                except Exception:
                    pass
                try:
                    overlay.SetDisplayMode(AIS_WireFrame)
                except Exception:
                    pass
                try:
                    ctx.Deactivate(overlay)
                except Exception:
                    pass
            else:
                try:
                    ctx.Erase(overlay, False)
                except Exception:
                    pass
                try:
                    ctx.Erase(ais_body, False)
                except Exception:
                    pass

    def set_view_mode(self, mode: ViewMode, *, from_load: bool = False) -> None:
        self._view_mode = mode
        ctx = self._viewport.context
        view = self._viewport.view
        drawer = ctx.DefaultDrawer()
        wf_line = Prs3d_LineAspect(BLACK, Aspect_TOL_SOLID, 1.5)

        if mode == ViewMode.SHADED:
            self._tear_down_custom_wireframe(ctx)
            self._wf_overlay_instance_ids = frozenset()
            view.SetComputedMode(False)
            ctx.SetDisplayMode(AIS_Shaded, True)
            view.SetShadingModel(Graphic3d_TOSM_PBR)
            drawer.SetFaceBoundaryDraw(False)
            self._apply_face_boundary_on_instances(False)
        elif mode == ViewMode.SHADED_WITH_EDGES:
            self._tear_down_custom_wireframe(ctx)
            self._wf_overlay_instance_ids = frozenset()
            view.SetComputedMode(False)
            ctx.SetDisplayMode(AIS_Shaded, True)
            view.SetShadingModel(Graphic3d_TOSM_PBR)
            drawer.SetFaceBoundaryDraw(True)
            if not from_load:
                self._apply_face_boundary_on_instances(True)
        elif mode == ViewMode.WIREFRAME:
            view.SetComputedMode(False)
            view.SetShadingModel(Graphic3d_TOSM_PBR)
            drawer.SetFaceBoundaryDraw(False)
            self._apply_face_boundary_on_instances(False)
            drawer.SetWireDraw(True)
            drawer.SetWireAspect(wf_line)
            drawer.SetUnFreeBoundaryDraw(True)
            drawer.SetUnFreeBoundaryAspect(wf_line)
            drawer.SetFreeBoundaryDraw(True)
            drawer.SetFreeBoundaryAspect(wf_line)
            drawer.SetSeenLineAspect(wf_line)
            ctx.SetDisplayMode(AIS_Shaded, True)
            self._activate_custom_wireframe(ctx)
            self._wf_overlay_instance_ids = frozenset(self._wf_edge_overlays.keys())
        ctx.UpdateCurrentViewer()
