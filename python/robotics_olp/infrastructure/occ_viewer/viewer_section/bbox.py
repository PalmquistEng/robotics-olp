"""Scene-bbox queries used to size the preview rectangle, gizmo, and per-part cap nudges."""

from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from PySide6.QtCore import QTimer

from OCC.Core.AIS import AIS_Shaded, AIS_Shape, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_SOLID
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.Graphic3d import (
    Graphic3d_ClipPlane,
    Graphic3d_MaterialAspect,
)
from OCC.Core.Graphic3d import Graphic3d_NameOfMaterial as _NMat
from OCC.Core.Prs3d import Prs3d_LineAspect
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.part import PartDefinition, PartMetadata
from robotics_olp.domain.model.section import SectionPlaneState, SectionSource

from ._helpers import (
    _CAP_HATCH_ENABLED,
    _DEBUG_SECTION_EDGES,
    _GIZMO_HIT_TOLERANCE_PX,
    _GIZMO_TRANSLATE_RGBA,
    _SKIP_PREVIEW,
    _closest_param_on_axis_to_ray,
    _count_explorer,
    _normalize_vec3,
    _rgba_to_quantity,
    _segment_distance_px,
    _v3_add,
    _v3_cross,
    _v3_dot,
    _v3_norm,
    _v3_scale,
    _v3_sub,
    _v3_unit,
)
from ._types import (
    _CapJob,
    _GizmoHandles,
    _SavedRenderParams,
    _SectionDrag,
    _SectionEntry,
)

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerSectionConfig

log = logging.getLogger(__name__)


class OccViewerSectionBBoxMixin:
    """``_scene_bbox_corners`` / ``_plane_local_extent_from_bbox`` / ``_preview_face_bounds``."""

    def _scene_bbox_corners(
        self,
    ) -> tuple[tuple[float, float, float], ...]:
        """8 world-space bbox corners over all displayed AIS, or ``()``.

        We return corners (not just min/max) because the preview
        rectangle is sized by *projecting* the bbox onto the section
        plane — only the plane-aligned extents matter, and for an
        oblique plane (e.g. picked from a tilted face) the world-axis
        bbox would grossly oversize it.
        """
        try:
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
        except ImportError:
            return ()
        uid_to_ais = getattr(self, "_uuid_to_ais", None)
        if not uid_to_ais:
            return ()
        ctx = self._viewport.context
        box = Bnd_Box()
        box.SetGap(0.0)
        added = 0
        for _uid, ais in uid_to_ais.items():
            try:
                loc = ctx.Location(ais)
            except (AttributeError, TypeError, RuntimeError):
                continue
            shw = self._scene_csys_shape_in_world(ais, loc)
            if shw is None:
                continue
            try:
                brepbndlib.Add(shw, box, False)
                added += 1
            except (TypeError, RuntimeError):
                continue
        if added == 0 or box.IsVoid():
            return ()
        try:
            x_min, y_min, z_min, x_max, y_max, z_max = box.Get()
        except (TypeError, RuntimeError, ValueError):
            return ()
        return tuple(
            (float(xi), float(yi), float(zi))
            for xi in (x_min, x_max)
            for yi in (y_min, y_max)
            for zi in (z_min, z_max)
        )

    def _scene_bbox_center_and_size(
        self,
    ) -> tuple[tuple[float, float, float], float, float] | None:
        """World-space ``(center, diag_mm, max_side_mm)`` over all displayed AIS."""
        corners = self._scene_bbox_corners()
        if not corners:
            return None
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        zs = [c[2] for c in corners]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        cz = 0.5 * (min(zs) + max(zs))
        dx = max(xs) - min(xs)
        dy = max(ys) - min(ys)
        dz = max(zs) - min(zs)
        diag = max(1.0, (dx * dx + dy * dy + dz * dz) ** 0.5)
        max_side = max(1.0, dx, dy, dz)
        return (cx, cy, cz), diag, max_side

    # Back-compat alias — external callers (e.g. SectionMixin) use this
    # to discover the scene centre; drop when we stop caring.
    def _scene_bbox_center_and_diag(
        self,
    ) -> tuple[tuple[float, float, float], float] | None:
        res = self._scene_bbox_center_and_size()
        if res is None:
            return None
        center, diag, _max_side = res
        return center, diag

    def _plane_local_extent_from_bbox(
        self,
        pln: gp_Pln,
        corners: tuple[tuple[float, float, float], ...],
    ) -> tuple[float, float, float, float] | None:
        """``(umin, umax, vmin, vmax)`` of the bbox corners in the plane's frame.

        The plane-local frame is ``gp_Pln.Position()`` — an ``X``
        direction (u) and ``Y`` direction (v) perpendicular to the
        plane normal. Projecting the eight world-space bbox corners
        and taking their extents gives a rectangle that exactly covers
        the model's footprint on the plane. We then inflate it by the
        configured margin to get the ghost-plane preview.
        """
        if not corners:
            return None
        pos = pln.Position()
        origin = pos.Location()
        ox, oy, oz = origin.X(), origin.Y(), origin.Z()
        xd = pos.XDirection()
        yd = pos.YDirection()
        xx, xy, xz = xd.X(), xd.Y(), xd.Z()
        yx, yy, yz = yd.X(), yd.Y(), yd.Z()
        us: list[float] = []
        vs: list[float] = []
        for cx_, cy_, cz_ in corners:
            dx = cx_ - ox
            dy = cy_ - oy
            dz = cz_ - oz
            us.append(dx * xx + dy * xy + dz * xz)
            vs.append(dx * yx + dy * yy + dz * yz)
        return (min(us), max(us), min(vs), max(vs))

    def _preview_face_bounds(
        self,
        entry: _SectionEntry,
        pln: gp_Pln,
    ) -> tuple[float, float, float, float] | None:
        """``(umin, umax, vmin, vmax)`` for the preview face, inflated 20 %.

        The extent comes from the bbox corners projected onto the
        plane's own (u, v) axes, so the ghost rectangle tracks the
        model's footprint on the cut — not the axis-aligned world
        bbox, which would be far too large for an oblique plane or a
        thin part.
        """
        corners = entry.scene_bbox_corners
        if not corners:
            corners = self._scene_bbox_corners()
            entry.scene_bbox_corners = corners
        if not corners:
            return None
        extent = self._plane_local_extent_from_bbox(pln, corners)
        if extent is None:
            return None
        umin, umax, vmin, vmax = extent
        # Inflate each axis symmetrically by ``preview_scale`` — 0.20
        # means 10 % overhang on each side (total edge = 1.2 × bbox
        # footprint). Small padding floor keeps the preview visible
        # when the plane passes through a degenerate (flat) region.
        margin_frac = max(0.0, float(self._section_config().preview_scale))
        du = max(1.0, umax - umin)
        dv = max(1.0, vmax - vmin)
        pad_u = 0.5 * margin_frac * du
        pad_v = 0.5 * margin_frac * dv
        return (umin - pad_u, umax + pad_u, vmin - pad_v, vmax + pad_v)

