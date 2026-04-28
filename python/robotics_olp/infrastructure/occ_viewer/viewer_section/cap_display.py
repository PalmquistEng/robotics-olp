"""AIS display path for cap and debug-edge geometry, including the per-part Z-fighting nudge math."""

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


class OccViewerSectionCapDisplayMixin:
    """``_compute_part_nudge`` / ``_combine_world_loc_with_nudge`` / ``_display_cap_local`` / ``_display_debug_edges_local``."""

    def _compute_part_nudge(
        self,
        cap_compound: Any,
        cap_offset_eps: float,
        scene_diag: float,
    ) -> float:
        """Per-part anti-clipping nudge magnitude (in cap_compound's frame).

        Returns a *very small* perpendicular offset (clamped at
        ``part_diag * 1e-5`` — 0.001 % of the part). Z-fight
        prevention against coplanar body geometry is now handled by
        GPU polygon offset on the cap AIS itself (see
        :meth:`_display_cap_local`), so the only remaining job of
        this nudge is to keep the cap a hair off the GPU clip plane:
        the per-object clip cuts at ``n · (p - origin) = 0`` and a
        cap whose vertices sit *exactly* on that boundary is in a
        floating-point coin-flip about whether each fragment lives
        on the kept side or gets eaten.

        Earlier iterations of this method scaled the nudge by
        ``scene_diag / part_diag`` (capped at 50×) so concentric
        coplanar caps (a bolt cap inside a plate cap) got a
        deterministic depth ordering. With polygon offset doing
        that job at the GPU level we can drop the boost entirely —
        and indeed *must* drop it, because the resulting half-mm
        offset on a 20 mm bushing in a 1 m assembly was clearly
        visible at typical zoom (the "caps end up in slightly wrong
        place" symptom). The remaining ``part_diag * 1e-5`` clamp
        keeps the nudge at sub-pixel scale on every reasonable zoom
        level.

        Cap is in identity-frame here, so bbox is taken in identity-
        frame — magnitude is invariant of instance placement.
        """
        try:
            from OCC.Core.Bnd import Bnd_Box as _BB
            from OCC.Core.BRepBndLib import brepbndlib as _bblib
        except ImportError:
            return cap_offset_eps
        try:
            part_bb = _BB()
            _bblib.Add(cap_compound, part_bb, True)
            if part_bb.IsVoid():
                return cap_offset_eps
            pxmn, pymn, pzmn, pxmx, pymx, pzmx = part_bb.Get()
            part_diag = (
                (pxmx - pxmn) ** 2
                + (pymx - pymn) ** 2
                + (pzmx - pzmn) ** 2
            ) ** 0.5
            if part_diag <= 1e-9:
                return cap_offset_eps
            max_visible = part_diag * 1e-5
            return max(cap_offset_eps, min(cap_offset_eps, max_visible))
        except (AttributeError, RuntimeError, TypeError):
            return cap_offset_eps

    @staticmethod
    def _combine_world_loc_with_nudge(
        world_loc: Any | None,
        n: tuple[float, float, float],
        nudge_mag: float,
    ) -> Any | None:
        """Combine ``world_loc`` (T → world) with a nudge along world *n*.

        Returns the ``TopLoc_Location`` to feed to ``ctx.SetLocation``
        on a cap/hatch ``AIS_Shape`` whose underlying compound lives
        in T-frame. The nudge is applied *in world space* (after
        ``world_loc`` has already brought the geometry into the world
        frame) so the cap clears the GPU clip plane regardless of how
        the part is rotated.
        """
        try:
            from OCC.Core.TopLoc import TopLoc_Location
        except ImportError:
            return world_loc
        try:
            nudge_trsf = gp_Trsf()
            nudge_trsf.SetTranslation(gp_Vec(
                n[0] * nudge_mag, n[1] * nudge_mag, n[2] * nudge_mag,
            ))
        except (AttributeError, TypeError, RuntimeError):
            return world_loc
        if world_loc is None:
            return TopLoc_Location(nudge_trsf)
        try:
            combined = nudge_trsf.Multiplied(world_loc.Transformation())
            return TopLoc_Location(combined)
        except (AttributeError, TypeError, RuntimeError):
            return world_loc

    def _display_cap_local(
        self,
        cap_local: Any,
        world_loc: Any | None,
        cap_color_q: Quantity_Color,
        n: tuple[float, float, float],
        cap_offset_eps: float,
        scene_diag: float,
        other_clips: list[Graphic3d_ClipPlane],
    ) -> AIS_Shape | None:
        """Wrap a T-frame cap compound in an ``AIS_Shape`` and display.

        The compound lives in the part's identity (T) frame so it
        can be cached and reused across instances; we set the AIS
        location to ``world_loc * nudge`` which both places the
        cap in world coords and pushes it ε into the kept half-
        space (so the GPU clip plane doesn't eat its fragments).
        """
        ctx = self._viewport.context
        cap_ais = AIS_Shape(cap_local)
        try:
            cap_ais.SetColor(cap_color_q)
        except (AttributeError, TypeError, RuntimeError):
            pass
        for mat_name in (
            "Graphic3d_NOM_DEFAULT",
            "Graphic3d_NOM_SHINY_PLASTIFIED",
            "Graphic3d_NOM_NEON_GNC",
            "Graphic3d_NOM_PLASTIC",
        ):
            try:
                mat_enum = getattr(_NMat, mat_name)
                mat = Graphic3d_MaterialAspect(mat_enum)
                try:
                    mat.SetAmbientColor(cap_color_q)
                    mat.SetDiffuseColor(cap_color_q)
                except (AttributeError, TypeError, RuntimeError):
                    pass
                cap_ais.SetMaterial(mat)
                break
            except (AttributeError, TypeError, RuntimeError):
                continue
        nudge_mag = self._compute_part_nudge(
            cap_local, cap_offset_eps, scene_diag,
        )
        combined = self._combine_world_loc_with_nudge(
            world_loc, n, nudge_mag,
        )
        if combined is not None:
            try:
                ctx.SetLocation(cap_ais, combined)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("cap: SetLocation(combined) failed", exc_info=True)
        try:
            drawer = cap_ais.Attributes()
            drawer.SetFaceBoundaryDraw(False)
        except (AttributeError, TypeError, RuntimeError):
            pass
        # No GPU polygon offset on the cap. We tried ``Aspect_POM_Fill
        # -1/-1`` to win against coplanar body geometry but it had a
        # nasty side-effect: the cap then sat *in front* of the hatch
        # on the same plane (Aspect_POM_Line is broken for AIS_Shape
        # wireframes in this OCCT build, so the hatch can't match the
        # offset on the line side). We rely instead on the tiny per-
        # part 3D nudge applied via ``world_loc * nudge`` — at
        # ``part_diag * 1e-5`` (0.001 % of the part) it's well below
        # any visible scale, but enough to keep the cap a hair off
        # the GPU clip plane and to give it deterministic ordering
        # against body fragments at the boundary. Hatch uses the
        # *same* nudge so it stays exactly coplanar with the cap;
        # OCCT's default ``GL_LEQUAL`` depth test then lets the
        # later-drawn hatch (on the ``Top`` Z-layer) win the
        # coplanar overdraw, while bodies in front of the cut plane
        # still correctly occlude both.
        for clip in other_clips:
            try:
                cap_ais.AddClipPlane(clip)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("cap: AddClipPlane(other section) failed", exc_info=True)
        try:
            ctx.Display(cap_ais, AIS_Shaded, 0, False)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("cap AIS Display failed", exc_info=True)
            return None
        return cap_ais

    def _display_debug_edges_local(
        self,
        edges_local: Any,
        world_loc: Any | None,
        edge_color_q: Quantity_Color,
        n: tuple[float, float, float],
        cap_offset_eps: float,
        other_clips: list[Graphic3d_ClipPlane],
    ) -> AIS_Shape | None:
        """Display the raw T-frame section edges (red wireframe).

        Diagnostic overlay: the edges produced by
        ``BRepAlgoAPI_Section`` *before* the cap-build step. Toggled
        on by ``ROBOTICS_OLP_SECTION_DEBUG=1``. The edges live in
        the part's identity frame (cached alongside the cap), so
        we set the AIS location to ``world_loc * nudge`` to bring
        them into world coords.
        """
        ctx = self._viewport.context
        ais = AIS_Shape(edges_local)
        try:
            ais.SetColor(edge_color_q)
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            line_aspect = Prs3d_LineAspect(
                edge_color_q, Aspect_TOL_SOLID, 2.0,
            )
            drawer = ais.Attributes()
            drawer.SetWireAspect(line_aspect)
            drawer.SetSeenLineAspect(line_aspect)
            drawer.SetUnFreeBoundaryAspect(line_aspect)
            drawer.SetFreeBoundaryAspect(line_aspect)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("debug edges: line aspect set failed", exc_info=True)
        combined = self._combine_world_loc_with_nudge(
            world_loc, n, cap_offset_eps,
        )
        if combined is not None:
            try:
                ctx.SetLocation(ais, combined)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("debug edges: SetLocation failed", exc_info=True)
        for clip in other_clips:
            try:
                ais.AddClipPlane(clip)
            except (AttributeError, TypeError, RuntimeError):
                pass
        try:
            ctx.Display(ais, AIS_WireFrame, 0, False)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("debug edges: Display failed", exc_info=True)
            return None
        try:
            ctx.Deactivate(ais)
        except (AttributeError, TypeError, RuntimeError):
            pass
        return ais

    # ------------------------------------------------------------------
    # Cross-section geometry (BRepAlgoAPI_Section + hole classification)
    # ------------------------------------------------------------------

