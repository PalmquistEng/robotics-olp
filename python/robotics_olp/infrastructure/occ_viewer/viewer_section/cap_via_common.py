"""Primary cap construction via ``BRepAlgoAPI_Common`` with a wire-stitch fallback when Common refuses or returns degenerate output."""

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
    _occ_algo_parallel_best_effort,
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


class OccViewerSectionCapViaCommonMixin:
    """``_cap_via_common``."""

    def _cap_via_common(
        self,
        world_shape: Any,
        pln: gp_Pln,
        *,
        bbox_extent: (
            tuple[
                float, float, float,
                float, float, float,
                float,
            ]
            | None
        ) = None,
    ) -> Any | None:
        """Cap geometry via ``BRepAlgoAPI_Common(big_face, solid)``.

        Build a square planar face on *pln* large enough to cover
        *world_shape*'s bounding box (plus generous margin), then
        intersect it with *world_shape*. The result of Common
        between a 2D face and a 3D solid is, by OCCT's set-
        intersection definition, the part of the face that lies
        inside the solid — which is exactly the planar cross
        section we want for the cap.

        Returns a ``TopoDS_Compound`` containing every planar face
        in the result whose surface is parallel to *pln*. We
        filter on coplanarity because Common can occasionally
        emit zero-area edges or vertex degeneracies as separate
        sub-shapes; filtering keeps only the actual cap faces.

        Returns ``None`` if any step fails (bad bbox, degenerate
        face, boolean op refused) so the caller can fall back to
        the wire-stitching pipeline.

        When *bbox_extent* is passed (``xmin..zmax`` + ``diag`` from
        :meth:`_shape_bbox_extent`), the second ``BRepBndLib`` read of
        *world_shape* is skipped — same geometry as computing the box
        inside this method.
        """
        try:
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
            from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
            from OCC.Core.BRepBuilderAPI import (
                BRepBuilderAPI_MakeEdge,
                BRepBuilderAPI_MakeFace,
                BRepBuilderAPI_MakeWire,
            )
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
            from OCC.Core.GeomAbs import GeomAbs_Plane
            from OCC.Core.gp import gp_Pnt
            from OCC.Core.TopAbs import TopAbs_FACE
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopoDS import TopoDS_Compound, topods
        except ImportError:
            log.debug("cap: Common pipeline imports failed", exc_info=True)
            return None

        # Bbox of the world-transformed shape — used for sizing
        # the big planar face large enough that the cross section
        # is fully contained in it.
        if bbox_extent is not None:
            xmin, ymin, zmin, xmax, ymax, zmax, diag = bbox_extent
            if diag <= 0.0:
                return None
        else:
            bb = Bnd_Box()
            try:
                brepbndlib.Add(world_shape, bb, True)
                if bb.IsVoid():
                    return None
                xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
            except (RuntimeError, TypeError, AttributeError):
                return None
            diag = (
                (xmax - xmin) ** 2
                + (ymax - ymin) ** 2
                + (zmax - zmin) ** 2
            ) ** 0.5
            if diag <= 0.0:
                return None
        half_size = diag * 1.5

        ax3 = pln.Position()
        o = ax3.Location()
        xd = ax3.XDirection()
        yd = ax3.YDirection()
        ox, oy, oz = o.X(), o.Y(), o.Z()
        xx, xy, xz = xd.X(), xd.Y(), xd.Z()
        yx, yy, yz = yd.X(), yd.Y(), yd.Z()

        # Project the bbox center onto the plane so the big face
        # is centred on the cross section regardless of where the
        # plane's origin is in world space.
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        cz = 0.5 * (zmin + zmax)
        dcx = cx - ox
        dcy = cy - oy
        dcz = cz - oz
        nu = dcx * xx + dcy * xy + dcz * xz
        nv = dcx * yx + dcy * yy + dcz * yz
        fcx = ox + nu * xx + nv * yx
        fcy = oy + nu * xy + nv * yy
        fcz = oz + nu * xz + nv * yz

        def corner(s_u: float, s_v: float) -> Any:
            return gp_Pnt(
                fcx + s_u * half_size * xx + s_v * half_size * yx,
                fcy + s_u * half_size * xy + s_v * half_size * yy,
                fcz + s_u * half_size * xz + s_v * half_size * yz,
            )

        try:
            p1 = corner(-1.0, -1.0)
            p2 = corner(+1.0, -1.0)
            p3 = corner(+1.0, +1.0)
            p4 = corner(-1.0, +1.0)
            e1 = BRepBuilderAPI_MakeEdge(p1, p2).Edge()
            e2 = BRepBuilderAPI_MakeEdge(p2, p3).Edge()
            e3 = BRepBuilderAPI_MakeEdge(p3, p4).Edge()
            e4 = BRepBuilderAPI_MakeEdge(p4, p1).Edge()
            mw = BRepBuilderAPI_MakeWire(e1, e2, e3, e4)
            if not mw.IsDone():
                return None
            big_wire = mw.Wire()
            mf = BRepBuilderAPI_MakeFace(pln, big_wire, True)
            if not mf.IsDone():
                return None
            big_face = mf.Face()
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: big-face build failed", exc_info=True)
            return None

        try:
            cmn = BRepAlgoAPI_Common(big_face, world_shape)
            try:
                fuzzy = self._section_fuzzy_value(world_shape)
                if fuzzy > 0.0:
                    cmn.SetFuzzyValue(fuzzy)
            except (AttributeError, TypeError, RuntimeError):
                pass
            _occ_algo_parallel_best_effort(cmn)
            cmn.Build()
            if not cmn.IsDone():
                return None
            common_shape = cmn.Shape()
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: BRepAlgoAPI_Common raised", exc_info=True)
            return None

        # Collect every face emitted by Common. By construction —
        # ``Common(planar_face, solid)`` — the result can only
        # contain faces whose carrier is the cut plane (or a planar
        # fragment of it after fuzzification): there's no way Common
        # can synthesise an out-of-plane surface from inputs that
        # don't share one. So we deliberately drop the previous
        # ``GeomAbs_Plane`` / ``IsParallel`` gate, which was
        # silently rejecting fragments whose surface representation
        # came back as something other than a bare ``Geom_Plane``
        # (observed on complex helical worm gears: a handful of
        # tooth cross-sections were emitted with a B-spline-shaped
        # planar carrier and got filtered out, leaving just those
        # teeth un-filled).
        #
        # As a defensive sanity check we still sample a point on
        # each face and verify it sits within ``cap_plane_tol`` of
        # the cut plane — this picks off any pathological non-planar
        # residue without depending on the underlying surface kind.
        builder = BRep_Builder()
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)
        n_target = pln.Axis().Direction()
        nx, ny, nz = n_target.X(), n_target.Y(), n_target.Z()
        # Tolerance for the "is this face on the cut plane?" sample
        # check. Scaled to scene size so micro-features still pass
        # while a stray out-of-plane fragment would reject.
        cap_plane_tol = max(1e-4, diag * 1e-3)
        cap_count = 0
        try:
            exp = TopExp_Explorer(common_shape, TopAbs_FACE)
            while exp.More():
                try:
                    f = topods.Face(exp.Current())
                    on_plane = True
                    try:
                        adaptor = BRepAdaptor_Surface(f)
                        if adaptor.GetType() == GeomAbs_Plane:
                            face_pln = adaptor.Plane()
                            if not face_pln.Axis().Direction().IsParallel(
                                n_target, 1e-2,
                            ):
                                on_plane = False
                        else:
                            # Non-plane surface: fall back to a sample
                            # check on the parametric centre.
                            u_min, u_max, v_min, v_max = (
                                adaptor.FirstUParameter(),
                                adaptor.LastUParameter(),
                                adaptor.FirstVParameter(),
                                adaptor.LastVParameter(),
                            )
                            uc = 0.5 * (u_min + u_max)
                            vc = 0.5 * (v_min + v_max)
                            p = adaptor.Value(uc, vc)
                            signed = (
                                (p.X() - ox) * nx
                                + (p.Y() - oy) * ny
                                + (p.Z() - oz) * nz
                            )
                            if abs(signed) > cap_plane_tol:
                                on_plane = False
                    except (RuntimeError, TypeError, AttributeError):
                        # Surface kind couldn't be determined — keep
                        # the face anyway (Common's output is on the
                        # cut plane by construction; better to over-
                        # include than to silently drop a tooth).
                        on_plane = True
                    if on_plane:
                        builder.Add(compound, f)
                        cap_count += 1
                except (RuntimeError, TypeError, AttributeError):
                    pass
                exp.Next()
        except (RuntimeError, TypeError, AttributeError):
            return None
        if cap_count == 0:
            return None
        log.debug(
            "cap: Common pipeline produced %d planar face(s)",
            cap_count,
        )
        return compound

