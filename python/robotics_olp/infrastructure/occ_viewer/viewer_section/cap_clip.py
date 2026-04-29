"""Trim a freshly-computed cap so it matches the half-space kept by every *other* enabled section."""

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


class OccViewerSectionCapClipMixin:
    """``_clip_cap_by_other_planes_local``."""

    def _clip_cap_by_other_planes_local(
        self, cap_local: Any, others_local: tuple[gp_Pln, ...],
    ) -> Any | None:
        """Trim *cap_local* topology against every other section's kept half-space.

        Each ``gp_Pln`` in *others_local* defines a half-space we keep
        on the *axis-direction* side (matching the convention of
        :meth:`_effective_pln`). For each plane we

        1. build a finite tool face on the plane, sized to span the
           current cap's bounding box so the splitter actually cuts
           across,
        2. run         ``BRepAlgoAPI_Splitter(cap, [tool_face])`` to split
        the cap along the line where this plane intersects the
        cap plane (real BRep edges that picks and measurements
        can then snap to),
        3. keep only fragments whose face centroid lies on the
           kept side of the plane (signed distance ≥ -ε along the
           plane's axis direction).

        Before step 1, an axis-aligned bounding-box corner test
        (same signed-distance convention and ε as step 3) skips
        ``Splitter`` when the clip can only be a no-op or when it
        would historically have kept no fragments.

        Splitter + centroid classify is preferred to
        ``Common(cap, MakeHalfSpace(...).Solid())`` because the
        face-vs-solid Boolean is dimension-mixed and silently
        fails on some OCCT builds — the resulting cap simply
        comes back empty even when the planes clearly cross.

        Returns ``None`` if every fragment is on a removed side
        (cap entirely outside the kept volume) and the original
        ``cap_local`` if there's nothing to clip against.
        """
        if cap_local is None or not others_local:
            return cap_local
        try:
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Splitter
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
            from OCC.Core.BRepBndLib import brepbndlib
            from OCC.Core.BRepGProp import brepgprop
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.GProp import GProp_GProps
            from OCC.Core.TopAbs import TopAbs_FACE
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopoDS import TopoDS_Compound, topods
            from OCC.Core.TopTools import TopTools_ListOfShape
        except ImportError:
            log.debug(
                "cap: multi-section split imports unavailable",
                exc_info=True,
            )
            return cap_local
        try:
            from OCC.Core.gp import gp_Pln as _GpPln, gp_Pnt as _GpPnt
        except ImportError:
            _GpPln = None
            _GpPnt = None
        current = cap_local
        for pln in others_local:
            try:
                axis = pln.Axis()
                kept_dir = axis.Direction()
                origin = axis.Location()
                nx, ny, nz = kept_dir.X(), kept_dir.Y(), kept_dir.Z()
                ox, oy, oz = origin.X(), origin.Y(), origin.Z()
                bb = Bnd_Box()
                try:
                    brepbndlib.Add(current, bb, True)
                except (RuntimeError, TypeError, AttributeError):
                    pass
                if bb.IsVoid():
                    continue
                xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
                bb_diag = (
                    (xmax - xmin) ** 2
                    + (ymax - ymin) ** 2
                    + (zmax - zmin) ** 2
                ) ** 0.5
                cls_tol = max(1e-6, bb_diag * 1e-5)
                # Affine signed distance achieves min/max on an axis-
                # aligned bbox at its corners. Same *cls_tol* as the
                # centroid classify below — if every corner sits in the
                # kept closed half-space, ``BRepAlgoAPI_Splitter`` here
                # is necessarily a no-op; if every corner is strictly
                # beyond the clipped side, the historical path also
                # kept ``current`` untouched (Splitter produced no kept
                # fragments → ``continue``).
                corners_s = [
                    (cx - ox) * nx + (cy - oy) * ny + (cz - oz) * nz
                    for cx in (xmin, xmax)
                    for cy in (ymin, ymax)
                    for cz in (zmin, zmax)
                ]
                mn = min(corners_s)
                mx = max(corners_s)
                if mn >= -cls_tol or mx < -cls_tol:
                    continue
                # The plane's origin (in T-frame) can sit far from the
                # cap — for an instance placed metres away from the
                # assembly origin, ``world_loc.Inverted()`` puts the
                # plane origin metres from the cap's local frame. A
                # tool face sized only by ``bb_diag`` would never reach
                # the cap and the Splitter would silently no-op. We
                # build the tool *centred on the cap's bbox centre,
                # projected onto the plane*, so ``±bb_diag * 1.5`` in
                # UV is always enough to span the whole cap.
                cx0 = (xmin + xmax) * 0.5
                cy0 = (ymin + ymax) * 0.5
                cz0 = (zmin + zmax) * 0.5
                signed_center = (
                    (cx0 - ox) * nx + (cy0 - oy) * ny + (cz0 - oz) * nz
                )
                px = cx0 - signed_center * nx
                py = cy0 - signed_center * ny
                pz = cz0 - signed_center * nz
                if _GpPln is not None and _GpPnt is not None:
                    try:
                        tool_pln = _GpPln(_GpPnt(px, py, pz), kept_dir)
                    except (RuntimeError, TypeError, AttributeError):
                        tool_pln = pln
                else:
                    tool_pln = pln
                half = max(1.0, bb_diag * 1.5)
                tool_face = BRepBuilderAPI_MakeFace(
                    tool_pln, -half, +half, -half, +half,
                ).Face()
                sp = BRepAlgoAPI_Splitter()
                args = TopTools_ListOfShape()
                args.Append(current)
                sp.SetArguments(args)
                tools = TopTools_ListOfShape()
                tools.Append(tool_face)
                sp.SetTools(tools)
                _occ_algo_parallel_best_effort(sp)
                sp.Build()
                if not sp.IsDone():
                    log.debug("cap: Splitter IsDone=False")
                    continue
                split_shape = sp.Shape()
                if split_shape is None:
                    continue
                # Centroid-classify each face fragment. Tolerance
                # scales with cap size: at large extents float precision
                # drift is on the order of ``bb_diag * 1e-7`` and tiny
                # graze fragments can land on the wrong side by tens of
                # microns; ``bb_diag * 1e-5`` (≈ 1 µm on a 100 mm cap,
                # 10 µm on a 1 m cap) is comfortably below any visible
                # error yet wide enough to keep grazing fragments.
                builder = BRep_Builder()
                kept_compound = TopoDS_Compound()
                builder.MakeCompound(kept_compound)
                kept_count = 0
                exp = TopExp_Explorer(split_shape, TopAbs_FACE)
                while exp.More():
                    try:
                        f = topods.Face(exp.Current())
                        props = GProp_GProps()
                        brepgprop.SurfaceProperties(f, props)
                        c = props.CentreOfMass()
                        signed = (
                            (c.X() - ox) * nx
                            + (c.Y() - oy) * ny
                            + (c.Z() - oz) * nz
                        )
                        if signed >= -cls_tol:
                            builder.Add(kept_compound, f)
                            kept_count += 1
                    except (RuntimeError, TypeError, AttributeError):
                        log.debug(
                            "cap: split-fragment classify failed",
                            exc_info=True,
                        )
                    exp.Next()
                if kept_count == 0:
                    # Either the cap is genuinely entirely on the cut
                    # side of this plane, or classification failed for
                    # every fragment. We can't tell the two apart from
                    # here, so we keep the un-trimmed cap and let the
                    # AIS-level GPU clip plane (attached in
                    # :meth:`_display_cap_local`) take care of the
                    # visual trim. Worst case: a cap that should be
                    # entirely invisible stays measurable but is
                    # visually clipped — strictly better than a
                    # missing cap face on the kept side.
                    log.debug(
                        "cap: split rejected all fragments — falling "
                        "back to GPU-clipped cap",
                    )
                    continue
                current = kept_compound
            except (TypeError, RuntimeError, AttributeError) as exc:
                log.debug("cap: split-by-other-plane failed", exc_info=exc)
                continue
        return current

