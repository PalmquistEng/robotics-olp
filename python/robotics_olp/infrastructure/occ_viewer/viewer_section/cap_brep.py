"""Top-level BRep cap pipeline: ``_compute_section_geometry`` plus the smaller helpers it relies on (bbox cull, raw section-edges fallback, fuzzy-tolerance heuristic)."""

from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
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
    _occ_algo_parallel_best_effort,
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


class OccViewerSectionCapBRepMixin:
    """``_compute_section_geometry`` / ``_plane_crosses_shape_bbox`` / ``_section_edges_compound`` / ``_section_fuzzy_value``."""

    def _shape_bbox_extent(
        self, shape: Any,
    ) -> (
        tuple[
            float, float, float,
            float, float, float,
            float,
        ]
        | Literal["void"]
        | None
    ):
        """Return world-space AABB + diagonal, the sentinel ``"void"``
        string if empty, or ``None`` if the bbox could not be read.

        ``None`` mirrors the conservative failure paths of legacy
        :meth:`_plane_crosses_shape_bbox` (cannot build bbox — behave
        as if the plane could cut).

        Returned tuple format is ``(xmin..zmax as six floats, diag)``.
        """
        try:
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
        except ImportError:
            return None
        bb = Bnd_Box()
        try:
            brepbndlib.Add(shape, bb, True)
        except (TypeError, RuntimeError, AttributeError):
            return None
        try:
            if bb.IsVoid():
                return "void"
            xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
        except (RuntimeError, AttributeError):
            return None
        diag = (
            (xmax - xmin) ** 2
            + (ymax - ymin) ** 2
            + (zmax - zmin) ** 2
        ) ** 0.5
        return (xmin, ymin, zmin, xmax, ymax, zmax, diag)

    def _aabox_straddle_primary_section_plane(
        self,
        extent: (
            tuple[
                float, float, float,
                float, float, float,
                float,
            ]
            | Literal["void"]
            | None
        ),
        pln: gp_Pln,
    ) -> bool:
        """True if *pln* cuts into the shape's bbox (cheap half-space gate).

        ``extent`` comes from :meth:`_shape_bbox_extent`. Unknown
        (``None``) is treated optimistically ``True``.
        Void bbox or non-positive diagonal is ``False``.
        """
        if extent is None:
            return True
        if extent == "void":
            return False
        xmin, ymin, zmin, xmax, ymax, zmax, diag = extent
        if diag <= 0.0:
            return False
        try:
            n = pln.Axis().Direction()
            o = pln.Location()
            nx, ny, nz = n.X(), n.Y(), n.Z()
            ox, oy, oz = o.X(), o.Y(), o.Z()
            signed = [
                (cx - ox) * nx + (cy - oy) * ny + (cz - oz) * nz
                for cx in (xmin, xmax)
                for cy in (ymin, ymax)
                for cz in (zmin, zmax)
            ]
            cross_tol = max(1e-3, diag * 1e-5)
        except (RuntimeError, TypeError, AttributeError):
            return True
        return (min(signed) - cross_tol) * (
            max(signed) + cross_tol
        ) <= 0.0

    def _compute_section_geometry(
        self,
        shape: Any,
        pln_world: gp_Pln,
        loc: Any | None,
        stats: dict[str, int] | None = None,
    ) -> tuple[Any | None, Any | None]:
        """Return ``(cap_face_compound, edges_compound)`` for one part.

        Both shapes are returned in WORLD coordinates (we
        ``shape.Moved(loc)`` first), so the caller doesn't need to
        compose the part's location onto the result.

        Pipeline (preferred → fallback):

        1. Build a large planar face on *pln_world* covering the
           shape's bbox plus margin, then compute
           ``BRepAlgoAPI_Common(big_face, world_shape)``. The
           result is the planar cross-section *directly* — a
           ``TopoDS_Compound`` of faces with correct topology,
           correct orientation, and proper hole loops, all done
           by OCCT's boolean kernel. No wire stitching, no
           orientation guessing, no figure-8 pinches to detect.

           Tangent grazing of analytical surfaces (cut plane just
           brushing the side of a cylindrical bolt-hole boss),
           the case that defeated every iteration of the wire-
           stitching pipeline, is handled here as a normal corner
           case of the boolean op and produces a clean cap.

        2. If Common doesn't produce a usable result (degenerate
           solid, tangent-only intersection, OCCT's GTopoCore
           refusing the operation), we fall back to the original
           Section + connect-edges + classify pipeline. This
           keeps shapes that were already rendering correctly
           working, while letting Common take over for the
           pathological cases.

        The edges compound is computed independently via
        ``BRepAlgoAPI_Section`` so the debug-edges overlay
        (``ROBOTICS_OLP_SECTION_DEBUG=1``) still shows the raw
        intersection curves regardless of which pipeline produced
        the cap.
        """
        # Frame-independent: caller is expected to feed *shape* and
        # *pln_world* in the same coordinate system. The new pipeline
        # (see :meth:`_rebuild_cap_ais_for_section`) calls this with
        # the part's identity-frame shape and the section plane
        # transformed into that frame so identical TShapes can share
        # cached cap geometry. The previous in-function ``Moved(loc)``
        # step has been hoisted to the caller.
        if loc is not None:
            try:
                if not loc.IsIdentity():
                    shape = shape.Moved(loc)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("cap: shape.Moved(loc) failed", exc_info=True)

        extent = self._shape_bbox_extent(shape)
        if not self._aabox_straddle_primary_section_plane(extent, pln_world):
            if stats is not None:
                stats["skipped"] = stats.get("skipped", 0) + 1
            return None, None

        if _DEBUG_SECTION_EDGES:
            edges_compound = self._section_edges_compound(shape, pln_world)
        else:
            edges_compound = None

        cap_extent = extent if isinstance(extent, tuple) else None
        cap_compound = self._cap_via_common(
            shape,
            pln_world,
            bbox_extent=cap_extent,
        )
        if cap_compound is not None:
            return cap_compound, edges_compound

        if stats is not None:
            stats["common_failed"] = stats.get("common_failed", 0) + 1

        if edges_compound is None:
            edges_compound = self._section_edges_compound(shape, pln_world)
        if edges_compound is None:
            if stats is not None:
                stats["no_edges"] = stats.get("no_edges", 0) + 1
            return None, None

        wires = self._connect_edges_to_closed_wires(edges_compound, pln_world)
        if not wires:
            if stats is not None:
                stats["no_wires"] = stats.get("no_wires", 0) + 1
            return None, edges_compound

        cap_compound = self._build_cap_faces_with_holes(wires, pln_world)
        if cap_compound is None:
            if stats is not None:
                stats["no_face"] = stats.get("no_face", 0) + 1
        return cap_compound, edges_compound

    # ------------------------------------------------------------------
    # Local-frame helpers + per-TShape cap/hatch cache
    # ------------------------------------------------------------------


    def _plane_crosses_shape_bbox(
        self, shape: Any, pln: gp_Pln,
    ) -> bool:
        """Cheap reject: does *pln* actually cut into *shape*'s bbox?

        ``BRepAlgoAPI_Section`` is expensive enough that calling it on
        every part for every offset tick of a 1000-part assembly
        dominates the frame time even when most parts sit completely
        on one side of the plane. The bbox half-space test costs eight
        dot products and rejects 80–95% of parts on a typical cut.
        """
        return self._aabox_straddle_primary_section_plane(
            self._shape_bbox_extent(shape),
            pln,
        )

    def _section_edges_compound(
        self, shape: Any, pln: gp_Pln,
    ) -> Any | None:
        """Raw intersection edges between *shape* and *pln*.

        Wraps ``BRepAlgoAPI_Section`` with the settings that give the
        cleanest curve output for capping: PCurve-on-input-1 enabled
        (so wire stitching has 2D pcurves to work with) and
        approximation enabled (boundary-representation curves get
        approximated to BSplines — matters for analytical surfaces
        that the section produces as Geom_Line / Geom_Circle on
        input but Geom_BSpline on output).

        Returns a ``TopoDS_Compound`` of all the section edges, or
        ``None`` if the algorithm fails or produces no edges.
        """
        try:
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Section
            from OCC.Core.TopAbs import TopAbs_EDGE
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopoDS import TopoDS_Compound
        except ImportError:
            log.debug("cap: section imports failed", exc_info=True)
            return None
        try:
            sec = BRepAlgoAPI_Section(shape, pln, False)
            try:
                sec.ComputePCurveOn1(True)
            except (AttributeError, TypeError, RuntimeError):
                pass
            try:
                sec.Approximation(True)
            except (AttributeError, TypeError, RuntimeError):
                pass
            # Fuzzy value: scaled to the input shape's bbox diag.
            # OCCT's section algorithm has knife-edge behaviour
            # right at tangent grazing of analytical surfaces (cut
            # plane just brushing the lateral surface of a
            # cylindrical bolt-hole boss): the result is neither a
            # clean miss nor a clean cut, but a single tangent
            # line that stitches into the main outer perimeter as
            # a figure-8 pinch. Setting a fuzzy value of ~1e-6 of
            # the bbox diagonal nudges the algorithm to make a
            # decision either way and avoids the pathological
            # half-resolved curve.
            try:
                fuzzy = self._section_fuzzy_value(shape)
                if fuzzy > 0.0:
                    sec.SetFuzzyValue(fuzzy)
            except (AttributeError, TypeError, RuntimeError):
                pass
            _occ_algo_parallel_best_effort(sec)
            sec.Build()
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: BRepAlgoAPI_Section raised", exc_info=True)
            return None
        try:
            if not sec.IsDone():
                return None
            sec_shape = sec.Shape()
        except (AttributeError, RuntimeError, TypeError):
            return None

        builder = BRep_Builder()
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)
        exp = TopExp_Explorer(sec_shape, TopAbs_EDGE)
        n_edges = 0
        while exp.More():
            try:
                builder.Add(compound, exp.Current())
                n_edges += 1
            except (RuntimeError, TypeError, AttributeError):
                pass
            exp.Next()
        if n_edges == 0:
            return None
        return compound

    def _section_fuzzy_value(self, shape: Any) -> float:
        """Scene-scaled fuzzy value for ``BRepAlgoAPI_Section`` / ``Common``.

        Returns ~ ``bbox_diag * 1e-4``, clamped to ``[1e-4, 0.1]``.
        Tight enough that real intersection geometry is unaffected
        (≈0.01 mm on a 100 mm part), large enough to absorb the
        tangent-grazing pathology that causes the boolean kernel to
        silently drop fragments which just barely intersect the
        cut plane:

        - worm-thread tooth tips at the entry / exit of the cut,
        - gear outer-edge slivers when the cut plane sits close to
          the rim,
        - any thin sliver of a helical / curved surface that meets
          the cut plane along a near-tangent.

        Iterated upward through ``1e-6`` → ``1e-5`` → ``1e-4`` as
        successively-smaller fragments emerged on user-supplied
        models. The upper clamp at ``0.1`` keeps fuzzy from running
        away on extremely large assemblies (>1 km bbox) where it
        would start merging real features.
        """
        try:
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
        except ImportError:
            return 1e-4
        bb = Bnd_Box()
        try:
            brepbndlib.Add(shape, bb, True)
            if bb.IsVoid():
                return 1e-4
            xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
        except (RuntimeError, TypeError, AttributeError):
            return 1e-4
        diag = (
            (xmax - xmin) ** 2
            + (ymax - ymin) ** 2
            + (zmax - zmin) ** 2
        ) ** 0.5
        return max(1e-4, min(0.1, diag * 1e-4))

