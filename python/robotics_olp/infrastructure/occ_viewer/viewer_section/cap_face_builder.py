"""Build watertight cap faces with hole-aware nesting from a set of closed wires."""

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


class OccViewerSectionCapFaceBuilderMixin:
    """``_build_cap_faces_with_holes``."""

    def _build_cap_faces_with_holes(
        self, wires: list[Any], pln: gp_Pln,
    ) -> Any | None:
        """Build a compound of cap faces with proper hole topology.

        Pipeline (after upstream healing in
        :meth:`_connect_edges_to_closed_wires`):

        1. For each wire build a *helper* planar face on *pln*
           (``BRepBuilderAPI_MakeFace``). Wires whose helper face
           fails or whose area is sub-pixel are dropped.
        2. For each helper face find a *guaranteed-interior* 2D
           sample point via :meth:`_safe_uv_sample_inside_face` —
           area centroid first, with a multi-sample fallback that
           shifts edge mid-points towards the centroid and validates
           with ``BRepClass_FaceClassifier``. This is the bit that
           was fragile before: a midpoint lying *on* the wire
           classifies as ON for some other helpers and IN for
           others, randomly, depending on tolerance.
        3. Sort helpers by area DESC. The natural rule
           "largest = outer, smaller inside = holes" then becomes a
           simple sweep: for each wire i, its parent is the *latest*
           predecessor (smallest still-larger wire) whose helper
           face contains i's sample point.
        4. Containment-tree depth: even = outer, odd = hole, etc.
        5. For each outer wire build the final face with that wire
           as boundary and every direct child wire reversed and
           added as a hole — the standard OCCT idiom for faces with
           holes.
        """
        try:
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.BRepClass import BRepClass_FaceClassifier
            from OCC.Core.BRepGProp import brepgprop
            from OCC.Core.gp import gp_Pnt2d
            from OCC.Core.GProp import GProp_GProps
            from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_OUT
            from OCC.Core.TopoDS import TopoDS_Compound, topods
        except ImportError:
            log.debug("cap: face-build imports failed", exc_info=True)
            return None

        # 1+2. Per-wire helper info: (wire, helper_face, sample_uv, area).
        # Each wire is first re-oriented to CCW in plane UV before
        # we build the helper face. Without this step, OCCT's
        # section + ``ConnectEdgesToWires`` returns wires with an
        # arbitrary winding direction (driven by edge stitching
        # order, not topology), and ``BRepBuilderAPI_MakeFace``
        # *honors* that orientation: a CW outer wire produces a
        # face whose ``TopAbs_IN`` region is the *exterior* of the
        # wire. Every subsequent classifier check against that
        # broken helper returns the wrong answer, which is what
        # caused the center-hole-filled / inverted-fill / missing-
        # wedge symptoms — the containment graph itself was wrong.
        #
        # Even with the shoelace-orientation logic, pathological
        # wires (degenerate slivers, tangent-only intersections,
        # self-touching loops on numerical noise) can leak through
        # with an inverted helper face. We validate each helper by
        # classifying its own centroid against itself: a correctly
        # oriented planar face must contain its own centroid (or
        # at least classify it ON, never OUT). If the centroid
        # falls OUT, the wire orientation is wrong; we flip and
        # rebuild. This is the per-wire safety net for the
        # "majority of slices look good but one is reversed" case.
        helpers: list[tuple[Any, Any, tuple[float, float], float]] = []
        for raw_w in wires:
            w = self._orient_wire_ccw_on_plane(raw_w, pln)
            helper_face: Any | None = None
            for attempt in range(2):
                try:
                    mk = BRepBuilderAPI_MakeFace(pln, w, True)
                    if not mk.IsDone():
                        break
                    helper_face = mk.Face()
                except (RuntimeError, TypeError, AttributeError):
                    helper_face = None
                    break
                try:
                    props = GProp_GProps()
                    brepgprop.SurfaceProperties(helper_face, props)
                    c3d = props.CentreOfMass()
                except (RuntimeError, TypeError, AttributeError):
                    break
                ax3 = pln.Position()
                origin = ax3.Location()
                xdir = ax3.XDirection()
                ydir = ax3.YDirection()
                dx = c3d.X() - origin.X()
                dy = c3d.Y() - origin.Y()
                dz = c3d.Z() - origin.Z()
                cu = (
                    dx * xdir.X() + dy * xdir.Y() + dz * xdir.Z()
                )
                cv = (
                    dx * ydir.X() + dy * ydir.Y() + dz * ydir.Z()
                )
                try:
                    cls = BRepClass_FaceClassifier()
                    cls.Perform(helper_face, gp_Pnt2d(cu, cv), 1e-6)
                    state = cls.State()
                except (RuntimeError, TypeError, AttributeError):
                    state = None
                if state != TopAbs_OUT:
                    break
                if attempt == 0:
                    try:
                        w = topods.Wire(w.Reversed())
                    except (RuntimeError, TypeError, AttributeError):
                        helper_face = None
                        break
                    helper_face = None
                    continue
                helper_face = None
                log.debug(
                    "cap: helper face centroid OUT after "
                    "orientation flip — wire dropped",
                )
            if helper_face is None:
                continue
            try:
                props = GProp_GProps()
                brepgprop.SurfaceProperties(helper_face, props)
                area = abs(float(props.Mass()))
            except (RuntimeError, TypeError, AttributeError):
                area = 0.0
            if area < 1e-12:
                continue
            uv = self._safe_uv_sample_inside_face(helper_face, w, pln)
            if uv is None:
                continue
            helpers.append((w, helper_face, uv, area))

        if not helpers:
            return None

        # 3. Sort by area DESC; in this order, parent indices are
        # always strictly less than child indices, so the
        # "smallest-enclosing" search becomes a single pass over
        # earlier (larger) wires. By construction this also
        # *guarantees* the largest-area wire is treated as outer
        # (depth 0): index 0 has no predecessors to scan, so
        # ``parents[0]`` stays at -1 — even if a borderline ``ON``
        # classification would otherwise have made the largest cap
        # face vanish as a (non-existent) hole.
        helpers.sort(key=lambda h: h[3], reverse=True)
        n = len(helpers)

        # Classifier tolerance scaled to the model's UV span. OCCT's
        # ``BRepClass_FaceClassifier`` treats *tol* as a 2D distance
        # in plane parameters; for a planar face that's identical
        # to world units. A fixed 1e-7 was way too tight for
        # millimetre-scale CAD with typical sealing tolerances of
        # 1e-4 mm — concentric circles (center hole inside outer
        # ring) classified as ``ON`` instead of ``IN``, leaving
        # the inner wire orphaned and erroneously promoted to outer.
        us = [h[2][0] for h in helpers]
        vs = [h[2][1] for h in helpers]
        span = max(
            max(us) - min(us) if us else 0.0,
            max(vs) - min(vs) if vs else 0.0,
            1.0,
        )
        classify_tol = max(1e-6, span * 1e-6)

        # Pairwise containment with explicit IN/ON priority.
        #
        # ``IN`` wins outright — when both an IN match and an ON
        # match are found in the predecessor list, the IN one is
        # the real (non-degenerate) parent. ``ON`` is taken as a
        # *fallback*: a sample point sitting on the tolerance band
        # of a larger wire's edge (very common with concentric or
        # tangent loops) needs to be treated as enclosed, otherwise
        # the inner wire becomes orphaned (= filled outer face
        # where it should be a hole). We also gate parent area to
        # be strictly larger than child area by a tiny relative
        # margin so two near-coincident wires can't accidentally
        # claim each other as parent.
        parents: list[int] = [-1] * n
        for i in range(n):
            ui, vi = helpers[i][2]
            pnt = gp_Pnt2d(ui, vi)
            parent_in = -1
            parent_on = -1
            for j in range(i - 1, -1, -1):
                if helpers[j][3] <= helpers[i][3] * (1.0 + 1e-9):
                    continue
                try:
                    classifier = BRepClass_FaceClassifier()
                    classifier.Perform(helpers[j][1], pnt, classify_tol)
                    state = classifier.State()
                except (RuntimeError, TypeError, AttributeError):
                    continue
                if state == TopAbs_IN:
                    parent_in = j
                    break
                if state == TopAbs_ON and parent_on < 0:
                    parent_on = j
            parents[i] = parent_in if parent_in >= 0 else parent_on

        # 4. Depth in the containment tree.
        depth: list[int] = [0] * n
        for i in range(n):
            d = 0
            p = parents[i]
            visited = 0
            while p >= 0 and visited < n:
                d += 1
                p = parents[p]
                visited += 1
            depth[i] = d

        # 5. Build final faces.
        #
        # Pre-conditioning per wire:
        #   * heal on *pln* (BRepLib.BuildCurves3d + ShapeFix_Wire)
        #     to recover from any closure damage inflicted by
        #     upstream stitching;
        #   * re-orient to CCW in plane UV — healing can re-order
        #     edges and flip the winding, and we must restore the
        #     CCW invariant the helpers were built with so the
        #     final face's interior is on the correct side.
        #
        # Outer boundary: the (CCW) wire is passed straight to
        # ``BRepBuilderAPI_MakeFace``. Holes: we ``.Reversed()``
        # the (CCW) hole wire to CW — the standard OCCT idiom for
        # "this wire encloses an inner air pocket".
        builder = BRep_Builder()
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)
        built = 0
        for i in range(n):
            if depth[i] % 2 != 0:
                continue
            outer_wire = self._heal_wire_on_plane(helpers[i][0], pln)
            if outer_wire is None:
                outer_wire = helpers[i][0]
            outer_wire = self._orient_wire_ccw_on_plane(outer_wire, pln)
            try:
                mk = BRepBuilderAPI_MakeFace(pln, outer_wire, True)
            except (RuntimeError, TypeError, AttributeError):
                continue
            if not mk.IsDone():
                continue
            for j in range(n):
                if parents[j] != i:
                    continue
                hole_wire = self._heal_wire_on_plane(helpers[j][0], pln)
                if hole_wire is None:
                    hole_wire = helpers[j][0]
                hole_wire = self._orient_wire_ccw_on_plane(hole_wire, pln)
                # Hole wires must be CW (opposite orientation to
                # the outer boundary). After CCW-normalisation
                # ``Reversed()`` lands us at exactly that.
                try:
                    rev = topods.Wire(hole_wire.Reversed())
                    mk.Add(rev)
                except (RuntimeError, TypeError, AttributeError):
                    log.debug("cap: hole wire add failed", exc_info=True)
                    continue
            try:
                if not mk.IsDone():
                    continue
                builder.Add(compound, mk.Face())
                built += 1
            except (RuntimeError, TypeError, AttributeError):
                continue

        if built == 0:
            return None
        log.debug(
            "cap: built %d face(s) from %d wire(s) (%d hole(s))",
            built, n,
            sum(1 for d in depth if d % 2 != 0),
        )
        return compound

