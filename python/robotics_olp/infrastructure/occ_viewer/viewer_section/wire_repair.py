"""Wire-level repair after sectioning: pinch-split, edge-to-wire stitching, on-plane healing, and CCW orientation."""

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


class OccViewerSectionWireRepairMixin:
    """``_split_pinch_wire`` / ``_connect_edges_to_closed_wires`` / ``_heal_wire_on_plane`` / ``_orient_wire_ccw_on_plane``."""

    def _split_pinch_wire(self, wire: Any) -> list[Any]:
        """Split a self-touching (figure-8) wire at pinch vertices.

        Tangent grazing of an analytical surface (very common when
        a cut plane just brushes the lateral wall of a cylindrical
        bolt-hole boss or a fillet's tangent plane) produces section
        curves that connect to the surrounding outer-perimeter
        edges through a *single shared vertex* — not via a small
        edge of their own, so the length-filter step can't catch
        them. After ``ConnectEdgesToWires`` stitches everything,
        the result is a closed wire that visits the tangency
        vertex twice: a figure-8 pinch, topologically two
        separate loops glued at one point.

        ``BRepBuilderAPI_MakeFace`` either fails outright or builds
        a malformed face when handed a figure-8, dropping that
        whole region from the cap (the user's symptom: frame
        perimeter missing while X-strut cross-sections render
        fine).

        We walk the wire with ``BRepTools_WireExplorer``, snap each
        edge's start vertex to a tolerance grid, and look for
        repeated positions. Edges between two visits to the same
        position form a closed lobe; the rest of the walk forms
        another wire that we recurse into so even multi-pinch
        wires (more than one tangent) split correctly. Each lobe
        is rebuilt as its own ``TopoDS_Wire`` via
        ``BRepBuilderAPI_MakeWire``.

        Returns the original wire wrapped in a single-element list
        when no pinch is detected.
        """
        try:
            from OCC.Core.BRep import BRep_Tool
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeWire
            from OCC.Core.BRepTools import BRepTools_WireExplorer
            from OCC.Core.TopoDS import topods
        except ImportError:
            return [wire]

        edges: list[Any] = []
        starts: list[tuple[float, float, float]] = []
        try:
            wexp = BRepTools_WireExplorer(wire)
            count = 0
            while wexp.More() and count < 4096:
                try:
                    e = topods.Edge(wexp.Current())
                    v = wexp.CurrentVertex()
                    p = BRep_Tool.Pnt(v)
                    edges.append(e)
                    starts.append((p.X(), p.Y(), p.Z()))
                except (RuntimeError, TypeError, AttributeError):
                    pass
                wexp.Next()
                count += 1
        except (RuntimeError, TypeError, AttributeError):
            return [wire]

        if len(edges) < 2:
            return [wire]

        # Snap to a 1e-5 grid for tolerant vertex-position match.
        # ``ConnectEdgesToWires`` typically produces shared
        # ``TopoDS_Vertex`` instances at common points so the snap
        # is mostly a no-op, but the position-based fallback
        # catches the case where stitching tolerance let
        # geometrically coincident vertices remain distinct.
        snap_grid = 1e-5

        def snap(p: tuple[float, float, float]) -> tuple[int, int, int]:
            return (
                int(round(p[0] / snap_grid)),
                int(round(p[1] / snap_grid)),
                int(round(p[2] / snap_grid)),
            )

        def split_recursive(
            edge_list: list[Any],
            start_list: list[tuple[float, float, float]],
        ) -> list[list[Any]]:
            if len(edge_list) < 2:
                return [edge_list] if edge_list else []
            seen: dict[tuple[int, int, int], int] = {}
            for i, p in enumerate(start_list):
                sp = snap(p)
                if sp in seen:
                    j = seen[sp]
                    lobe = edge_list[j:i]
                    rest_edges = edge_list[:j] + edge_list[i:]
                    rest_starts = start_list[:j] + start_list[i:]
                    return [lobe] + split_recursive(
                        rest_edges, rest_starts,
                    )
                seen[sp] = i
            return [edge_list]

        lobes = split_recursive(edges, starts)

        if len(lobes) <= 1:
            return [wire]

        result: list[Any] = []
        for lobe_edges in lobes:
            if not lobe_edges:
                continue
            try:
                mk = BRepBuilderAPI_MakeWire()
                for e in lobe_edges:
                    mk.Add(e)
                if mk.IsDone():
                    result.append(topods.Wire(mk.Wire()))
            except (RuntimeError, TypeError, AttributeError):
                log.debug("cap: pinch-split MakeWire failed", exc_info=True)

        if not result:
            return [wire]
        log.info(
            "cap: split self-touching wire into %d lobe(s) (was %d edges)",
            len(result), len(edges),
        )
        return result

    def _connect_edges_to_closed_wires(
        self, edges_compound: Any, pln: gp_Pln,
    ) -> list[Any]:
        """Stitch a compound of edges into a list of closed, healed wires.

        Uses ``ShapeAnalysis_FreeBounds.ConnectEdgesToWires`` (the
        same algorithm OCCT's STEP / IGES importers use to turn loose
        edges into wires). We pass *non-shared* mode (False) so a
        topology with multiple disconnected loops on the cut plane
        comes out as multiple wires — exactly what we need to
        classify outer-vs-hole.

        Each candidate wire is then *healed* on *pln* via
        :meth:`_heal_wire_on_plane` (BRepLib.BuildCurves3d +
        ShapeFix_Wire) so small tolerance-induced gaps don't cause
        ``Closed()`` to lie or ``BRepBuilderAPI_MakeFace`` to fail
        silently down the line. Wires that still come back open after
        healing are dropped — a non-closed boundary on the cut plane
        indicates either a sliver from analytical-surface
        intersection noise or a non-manifold input shape, neither of
        which can be turned into a meaningful cap face anyway.
        """
        try:
            from OCC.Core.ShapeAnalysis import ShapeAnalysis_FreeBounds
            from OCC.Core.TopAbs import TopAbs_EDGE
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopoDS import topods
            from OCC.Core.TopTools import TopTools_HSequenceOfShape
        except ImportError:
            log.debug("cap: wire-stitch imports failed", exc_info=True)
            return []

        edges_seq = TopTools_HSequenceOfShape()
        exp = TopExp_Explorer(edges_compound, TopAbs_EDGE)
        while exp.More():
            try:
                edges_seq.Append(exp.Current())
            except (RuntimeError, TypeError):
                pass
            exp.Next()
        wires_seq = TopTools_HSequenceOfShape()
        try:
            ShapeAnalysis_FreeBounds.ConnectEdgesToWires(
                edges_seq, 1e-6, False, wires_seq,
            )
        except (RuntimeError, TypeError, AttributeError):
            try:
                wires_seq = ShapeAnalysis_FreeBounds.ConnectEdgesToWires(
                    edges_seq, 1e-6, False,
                )
            except (RuntimeError, TypeError, AttributeError):
                log.debug("cap: ConnectEdgesToWires failed", exc_info=True)
                return []
        try:
            wires_len = wires_seq.Length()
        except (AttributeError, RuntimeError, TypeError):
            return []
        wires: list[Any] = []
        for i in range(1, wires_len + 1):
            try:
                w = topods.Wire(wires_seq.Value(i))
            except (RuntimeError, TypeError, AttributeError):
                continue
            # Split before healing: a figure-8 wire has its
            # tangent-grazing pinch already in place from the
            # stitch step, and ``ShapeFix_Wire`` will happily
            # "heal" the figure-8 by force-closing it as a single
            # malformed loop. Splitting first gives healing two
            # clean lobes to operate on.
            for sub in self._split_pinch_wire(w):
                healed = self._heal_wire_on_plane(sub, pln)
                if healed is None:
                    continue
                try:
                    is_closed = bool(healed.Closed())
                except (AttributeError, TypeError, RuntimeError):
                    is_closed = True
                if not is_closed:
                    continue
                wires.append(healed)
        return wires

    def _heal_wire_on_plane(
        self, wire: Any, pln: gp_Pln,
    ) -> Any | None:
        """Heal *wire* on *pln*: rebuild 3D curves + close tolerance gaps.

        OCCT section + connect-edges-to-wires can leave wires that
        *look* closed but have:

        * missing 3D curves on edges that only carry pcurves (the
          section algorithm sometimes produces these);
        * vertex pairs that share a point in space but are different
          ``TopoDS_Vertex`` instances (so ``Closed()`` returns False);
        * edges in the wrong order around the loop (leftover from
          stitching disconnected fragments).

        ``BRepLib.BuildCurves3d`` regenerates any missing 3D curves
        from pcurves, and ``ShapeFix_Wire`` (with the cut plane as
        the reference face) re-orders, re-connects, and force-closes
        the wire. After healing, ``BRepBuilderAPI_MakeFace`` succeeds
        on wires that previously returned ``IsDone() == False``,
        which was the symptom of "section produced edges, no cap
        face appears" the user was seeing.

        Returns the healed ``TopoDS_Wire`` or ``None`` on hard
        failure (the original wire is returned if healing partially
        fails, which is usually still good enough to face).
        """
        try:
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
            from OCC.Core.BRepLib import breplib
            from OCC.Core.ShapeFix import ShapeFix_Wire
            from OCC.Core.TopoDS import topods
        except ImportError:
            return wire
        try:
            breplib.BuildCurves3d(wire)
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: BuildCurves3d failed", exc_info=True)
        ref_face = None
        try:
            mk = BRepBuilderAPI_MakeFace(pln)
            if mk.IsDone():
                ref_face = mk.Face()
        except (RuntimeError, TypeError, AttributeError):
            ref_face = None
        try:
            fixer = ShapeFix_Wire()
            fixer.Load(wire)
            if ref_face is not None:
                fixer.SetFace(ref_face)
            try:
                fixer.SetPrecision(1e-6)
                fixer.SetMaxTolerance(1e-3)
            except (AttributeError, TypeError, RuntimeError):
                pass
            try:
                fixer.FixReorder()
                fixer.FixConnected()
                fixer.FixClosed()
            except (AttributeError, TypeError, RuntimeError):
                fixer.Perform()
            healed = fixer.Wire()
            if healed is None:
                return wire
            return topods.Wire(healed)
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: ShapeFix_Wire failed", exc_info=True)
            return wire


    def _orient_wire_ccw_on_plane(
        self, wire: Any, pln: gp_Pln,
    ) -> Any:
        """Return *wire* re-oriented so its UV-plane winding is CCW.

        OCCT's section + connect-edges-to-wires hands back wires
        with arbitrary winding (CW or CCW) determined by the edge
        stitching order, not by topology. ``BRepBuilderAPI_MakeFace``
        treats the wire orientation as authoritative: a CW outer
        wire builds a face whose ``TopAbs_IN`` region is the
        *exterior* of the wire. That single subtlety silently
        broke all the classifier-driven hole logic — the
        containment graph was being built from helper faces with
        their interior on the wrong side, causing inverted fills
        (cap covers air gaps instead of metal) and orphaned inner
        loops (center hole gets filled because outer wire's
        helper says "you're outside me").

        Implementation: walk the wire with
        ``BRepTools_WireExplorer``, sample 8 points per edge in the
        wire's *walking direction* (param order flipped on
        ``TopAbs_REVERSED`` edges so successive samples trace the
        boundary continuously — without this, reversed edges land
        the polyline on top of itself and the shoelace sum's sign
        flips for one slice in N), project each sample to the
        plane's 2D frame, and apply the shoelace formula. Positive
        signed area = CCW (left as-is); negative = CW (returned as
        ``wire.Reversed()``).
        """
        try:
            from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
            from OCC.Core.BRepTools import BRepTools_WireExplorer
            from OCC.Core.TopAbs import TopAbs_REVERSED
            from OCC.Core.TopoDS import topods
        except ImportError:
            return wire

        ax3 = pln.Position()
        o = ax3.Location()
        xd = ax3.XDirection()
        yd = ax3.YDirection()
        ox, oy, oz = o.X(), o.Y(), o.Z()
        xx, xy, xz = xd.X(), xd.Y(), xd.Z()
        yx, yy, yz = yd.X(), yd.Y(), yd.Z()

        pts: list[tuple[float, float]] = []
        try:
            wexp = BRepTools_WireExplorer(wire)
            edge_count = 0
            while wexp.More() and edge_count < 256:
                try:
                    edge = topods.Edge(wexp.Current())
                    curve = BRepAdaptor_Curve(edge)
                    t0 = curve.FirstParameter()
                    t1 = curve.LastParameter()
                    try:
                        ori = wexp.Orientation()
                    except (AttributeError, TypeError, RuntimeError):
                        ori = None
                    if ori == TopAbs_REVERSED:
                        # Walk this edge backwards so successive
                        # polyline points stay continuous. Without
                        # this, an edge that the wire traverses
                        # tail-to-head still gets sampled head-to-
                        # tail by ``BRepAdaptor_Curve.Value(t)``,
                        # injecting a fold in the polyline that
                        # randomly inverts the shoelace area sign.
                        t_lo, t_hi = t1, t0
                    else:
                        t_lo, t_hi = t0, t1
                    for k in range(8):
                        t = t_lo + (t_hi - t_lo) * (k / 8.0)
                        p3d = curve.Value(t)
                        dx = p3d.X() - ox
                        dy = p3d.Y() - oy
                        dz = p3d.Z() - oz
                        u = dx * xx + dy * xy + dz * xz
                        v = dx * yx + dy * yy + dz * yz
                        pts.append((u, v))
                except (RuntimeError, TypeError, AttributeError):
                    pass
                wexp.Next()
                edge_count += 1
        except (RuntimeError, TypeError, AttributeError):
            return wire

        if len(pts) < 3:
            return wire

        signed_area = 0.0
        m = len(pts)
        for i in range(m):
            u0, v0 = pts[i]
            u1, v1 = pts[(i + 1) % m]
            signed_area += u0 * v1 - u1 * v0
        if signed_area >= 0.0:
            return wire
        try:
            return topods.Wire(wire.Reversed())
        except (RuntimeError, TypeError, AttributeError):
            return wire

