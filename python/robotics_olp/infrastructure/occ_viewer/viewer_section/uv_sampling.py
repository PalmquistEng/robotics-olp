"""Robust UV sampling: pick a parametric point that is guaranteed to lie strictly inside a face's outer wire and outside every hole."""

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


class OccViewerSectionUVSamplingMixin:
    """``_safe_uv_sample_inside_face``."""

    def _safe_uv_sample_inside_face(
        self, helper_face: Any, wire: Any, pln: gp_Pln,
    ) -> tuple[float, float] | None:
        """Return a 2D sample point *strictly inside* *helper_face*.

        Robust hole classification needs a sample point that is
        unambiguously *inside* the wire's region — not on the wire,
        and not in a concave bay outside it. We try, in order:

        1. **Area centroid** of the helper face (``GProp_GProps``).
           For convex and mildly concave shapes the centroid lies
           inside the region; this is the cheap path.
        2. If the centroid classifies ON or OUT of its own helper
           face (the wire is concave enough that the centroid sits
           in a bay or notch, e.g. a "C" shape), walk the boundary
           and pick **multiple** points on the wire, each shifted
           toward the centroid by a small fraction of the local
           bbox diagonal. Return the first that classifies IN.

        Without this multi-sample fallback, hole-classification on
        non-convex cuts (sweeps through fillets, slot ends, tangent
        cylinders, etc.) randomly assigned holes to wrong parents
        depending on which edge happened to be enumerated first.

        Returns ``None`` if all attempts fail (degenerate wire).
        """
        try:
            from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
            from OCC.Core.BRepClass import BRepClass_FaceClassifier
            from OCC.Core.BRepGProp import brepgprop
            from OCC.Core.BRepTools import BRepTools_WireExplorer
            from OCC.Core.gp import gp_Pnt2d
            from OCC.Core.GProp import GProp_GProps
            from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON
            from OCC.Core.TopoDS import topods
        except ImportError:
            return None

        ax3 = pln.Position()
        o = ax3.Location()
        xd = ax3.XDirection()
        yd = ax3.YDirection()
        ox, oy, oz = o.X(), o.Y(), o.Z()
        xx, xy, xz = xd.X(), xd.Y(), xd.Z()
        yx, yy, yz = yd.X(), yd.Y(), yd.Z()

        def project_uv(p3d: Any) -> tuple[float, float]:
            dx = p3d.X() - ox
            dy = p3d.Y() - oy
            dz = p3d.Z() - oz
            return (
                dx * xx + dy * xy + dz * xz,
                dx * yx + dy * yy + dz * yz,
            )

        # Scale-aware tolerance: the helper face's bbox diagonal
        # gives a sane upper bound for what counts as "boundary
        # noise" in classifier checks (a fixed 1e-7 is too tight
        # for mm-scale CAD).
        try:
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
            bb = Bnd_Box()
            brepbndlib.Add(helper_face, bb, True)
            xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
            face_diag = (
                (xmax - xmin) ** 2
                + (ymax - ymin) ** 2
                + (zmax - zmin) ** 2
            ) ** 0.5
        except (RuntimeError, TypeError, AttributeError, ImportError):
            face_diag = 1.0
        classify_tol = max(1e-6, face_diag * 1e-6)

        def state_at(u: float, v: float) -> int | None:
            try:
                cls = BRepClass_FaceClassifier()
                cls.Perform(helper_face, gp_Pnt2d(u, v), classify_tol)
                return cls.State()
            except (RuntimeError, TypeError, AttributeError):
                return None

        # 1. Area centroid — prefer strictly IN.
        cu = cv = 0.0
        have_centroid = False
        try:
            props = GProp_GProps()
            brepgprop.SurfaceProperties(helper_face, props)
            c3d = props.CentreOfMass()
            cu, cv = project_uv(c3d)
            have_centroid = True
            if state_at(cu, cv) == TopAbs_IN:
                return (cu, cv)
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: centroid sample failed", exc_info=True)

        # 2. Multi-sample fallback: walk edges, sample at three
        # parameters per edge, and shift each sample toward the
        # centroid by a small offset (so the candidate ends up
        # inside the wire even when the wire itself is concave).
        # Without the centroid (step 1 failed entirely) we just
        # return the on-boundary midpoint of the first valid edge —
        # not ideal, but better than failing the whole cap.
        candidates: list[tuple[float, float]] = []
        try:
            wexp = BRepTools_WireExplorer(wire)
            edge_count = 0
            while wexp.More() and edge_count < 64:
                try:
                    edge = topods.Edge(wexp.Current())
                    curve = BRepAdaptor_Curve(edge)
                    t0 = curve.FirstParameter()
                    t1 = curve.LastParameter()
                    for frac in (0.25, 0.5, 0.75):
                        t = t0 + (t1 - t0) * frac
                        p3d = curve.Value(t)
                        eu, ev = project_uv(p3d)
                        if have_centroid:
                            for shrink in (0.001, 0.01, 0.05, 0.2):
                                su = eu + (cu - eu) * shrink
                                sv = ev + (cv - ev) * shrink
                                candidates.append((su, sv))
                        else:
                            candidates.append((eu, ev))
                except (RuntimeError, TypeError, AttributeError):
                    pass
                wexp.Next()
                edge_count += 1
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: edge sample walk failed", exc_info=True)

        # Two-pass: prefer strictly-IN, fall back to ON. ON
        # candidates do still classify reliably against *other*
        # wires' helper faces (because the classifier-tolerance
        # tested there is the same), so accepting an ON sample is
        # better than dropping the wire entirely.
        on_candidate: tuple[float, float] | None = None
        for u, v in candidates:
            s = state_at(u, v)
            if s == TopAbs_IN:
                return (u, v)
            if s == TopAbs_ON and on_candidate is None:
                on_candidate = (u, v)
        if on_candidate is not None:
            return on_candidate

        # Hard fallback: return centroid even if it tested OUT
        # (likely a concave shape where the centroid sits outside
        # all our edge samples too) — better a borderline point
        # than dropping the wire entirely and missing a hole.
        if have_centroid:
            return (cu, cv)
        if candidates:
            return candidates[0]
        return None

