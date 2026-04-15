"""Wire-cross vertex markers: part-local geometry, same AIS location as the body.

World arm length is updated from the camera in ``OccViewer.refresh_vertex_marker_scale``;
``Graphic3d_TMF_ZoomPers`` is not used (offset/parallax with ``AIS_Shape`` + ``SetLocation``).
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)

from OCC.Core.AIS import AIS_Shape, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_SOLID
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCC.Core.Prs3d import Prs3d_LineAspect
from OCC.Core.Quantity import Quantity_Color
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.gp import gp_Pnt, gp_Vec

# Fallback when view/camera is not ready (mm).
_DEFAULT_CROSS_HALF_ARM_MM = 25.0


def _compound_axis_cross_at(center: gp_Pnt, half_arm: float) -> TopoDS_Compound:
    """Three axis-aligned segments through *center* in the shape's local frame."""
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    arms = (
        gp_Vec(half_arm, 0.0, 0.0),
        gp_Vec(0.0, half_arm, 0.0),
        gp_Vec(0.0, 0.0, half_arm),
    )
    for vec in arms:
        neg = gp_Vec(-vec.X(), -vec.Y(), -vec.Z())
        e = BRepBuilderAPI_MakeEdge(
            center.Translated(neg),
            center.Translated(vec),
        ).Edge()
        builder.Add(comp, e)
    return comp


def make_vertex_cross_ais(
    part_local_center: gp_Pnt,
    color: Quantity_Color,
    line_width: float,
    *,
    half_arm_mm: float = _DEFAULT_CROSS_HALF_ARM_MM,
) -> AIS_Shape:
    """Wire ``AIS_Shape`` cross in part-local space; use ``ctx.SetLocation`` with the body AIS."""
    shape = _compound_axis_cross_at(part_local_center, half_arm_mm)
    ais = AIS_Shape(shape)
    try:
        ais.SetDisplayMode(AIS_WireFrame)
    except (TypeError, RuntimeError):
        pass
    try:
        ais.SetWidth(float(line_width))
    except (TypeError, RuntimeError):
        pass
    drawer = ais.Attributes()
    line = Prs3d_LineAspect(color, Aspect_TOL_SOLID, float(line_width))
    drawer.SetWireAspect(line)
    drawer.SetLineAspect(line)
    try:
        drawer.SetWireDraw(True)
    except (TypeError, RuntimeError):
        pass
    try:
        drawer.SetFaceBoundaryDraw(False)
    except (TypeError, RuntimeError):
        pass
    return ais


def replace_vertex_cross_shape(ais: AIS_Shape, part_local_center: gp_Pnt, half_arm_mm: float) -> None:
    """Update geometry in-place for camera-driven arm length (same part-local center)."""
    shape = _compound_axis_cross_at(part_local_center, half_arm_mm)
    try:
        ais.SetShape(shape)
    except (TypeError, RuntimeError, AttributeError):
        log.debug("AIS_Shape.SetShape unavailable; vertex cross scale not updated")


def apply_marker_presentation(ctx: Any, ais: AIS_Shape) -> None:
    """Raise to top Z-layer, wireframe display, clear any transform persistence."""
    try:
        ais.SetTransformPersistence(None)
    except (TypeError, RuntimeError):
        pass
    try:
        ctx.SetDisplayMode(ais, AIS_WireFrame, False)
    except (TypeError, RuntimeError, AttributeError):
        try:
            ais.SetDisplayMode(AIS_WireFrame)
        except (TypeError, RuntimeError):
            pass
    try:
        from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Top

        ctx.SetZLayer(ais, Graphic3d_ZLayerId_Top, False)
    except (ImportError, TypeError, RuntimeError, AttributeError):
        try:
            from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Topmost

            ctx.SetZLayer(ais, Graphic3d_ZLayerId_Topmost, False)
        except (ImportError, TypeError, RuntimeError, AttributeError):
            pass
    try:
        ctx.Redisplay(ais, False)
    except (TypeError, RuntimeError):
        pass
