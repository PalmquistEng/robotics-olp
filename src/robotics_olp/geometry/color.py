"""
XCAF color extraction: face colors, shape default color, instance color.

All functions return plain RGBA tuples (float 0–1). No OCC types leak into domain.

pythonocc 7.9 SWIG note: label-based GetColor must be called as a static/class
method (XCAFDoc_ColorTool.GetColor), not as an instance method on the color_tool.
Shape-based queries work as instance methods on color_tool.
"""

from __future__ import annotations

import logging

from OCC.Core.Quantity import Quantity_ColorRGBA
from OCC.Core.TDF import TDF_Label
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_ColorTool

from robotics_olp.core_types import ColorRGBA

_log = logging.getLogger(__name__)


def _rgba_from_quantity(c: Quantity_ColorRGBA) -> ColorRGBA:
    """Convert OCC Quantity_ColorRGBA to plain RGBA tuple."""
    rgb = c.GetRGB()
    return rgb.Red(), rgb.Green(), rgb.Blue(), c.Alpha()


def get_face_colors(
    shape: TopoDS_Shape,
    shape_label: TDF_Label,
    shape_tool: object,
    color_tool: object,
) -> list[ColorRGBA | None]:
    """
    Extract per-face surface colors from XCAF.

    Explores faces in TopAbs_FACE order (matching extract_brep / tessellate).
    For each face, resolves its sub-shape label via FindSubShape, then queries
    color using the static XCAFDoc_ColorTool.GetColor method.

    Returns list aligned with BRepModel.faces:
      - ColorRGBA tuple if face has explicit surface color
      - None if face has no color (caller falls back to part default)
    """
    colors: list[ColorRGBA | None] = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)

    while exp.More():
        face = topods.Face(exp.Current())
        face_color = _get_subshape_color(face, shape_label, shape_tool)
        colors.append(face_color)
        exp.Next()

    return colors


def _get_subshape_color(
    sub_shape: TopoDS_Shape,
    parent_label: TDF_Label,
    shape_tool: object,
) -> ColorRGBA | None:
    """Try to resolve a color for a sub-shape (face) within a parent label."""
    sub_label = TDF_Label()
    found = shape_tool.FindSubShape(parent_label, sub_shape, sub_label)  # type: ignore[union-attr]
    if not found:
        return None

    c = Quantity_ColorRGBA()

    # Static call: XCAFDoc_ColorTool.GetColor(label, type, rgba)
    # Prefer surface color for faces
    if XCAFDoc_ColorTool.GetColor(sub_label, XCAFDoc_ColorSurf, c):
        return _rgba_from_quantity(c)

    # Fallback to general color on face label
    if XCAFDoc_ColorTool.GetColor(sub_label, XCAFDoc_ColorGen, c):
        return _rgba_from_quantity(c)

    return None


def get_shape_default_color(
    shape: TopoDS_Shape,
    color_tool: object,
) -> ColorRGBA | None:
    """
    Extract the default color for a shape (part-level).

    Uses shape-based GetColor (instance method) which works in pythonocc 7.9.
    Checks XCAFDoc_ColorSurf first (most common in STEP), then XCAFDoc_ColorGen.
    """
    c = Quantity_ColorRGBA()

    # Instance method: color_tool.GetColor(shape, type, rgba)
    if color_tool.GetColor(shape, XCAFDoc_ColorSurf, c):  # type: ignore[union-attr]
        return _rgba_from_quantity(c)

    if color_tool.GetColor(shape, XCAFDoc_ColorGen, c):  # type: ignore[union-attr]
        return _rgba_from_quantity(c)

    return None


def get_instance_color(
    comp_label: TDF_Label,
) -> ColorRGBA | None:
    """
    Extract a true per-instance color override from a component label.

    Only returns a color if the component label itself carries an explicit
    color attribute. GetInstanceColor() is *not* used because it returns
    the inherited prototype color, which is NOT a genuine override.

    Uses the static XCAFDoc_ColorTool.GetColor(label, type, color) method
    (pythonocc 7.9 SWIG requires the static form for label-based queries).
    """
    c = Quantity_ColorRGBA()

    if XCAFDoc_ColorTool.GetColor(comp_label, XCAFDoc_ColorSurf, c):
        return _rgba_from_quantity(c)

    if XCAFDoc_ColorTool.GetColor(comp_label, XCAFDoc_ColorGen, c):
        return _rgba_from_quantity(c)

    return None
