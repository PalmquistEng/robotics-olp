"""
XCAF color extraction: face colors, shape default color, instance color.

All functions return plain RGBA tuples (float 0–1). No OCC types leak into domain.

Two color sources (both checked):
  1. XCAFDoc_ColorTool — label/sub-shape attributes (ColorSurf, ColorGen, ColorCurv)
  2. XCAFPrs::CollectStyleSettings — presentation styles from STEP STYLED_ITEM
     (fallback when ColorTool has no data; e.g. eDrawing-style files)

Known limitation — CONTEXT_DEPENDENT_OVER_RIDING_STYLED_ITEM:
  STEP files can carry assembly-level instance color overrides via
  CONTEXT_DEPENDENT_OVER_RIDING_STYLED_ITEM entities (AP214/AP242).  These
  override a part's definition color for a specific assembly occurrence
  (e.g. "this instance of the gearbox housing is green").  OCC's XCAF
  transfer silently drops them — none of GetColor, GetInstanceColor, or
  CollectStyleSettings return the overriding color.  Affected instances
  fall back to the definition-level color instead.

pythonocc 7.9 SWIG note: label-based GetColor must be called as a static/class
method (XCAFDoc_ColorTool.GetColor), not as an instance method on the color_tool.
Shape-based queries work as instance methods on color_tool.
"""

from __future__ import annotations

import logging

from OCC.Core.Quantity import Quantity_Color, Quantity_ColorRGBA, Quantity_TOC_sRGB
from OCC.Core.TDF import TDF_Label
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.XCAFDoc import XCAFDoc_ColorCurv, XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_ColorTool
from OCC.Core.XCAFPrs import XCAFPrs_IndexedDataMapOfShapeStyle, xcafprs

from robotics_olp.core_types import ColorRGBA

_log = logging.getLogger(__name__)


def _rgba_from_quantity(c: Quantity_ColorRGBA) -> ColorRGBA:
    """Convert OCC Quantity_ColorRGBA to plain RGBA tuple (sRGB for display).

    OCCT stores colors in linear RGB; STEP/IGES typically use sRGB. Use
    Values(Quantity_TOC_sRGB) to get display-ready sRGB regardless of internal format.
    """
    rgb = c.GetRGB()
    r, g, b = rgb.Values(Quantity_TOC_sRGB)
    return (r, g, b, c.Alpha())


def get_face_colors(
    shape: TopoDS_Shape,
    shape_label: TDF_Label,
    shape_tool: object,
    color_tool: object,
) -> list[ColorRGBA | None]:
    """
    Extract per-face surface colors from XCAF.

    Uses two sources (both checked):
      1. XCAFDoc_ColorTool via FindSubShape + GetColor (label attributes)
      2. XCAFPrs::CollectStyleSettings (presentation styles from STEP STYLED_ITEM)
         — fallback when ColorTool has no data; required for some STEP files
         that eDrawing and similar tools read correctly.

    Explores faces in TopAbs_FACE order (matching extract_brep / tessellate).
    Returns list aligned with BRepModel.faces.
    """
    # Source 1: XCAFDoc_ColorTool via sub-shape labels
    colors: list[ColorRGBA | None] = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = topods.Face(exp.Current())
        face_color = _get_subshape_color(face, shape_label, shape_tool)
        colors.append(face_color)
        exp.Next()

    # Source 2: XCAFPrs::CollectStyleSettings (STEP STYLED_ITEM presentation styles).
    # Merge: ColorTool wins where it has data; style map fills in None gaps.
    # This handles files where colors live in both label attributes AND
    # solid-level STYLED_ITEMs (e.g. SolidWorks STEP exports).
    n_missing = sum(1 for c in colors if c is None)
    if n_missing > 0:
        style_colors = _get_face_colors_from_style_map(shape, shape_label)
        if style_colors:
            for i, sc in enumerate(style_colors):
                if colors[i] is None and sc is not None:
                    colors[i] = sc

    return colors


def _get_face_colors_from_style_map(
    shape: TopoDS_Shape,
    shape_label: TDF_Label,
) -> list[ColorRGBA | None] | None:
    """
    Extract face colors from XCAFPrs::CollectStyleSettings.

    CollectStyleSettings reads presentation styles (STEP STYLED_ITEM) which
    carry solid-level and face-level colors. These may be the only color
    source, or may complement XCAFDoc_ColorTool (which only finds sub-shape
    label attributes). Returns None if no colors found.
    """
    settings = XCAFPrs_IndexedDataMapOfShapeStyle()
    try:
        xcafprs.CollectStyleSettings(shape_label, TopLoc_Location(), settings)
    except RuntimeError:
        return None

    if settings.Size() == 0:
        return None

    # Build face -> color map: for each styled shape, expand to faces
    face_to_color: dict[int, ColorRGBA] = {}
    for i in range(1, settings.Size() + 1):
        styled_shape = settings.FindKey(i)
        style = settings.FindFromIndex(i)
        if not style.IsSetColorSurf() and not style.IsSetColorCurv():
            continue
        if style.IsSetColorSurf():
            c = style.GetColorSurfRGBA()
        else:
            # GetColorCurv returns Quantity_Color (no RGBA variant available)
            c = Quantity_ColorRGBA(style.GetColorCurv(), 1.0)
        rgba = _rgba_from_quantity(c)

        exp = TopExp_Explorer(styled_shape, TopAbs_FACE)
        while exp.More():
            face = topods.Face(exp.Current())
            # Strip location for matching (map may have shapes with instance location)
            key = hash(face.Located(TopLoc_Location()))
            face_to_color[key] = rgba
            exp.Next()

    # Match our faces (TopExp order) to the map
    result: list[ColorRGBA | None] = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = topods.Face(exp.Current())
        key = hash(face.Located(TopLoc_Location()))
        result.append(face_to_color.get(key))
        exp.Next()

    return result if any(c is not None for c in result) else None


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
    # Prefer surface color for faces, then general, then curve (some STEP files use curve)
    for color_type in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen, XCAFDoc_ColorCurv):
        if XCAFDoc_ColorTool.GetColor(sub_label, color_type, c):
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
    for color_type in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen, XCAFDoc_ColorCurv):
        if color_tool.GetColor(shape, color_type, c):  # type: ignore[union-attr]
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

    for color_type in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen, XCAFDoc_ColorCurv):
        if XCAFDoc_ColorTool.GetColor(comp_label, color_type, c):
            return _rgba_from_quantity(c)

    return None
