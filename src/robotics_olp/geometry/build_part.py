"""
Build PartDefinition from an OCC shape (geometry only; no assembly).

Pipeline: extract_brep -> tessellate -> (optionally) extract colors -> PartDefinition.
Shape must already be meshed (e.g. after BRepMesh_IncrementalMesh).

Two entry points:
  - build_part_from_occ_shape: no colors (backward-compat)
  - build_part_with_xcaf_colors: with XCAF color extraction
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from OCC.Core.TDF import TDF_Label
from OCC.Core.TopoDS import TopoDS_Shape

from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.model.visual import Color, VisualProperties
from robotics_olp.geometry.brep.extract import extract_brep
from robotics_olp.geometry.brep.tessellate import tessellate
from robotics_olp.geometry.color import get_face_colors, get_shape_default_color

if TYPE_CHECKING:
    from OCC.Core.XCAFDoc import XCAFDoc_ColorTool, XCAFDoc_ShapeTool

_FALLBACK_GREY: Color = (0.65, 0.65, 0.65, 1.0)


def build_part_from_occ_shape(shape: TopoDS_Shape) -> PartDefinition:
    """
    Build PartDefinition from a single OCC shape (no colors).

    Backward-compatible: mesh is in part-local coordinates; instance transforms
    belong on ComponentInstance in the app layer.
    """
    brep = extract_brep(shape)
    mesh = tessellate(shape, brep)
    return PartDefinition(brep=brep, mesh=mesh)


def build_part_with_xcaf_colors(
    shape: TopoDS_Shape,
    shape_label: TDF_Label,
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
) -> PartDefinition:
    """
    Build PartDefinition with XCAF color extraction.

    1. extract_brep(shape)
    2. tessellate(shape, brep)
    3. get_face_colors(shape, shape_label, shape_tool, color_tool)
    4. get_shape_default_color(shape, color_tool)
    5. Determine visual.color (used as fallback for faces without explicit color):
       - Shape-level default color (most appropriate fallback)
       - Else first non-None face color
       - Else fallback grey
    """
    brep = extract_brep(shape)
    mesh = tessellate(shape, brep)

    face_colors = get_face_colors(shape, shape_label, shape_tool, color_tool)
    default_color = get_shape_default_color(shape, color_tool)

    # Determine the representative part color
    part_color = _resolve_part_color(face_colors, default_color)

    # Only store face_colors if at least one face has an explicit color
    has_any_face_color = any(c is not None for c in face_colors)
    stored_face_colors = face_colors if has_any_face_color else None

    return PartDefinition(
        brep=brep,
        mesh=mesh,
        visual=VisualProperties(color=part_color),
        face_colors=stored_face_colors,
    )


def _resolve_part_color(
    face_colors: list[Color | None],
    default_color: Color | None,
) -> Color:
    """Pick the best representative / fallback color for the part.

    Shape-level default is preferred because it is the correct fallback for
    faces that have no explicit color.  Face colors explicitly override it,
    so using the shape default here does not hide any face-level detail.
    """
    # Shape-level default is the best fallback for uncolored faces
    if default_color is not None:
        return default_color
    # No shape default: fall back to first explicit face color
    for fc in face_colors:
        if fc is not None:
            return fc
    # Nothing at all
    return _FALLBACK_GREY
