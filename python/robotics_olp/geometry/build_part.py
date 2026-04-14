"""
Build PartDefinition from an OCC shape.

Pipeline: extract_brep -> tessellate -> (optional color extraction) -> PartDefinition.
Shape must already be meshed (e.g. after BRepMesh_IncrementalMesh).

Two public constructors:
  - build_part_with_xcaf_colors:  XCAF workflow with per-face colors (STEP)
  - build_part_from_shape:        plain shape with optional pre-computed face colors (IGES)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TDF import TDF_Label
from OCC.Core.TopAbs import TopAbs_COMPOUND, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_WIRE
from OCC.Core.TopoDS import TopoDS_Shape

from robotics_olp.domain.model.brep_model import BodyType, WatertightStatus
from robotics_olp.domain.model.part import PartDefinition, PartMetadata
from robotics_olp.core_types import ColorRGBA
from robotics_olp.domain.model.visual import VisualProperties
from robotics_olp.geometry.brep.extract import extract_brep
from robotics_olp.geometry.brep.tessellate import tessellate
from robotics_olp.geometry.color import get_face_colors, get_shape_default_color

if TYPE_CHECKING:
    from OCC.Core.XCAFDoc import XCAFDoc_ColorTool, XCAFDoc_ShapeTool

_log = logging.getLogger(__name__)
_FALLBACK_GREY: ColorRGBA = (0.65, 0.65, 0.65, 1.0)

# OCC works in mm; volume_m3 needs conversion: 1 mm³ = 1e-9 m³
_MM3_TO_M3 = 1e-9

_SHAPE_TYPE_MAP = {
    TopAbs_SOLID: BodyType.SOLID,
    TopAbs_SHELL: BodyType.SHELL,
    TopAbs_FACE: BodyType.FACE,
    TopAbs_WIRE: BodyType.WIRE,
    TopAbs_COMPOUND: BodyType.COMPOUND,
}


def _shape_metadata(shape: TopoDS_Shape) -> PartMetadata:
    """Body type and watertight from OCC shape."""
    st = shape.ShapeType()
    body_type = _SHAPE_TYPE_MAP.get(st, BodyType.UNKNOWN)
    watertight = WatertightStatus.YES if st == TopAbs_SOLID else WatertightStatus.NO
    return PartMetadata(body_type=body_type, watertight=watertight)


def _compute_volume_m3(shape: TopoDS_Shape) -> float | None:
    """Compute solid volume in m³ from an OCC shape using exact B-Rep integration."""
    try:
        gp = GProp_GProps()
        brepgprop.VolumeProperties(shape, gp)
        vol_mm3 = gp.Mass()
        if vol_mm3 > 0:
            return vol_mm3 * _MM3_TO_M3
    except RuntimeError:
        _log.debug("Volume computation failed", exc_info=True)
    return None


def build_part_with_xcaf_colors(
    shape: TopoDS_Shape,
    shape_label: TDF_Label,
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
    *,
    compute_volume: bool = False,
) -> PartDefinition:
    """
    Build PartDefinition with XCAF color extraction.

    1. extract_brep(shape)
    2. tessellate(shape, brep)
    3. get_face_colors(shape, shape_label, shape_tool, color_tool)
    4. get_shape_default_color(shape, color_tool)
    5. Optionally compute volume from OCC B-Rep (exact, stored in m³)
    6. Determine visual.color (used as fallback for faces without explicit color):
       - Shape-level default color (most appropriate fallback)
       - Else first non-None face color
       - Else fallback grey
    """
    brep = extract_brep(shape)
    mesh = tessellate(shape, brep)

    face_colors = get_face_colors(shape, shape_label, shape_tool, color_tool)
    default_color = get_shape_default_color(shape, color_tool)

    part_color = _resolve_part_color(face_colors, default_color)

    has_any_face_color = any(c is not None for c in face_colors)
    stored_face_colors = face_colors if has_any_face_color else None

    volume_m3 = _compute_volume_m3(shape) if compute_volume else None
    metadata = _shape_metadata(shape)

    return PartDefinition(
        occ_shape=shape,
        brep=brep,
        mesh=mesh,
        visual=VisualProperties(color=part_color),
        face_colors=stored_face_colors,
        volume_m3=volume_m3,
        metadata=metadata,
    )


def build_part_from_shape(
    shape: TopoDS_Shape,
    *,
    name: str | None = None,
    face_colors: list[ColorRGBA | None] | None = None,
    compute_volume: bool = False,
) -> PartDefinition:
    """Build a PartDefinition from a plain TopoDS_Shape with optional face colors.

    Used for IGES (healed single shape with per-face colors) and other formats
    without direct XCAF label access.

    Face orientations must already be correct (via OCC healing pipeline —
    ShapeFix + solid building).  The tessellation code respects TopAbs_REVERSED
    flags to produce correct triangle winding and normals.

    The shape must already be meshed before calling this function.
    """
    brep = extract_brep(shape)
    mesh = tessellate(shape, brep)

    volume_m3 = _compute_volume_m3(shape) if compute_volume else None
    metadata = _shape_metadata(shape)
    if name:
        metadata = metadata.model_copy(update={"name": name})

    if face_colors is not None and any(c is not None for c in face_colors):
        part_color = _resolve_part_color(face_colors, None)
        stored_face_colors = face_colors
    else:
        part_color = _FALLBACK_GREY
        stored_face_colors = None

    return PartDefinition(
        occ_shape=shape,
        brep=brep,
        mesh=mesh,
        visual=VisualProperties(color=part_color),
        face_colors=stored_face_colors,
        volume_m3=volume_m3,
        metadata=metadata,
    )


def _resolve_part_color(
    face_colors: list[ColorRGBA | None],
    default_color: ColorRGBA | None,
) -> ColorRGBA:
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
