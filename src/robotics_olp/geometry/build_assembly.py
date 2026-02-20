"""
Build Assembly from XCAF document.

Traverses XCAF label tree for colors + transforms.
One PartDefinition per unique prototype; ComponentInstance per occurrence.
Meshes stay part-local; instance transforms from OCC Location; never baked.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.TCollection import TCollection_AsciiString
from OCC.Core.TDF import TDF_Label, TDF_LabelSequence, TDF_Tool
from OCC.Core.TopLoc import TopLoc_Location

from robotics_olp.app.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.geometry.build_part import build_part_with_xcaf_colors
from robotics_olp.geometry.color import get_instance_color
from robotics_olp.core_types import ColorRGBA

if TYPE_CHECKING:
    from OCC.Core.XCAFDoc import XCAFDoc_ColorTool, XCAFDoc_ShapeTool

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Transform helpers
# ---------------------------------------------------------------------------

def _rigid_safe_4x4(tr: np.ndarray) -> np.ndarray:
    """Return tr if it is a valid rigid transform (|det| ~ 1), else identity."""
    if tr.size != 16:
        return np.eye(4, dtype=np.float64)
    tr = np.asarray(tr, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(tr)):
        return np.eye(4, dtype=np.float64)
    try:
        det = np.linalg.det(tr)
        if not np.isfinite(det) or abs(det) < 0.5 or abs(det) > 1.5:
            return np.eye(4, dtype=np.float64)
    except Exception:
        return np.eye(4, dtype=np.float64)
    return tr


def occ_location_to_4x4(location: TopLoc_Location) -> np.ndarray:
    """Convert OCC TopLoc_Location to 4x4 row-major float64 matrix (rigid only; identity if singular)."""
    trsf = location.Transformation()
    mat = trsf.VectorialPart()
    tx = trsf.TranslationPart().X()
    ty = trsf.TranslationPart().Y()
    tz = trsf.TranslationPart().Z()
    out = np.eye(4, dtype=np.float64)
    for i in range(3):
        for j in range(3):
            out[i, j] = mat.Value(i + 1, j + 1)
    out[0, 3] = tx
    out[1, 3] = ty
    out[2, 3] = tz
    return _rigid_safe_4x4(out)


# ---------------------------------------------------------------------------
# Name extraction
# ---------------------------------------------------------------------------

def _get_label_name(label: TDF_Label) -> str | None:
    """Safely extract label name from XCAF label."""
    try:
        name = label.GetLabelName()
        if name and name.strip():
            return name
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# XCAF-based assembly builder (color-aware)
# ---------------------------------------------------------------------------

def build_assembly_from_xcaf(
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
    config: CadConfig | None = None,
) -> Assembly:
    """
    Traverse XCAF label tree and build Assembly with shared PartDefinitions,
    instance transforms, per-face colors, and instance color overrides.
    """
    cfg = config if config is not None else CadConfig()
    definition_cache: dict[str, PartDefinition] = {}

    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)

    nodes: list[ComponentInstance | Assembly] = []
    for i in range(1, labels.Length() + 1):
        label = labels.Value(i)
        node = _process_xcaf_label(
            label, shape_tool, color_tool, definition_cache, cfg,
            accumulated_transform=np.eye(4, dtype=np.float64),
        )
        if node is not None:
            nodes.append(node)

    root_name = _get_label_name(labels.Value(1)) if labels.Length() == 1 else None
    return Assembly(name=root_name, nodes=nodes)


def _process_xcaf_label(
    label: TDF_Label,
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
    cache: dict[str, PartDefinition],
    config: CadConfig,
    accumulated_transform: np.ndarray,
) -> ComponentInstance | Assembly | None:
    """Recursively process an XCAF label into Assembly / ComponentInstance."""

    if shape_tool.IsAssembly(label):
        return _process_assembly_label(
            label, shape_tool, color_tool, cache, config, accumulated_transform,
        )

    # Simple shape (leaf)
    return _process_simple_shape_label(
        label, shape_tool, color_tool, cache, config, accumulated_transform,
        instance_color_override=None,
    )


def _process_assembly_label(
    label: TDF_Label,
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
    cache: dict[str, PartDefinition],
    config: CadConfig,
    accumulated_transform: np.ndarray,
) -> Assembly:
    """Process an assembly label: iterate components and build children."""
    components = TDF_LabelSequence()
    shape_tool.GetComponents(label, components)

    nodes: list[ComponentInstance | Assembly] = []
    for i in range(1, components.Length() + 1):
        comp_label = components.Value(i)
        node = _process_component(
            comp_label, shape_tool, color_tool, cache, config, accumulated_transform,
        )
        if node is not None:
            nodes.append(node)

    return Assembly(name=_get_label_name(label), nodes=nodes)


def _process_component(
    comp_label: TDF_Label,
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
    cache: dict[str, PartDefinition],
    config: CadConfig,
    parent_transform: np.ndarray,
) -> ComponentInstance | Assembly | None:
    """
    Process a component label (instance in an assembly).

    Resolves reference, extracts instance transform and color override.
    """
    # Resolve reference to prototype label
    ref_label = TDF_Label()
    if shape_tool.IsReference(comp_label):
        shape_tool.GetReferredShape(comp_label, ref_label)
    else:
        ref_label = comp_label

    # Instance transform: from the component's shape location
    comp_shape = shape_tool.GetShape(comp_label)
    if comp_shape.IsNull():
        logger.warning("Component label has null shape, skipping")
        return None
    local_transform = occ_location_to_4x4(comp_shape.Location())
    world_transform = parent_transform @ local_transform

    # Instance color override: only if the component label has its own explicit color
    instance_color = get_instance_color(comp_label)

    # Names: comp_label = occurrence name, ref_label = definition (product) name.
    # eDrawing / SolidWorks show the definition name; prefer it, fall back to
    # occurrence name if the definition label has none.
    occurrence_name = _get_label_name(comp_label)
    definition_name = _get_label_name(ref_label)
    instance_name = definition_name or occurrence_name

    logger.debug(
        "Component: occurrence=%r  definition=%r  chosen=%r",
        occurrence_name, definition_name, instance_name,
    )

    # Check if referred shape is itself an assembly
    if shape_tool.IsAssembly(ref_label):
        sub_assembly = _process_assembly_label(
            ref_label, shape_tool, color_tool, cache, config, world_transform,
        )
        if instance_name:
            sub_assembly.name = instance_name
        return sub_assembly

    # Leaf: build or reuse PartDefinition
    return _process_simple_shape_label(
        ref_label, shape_tool, color_tool, cache, config, world_transform,
        instance_color_override=instance_color,
        instance_name=instance_name,
    )


def _label_entry(label: TDF_Label) -> str:
    """Get the stable entry string for a TDF_Label (e.g. '0:1:1:3')."""
    entry = TCollection_AsciiString()
    TDF_Tool.Entry(label, entry)
    return entry.ToCString()


def _process_simple_shape_label(
    label: TDF_Label,
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
    cache: dict[str, PartDefinition],
    config: CadConfig,
    world_transform: np.ndarray,
    instance_color_override: ColorRGBA | None,
    instance_name: str | None = None,
) -> ComponentInstance | None:
    """Build a ComponentInstance for a simple (non-assembly) shape label."""
    shape = shape_tool.GetShape(label)
    if shape.IsNull():
        logger.warning("Shape label has null shape, skipping")
        return None

    # Strip location to get part-local shape for geometry
    local_shape = shape.Located(TopLoc_Location())

    # Cache by label entry string — stable across calls.
    # Do NOT use id(TShape()): SWIG proxy objects are temporary and
    # Python reuses memory addresses after GC, causing false cache hits.
    cache_key = _label_entry(label)
    if cache_key not in cache:
        BRepMesh_IncrementalMesh(local_shape, config.linear_deflection_step)
        part_def = build_part_with_xcaf_colors(
            local_shape, label, shape_tool, color_tool,
        )
        definition_name = _get_label_name(label)
        if definition_name:
            part_def.metadata["name"] = definition_name
        cache[cache_key] = part_def

    part = cache[cache_key]
    return ComponentInstance(
        name=instance_name,
        part=part,
        transform=world_transform,
        color_override=instance_color_override,
    )
