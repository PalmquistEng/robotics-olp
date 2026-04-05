"""
Build Assembly from XCAF document.

Traverses XCAF label tree for colors + transforms.
One PartDefinition per unique prototype; ComponentInstance per occurrence.
Meshes stay part-local; instance transforms from OCC Location; never baked.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable

import numpy as np
from robotics_olp.geometry.tessellation import mesh_shape
from OCC.Core.TCollection import TCollection_AsciiString
from OCC.Core.TDF import TDF_Label, TDF_LabelSequence, TDF_Tool
from OCC.Core.TopAbs import TopAbs_COMPOUND, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Iterator, topods

from robotics_olp.core_types import ColorRGBA
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.geometry.build_part import build_part_with_xcaf_colors
from robotics_olp.geometry.color import get_instance_color
from robotics_olp.geometry.transform import occ_location_to_4x4

if TYPE_CHECKING:
    from OCC.Core.XCAFDoc import XCAFDoc_ColorTool, XCAFDoc_ShapeTool

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Name extraction
# ---------------------------------------------------------------------------

def _get_label_name(label: TDF_Label) -> str | None:
    """Safely extract label name from XCAF label."""
    try:
        name = label.GetLabelName()
        if name and name.strip():
            return name
    except RuntimeError:
        pass
    return None


# ---------------------------------------------------------------------------
# XCAF-based assembly builder (color-aware)
# ---------------------------------------------------------------------------

def _count_simple_shapes(
    label: TDF_Label,
    shape_tool: "XCAFDoc_ShapeTool",
) -> int:
    """Quickly count leaf (simple-shape) labels under *label*."""
    if shape_tool.IsAssembly(label):
        comps = TDF_LabelSequence()
        shape_tool.GetComponents(label, comps)
        return sum(
            _count_simple_shapes(comps.Value(i), shape_tool)
            for i in range(1, comps.Length() + 1)
        )
    if shape_tool.IsReference(label):
        ref = TDF_Label()
        shape_tool.GetReferredShape(label, ref)
        return _count_simple_shapes(ref, shape_tool)
    return 1


def build_assembly_from_xcaf(
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
    progress: Callable[[str], None] | None = None,
) -> Assembly:
    """
    Traverse XCAF label tree and build Assembly with shared PartDefinitions,
    instance transforms, per-face colors, and instance color overrides.
    """
    definition_cache: dict[str, PartDefinition] = {}

    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)

    total = sum(
        _count_simple_shapes(labels.Value(i), shape_tool)
        for i in range(1, labels.Length() + 1)
    )
    counter = [0]

    def _part_progress() -> None:
        counter[0] += 1
        if progress is not None:
            progress(f"Processing part {counter[0]} of {total}\u2026")

    nodes: list[ComponentInstance | Assembly] = []
    for i in range(1, labels.Length() + 1):
        label = labels.Value(i)
        node = _process_xcaf_label(
            label, shape_tool, color_tool, definition_cache,
            accumulated_transform=np.eye(4, dtype=np.float64),
            part_progress=_part_progress,
        )
        if node is not None:
            nodes.append(node)

    # When the only free shape is itself an assembly, return it directly
    # instead of wrapping in a redundant extra Assembly with the same name.
    if len(nodes) == 1 and isinstance(nodes[0], Assembly):
        return nodes[0]

    root_name = _get_label_name(labels.Value(1)) if labels.Length() == 1 else None
    return Assembly(name=root_name, nodes=nodes)


def _process_xcaf_label(
    label: TDF_Label,
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
    cache: dict[str, PartDefinition],
    accumulated_transform: np.ndarray,
    part_progress: Callable[[], None] | None = None,
) -> ComponentInstance | Assembly | None:
    """Recursively process an XCAF label into Assembly / ComponentInstance.

    Handles three cases:
      - Assembly labels → recurse into components
      - Reference labels → extract transform, resolve to prototype, recurse
        (IGES free shapes are references with transforms on the reference label)
      - Simple shapes → build PartDefinition directly
    """
    if shape_tool.IsAssembly(label):
        return _process_assembly_label(
            label, shape_tool, color_tool, cache, accumulated_transform,
            part_progress=part_progress,
        )

    # Reference (e.g. IGES free shapes): extract transform and resolve to prototype
    if shape_tool.IsReference(label):
        shape = shape_tool.GetShape(label)
        if shape.IsNull():
            return None
        local_transform = occ_location_to_4x4(shape.Location())
        child_transform = accumulated_transform @ local_transform

        ref_label = TDF_Label()
        shape_tool.GetReferredShape(label, ref_label)

        instance_name = _get_label_name(label) or _get_label_name(ref_label)
        instance_color = get_instance_color(label)

        if shape_tool.IsAssembly(ref_label):
            sub_asm = _process_assembly_label(
                ref_label, shape_tool, color_tool, cache, child_transform,
                part_progress=part_progress,
            )
            if instance_name:
                sub_asm.name = instance_name
            return sub_asm

        return _process_simple_shape_label(
            ref_label, shape_tool, color_tool, cache, child_transform,
            instance_color_override=instance_color,
            instance_name=instance_name,
            part_progress=part_progress,
        )

    # Simple shape (leaf)
    return _process_simple_shape_label(
        label, shape_tool, color_tool, cache, accumulated_transform,
        instance_color_override=None,
        part_progress=part_progress,
    )


def _process_assembly_label(
    label: TDF_Label,
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
    cache: dict[str, PartDefinition],
    accumulated_transform: np.ndarray,
    part_progress: Callable[[], None] | None = None,
) -> Assembly:
    """Process an assembly label: iterate components and build children."""
    components = TDF_LabelSequence()
    shape_tool.GetComponents(label, components)

    nodes: list[ComponentInstance | Assembly] = []
    for i in range(1, components.Length() + 1):
        comp_label = components.Value(i)
        node = _process_component(
            comp_label, shape_tool, color_tool, cache, accumulated_transform,
            part_progress=part_progress,
        )
        if node is not None:
            nodes.append(node)

    return Assembly(name=_get_label_name(label), nodes=nodes)


def _process_component(
    comp_label: TDF_Label,
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
    cache: dict[str, PartDefinition],
    parent_transform: np.ndarray,
    part_progress: Callable[[], None] | None = None,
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
        _log.warning("Component label has null shape, skipping")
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

    _log.debug(
        "Component: occurrence=%r  definition=%r  chosen=%r",
        occurrence_name, definition_name, instance_name,
    )

    # Check if referred shape is itself an assembly
    if shape_tool.IsAssembly(ref_label):
        sub_assembly = _process_assembly_label(
            ref_label, shape_tool, color_tool, cache, world_transform,
            part_progress=part_progress,
        )
        if instance_name:
            sub_assembly.name = instance_name
        return sub_assembly

    # Leaf: build or reuse PartDefinition
    return _process_simple_shape_label(
        ref_label, shape_tool, color_tool, cache, world_transform,
        instance_color_override=instance_color,
        instance_name=instance_name,
        part_progress=part_progress,
    )


def _label_entry(label: TDF_Label) -> str:
    """Get the stable entry string for a TDF_Label (e.g. '0:1:1:3')."""
    entry = TCollection_AsciiString()
    TDF_Tool.Entry(label, entry)
    return entry.ToCString()


def _has_faces(shape) -> bool:
    """Return True if *shape* contains at least one face."""
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    return exp.More()


def _decompose_compound_into_bodies(shape) -> list:
    """Expand a compound into individual solids, shells, and faces. Returns [] for non-compounds."""
    if shape.ShapeType() != TopAbs_COMPOUND:
        return []
    bodies = []
    it = TopoDS_Iterator(shape)
    while it.More():
        child = it.Value()
        st = child.ShapeType()
        if st in (TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE):
            bodies.append(child)
        elif st == TopAbs_COMPOUND:
            bodies.extend(_decompose_compound_into_bodies(child))
        it.Next()
    return bodies


def _process_simple_shape_label(
    label: TDF_Label,
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
    cache: dict[str, PartDefinition],
    world_transform: np.ndarray,
    instance_color_override: ColorRGBA | None,
    instance_name: str | None = None,
    part_progress: Callable[[], None] | None = None,
) -> ComponentInstance | Assembly | None:
    """Build a ComponentInstance (or Assembly for compounds) for a simple shape label.

    If the shape is a COMPOUND with multiple bodies, splits into an Assembly
    with body1, body2, etc. Empty shapes are silently skipped (returns ``None``).
    """
    if part_progress is not None:
        part_progress()

    shape = shape_tool.GetShape(label)
    if shape.IsNull():
        _log.warning("Shape label has null shape, skipping")
        return None

    local_shape = shape.Located(TopLoc_Location())

    if not _has_faces(local_shape):
        _log.debug("Skipping empty shape (no faces): %s", _label_entry(label))
        return None

    # COMPOUND with multiple bodies → split into Assembly (body1, body2, ...)
    bodies = _decompose_compound_into_bodies(local_shape)
    if len(bodies) > 1:
        nodes: list[ComponentInstance] = []
        base_name = instance_name or _get_label_name(label) or "Compound"
        for i, body in enumerate(bodies):
            if not _has_faces(body):
                continue
            cache_key = f"{_label_entry(label)}_body{i}"
            if cache_key not in cache:
                mesh_shape(body)
                part_def = build_part_with_xcaf_colors(
                    body, label, shape_tool, color_tool,
                )
                part_def = part_def.model_copy(
                    update={"metadata": part_def.metadata.model_copy(update={"name": f"body{i + 1}"})}
                )
                cache[cache_key] = part_def
            part = cache[cache_key]
            nodes.append(ComponentInstance(
                name=f"body{i + 1}",
                part=part,
                transform=world_transform,
                color_override=instance_color_override,
            ))
        if not nodes:
            return None
        return Assembly(name=base_name, nodes=nodes)

    # Unwrap single-body compound so metadata reports the real body type
    effective_shape = bodies[0] if len(bodies) == 1 else local_shape

    cache_key = _label_entry(label)
    if cache_key not in cache:
        mesh_shape(effective_shape)
        part_def = build_part_with_xcaf_colors(
            effective_shape, label, shape_tool, color_tool,
        )
        definition_name = _get_label_name(label)
        if definition_name:
            part_def = part_def.model_copy(
                update={"metadata": part_def.metadata.model_copy(update={"name": definition_name})}
            )
        cache[cache_key] = part_def

    part = cache[cache_key]
    return ComponentInstance(
        name=instance_name,
        part=part,
        transform=world_transform,
        color_override=instance_color_override,
    )
