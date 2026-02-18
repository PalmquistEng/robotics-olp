"""
STEP file loading via Open CASCADE XCAF (color-aware).

Primary entry points:
  - load_step_as_assembly: full assembly with per-face colors and instance overrides
  - load_step_as_part: single-part shortcut (still extracts colors)
  - load_step_file: backward-compat raw shape loader (no colors)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPCAFControl import STEPCAFControl_Reader
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.TDF import TDF_LabelSequence
from OCC.Core.TDocStd import TDocStd_Document
from OCC.Core.TopoDS import TopoDS_Shape
from OCC.Core.XCAFDoc import XCAFDoc_DocumentTool

from robotics_olp.app.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.geometry.build_assembly import build_assembly_from_xcaf
from robotics_olp.geometry.build_part import build_part_with_xcaf_colors

if TYPE_CHECKING:
    from OCC.Core.XCAFDoc import XCAFDoc_ColorTool, XCAFDoc_ShapeTool

logger = logging.getLogger(__name__)


def _resolve_path(file_path: str | Path) -> Path:
    """Normalize and resolve a file path, stripping whitespace/quotes."""
    raw = str(file_path).strip().strip('"').strip("'")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"STEP file not found: {path}")
    return path


def _load_xcaf_document(
    file_path: str | Path,
    config: CadConfig | None = None,
) -> tuple[TDocStd_Document, "XCAFDoc_ShapeTool", "XCAFDoc_ColorTool"]:
    """
    Load a STEP file into an XCAF document with color/name/layer support.

    Returns (doc, shape_tool, color_tool) for downstream traversal.
    """
    path = _resolve_path(file_path)

    doc = TDocStd_Document("pythonocc-doc")

    # Obtain XCAF tools before transfer (pythonocc 7.9 pattern)
    shape_tool = XCAFDoc_DocumentTool.ShapeTool(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool(doc.Main())

    reader = STEPCAFControl_Reader()
    reader.SetColorMode(True)
    reader.SetNameMode(True)
    reader.SetLayerMode(True)

    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise ValueError(f"Failed to read STEP file: {path} (status={status})")

    reader.Transfer(doc)

    # Verify the document actually has shapes
    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)
    if labels.Length() == 0:
        raise ValueError(f"XCAF document has no shapes after transfer: {path}")

    return doc, shape_tool, color_tool


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_step_as_assembly(
    file_path: str | Path,
    config: CadConfig | None = None,
) -> Assembly:
    """Load a STEP file and return an Assembly with colors (per-face + instance overrides)."""
    cfg = config if config is not None else CadConfig()
    doc, shape_tool, color_tool = _load_xcaf_document(file_path, cfg)
    return build_assembly_from_xcaf(shape_tool, color_tool, cfg)


def load_step_as_part(
    file_path: str | Path,
    config: CadConfig | None = None,
) -> PartDefinition:
    """Load a STEP file and return a single PartDefinition with colors."""
    cfg = config if config is not None else CadConfig()
    doc, shape_tool, color_tool = _load_xcaf_document(file_path, cfg)

    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)
    if labels.Length() == 0:
        raise ValueError(f"STEP file produced no shapes: {file_path}")

    label = labels.Value(1)
    shape = shape_tool.GetShape(label)
    if shape.IsNull():
        raise ValueError(f"STEP file produced null shape: {file_path}")

    BRepMesh_IncrementalMesh(shape, cfg.linear_deflection_step)
    return build_part_with_xcaf_colors(shape, label, shape_tool, color_tool)


def load_step_file(file_path: str | Path, config: CadConfig | None = None) -> TopoDS_Shape:
    """
    Load a STEP file and return a meshed TopoDS_Shape (no colors).

    Backward-compatible entry point using STEPControl_Reader.
    Prefer load_step_as_assembly for color-aware loading.
    """
    cfg = config if config is not None else CadConfig()
    path = _resolve_path(file_path)

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise ValueError(f"Failed to read STEP file: {path} (status={status})")

    reader.TransferRoots()
    shape = reader.OneShape()
    if shape.IsNull():
        raise ValueError(f"STEP file produced no shape: {path}")

    BRepMesh_IncrementalMesh(shape, cfg.linear_deflection_step)
    return shape
