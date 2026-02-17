"""STEP file loading via Open CASCADE."""

from __future__ import annotations

from pathlib import Path

from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.TopoDS import TopoDS_Shape

from robotics_olp.app.config.models import CadConfig
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.model.assembly import Assembly
from robotics_olp.geometry.build_assembly import build_assembly_from_occ_shape
from robotics_olp.geometry.build_part import build_part_from_occ_shape


def load_step_file(file_path: str | Path, config: CadConfig | None = None) -> TopoDS_Shape:
    """Load a STEP file and return a meshed TopoDS_Shape."""
    cfg = config if config is not None else CadConfig()
    ld = cfg.linear_deflection_step

    # Normalize: strip whitespace and surrounding quotes (e.g. from env vars)
    raw = str(file_path).strip().strip('"').strip("'")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"STEP file not found: {path}")

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(path.resolve()))
    if status != IFSelect_RetDone:
        raise ValueError(f"Failed to read STEP file: {path} (status={status})")

    reader.TransferRoots()
    shape = reader.OneShape()
    if shape.IsNull():
        raise ValueError(f"STEP file produced no shape: {path}")

    BRepMesh_IncrementalMesh(shape, ld)
    return shape


def load_step_as_part(file_path: str | Path, config: CadConfig | None = None) -> PartDefinition:
    """Load a STEP file and return a PartDefinition (single part, no assembly)."""
    shape = load_step_file(file_path, config=config)
    return build_part_from_occ_shape(shape)


def load_step_as_assembly(
    file_path: str | Path, config: CadConfig | None = None
) -> Assembly:
    """Load a STEP file and return an Assembly (handles compounds and shared parts)."""
    shape = load_step_file(file_path, config=config)
    return build_assembly_from_occ_shape(shape)
