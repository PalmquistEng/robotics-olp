"""STEP file loading via Open CASCADE."""

from __future__ import annotations

from pathlib import Path

from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_Reader

from robotics_olp.app.config.models import CadConfig


def load_step_file(
    file_path: str | Path,
    linear_deflection: float | None = None,
    config: CadConfig | None = None,
):
    """Load a STEP file and return a meshed TopoDS_Shape."""
    cfg = config or CadConfig()
    ld = linear_deflection if linear_deflection is not None else cfg.linear_deflection_step

    path = Path(file_path)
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
