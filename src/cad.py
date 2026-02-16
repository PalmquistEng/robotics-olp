from __future__ import annotations

from pathlib import Path
from typing import Any

from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeWedge
from OCC.Core.gp import gp_Pnt
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_Reader


def create_box(
    x: float = 100.0,
    y: float = 100.0,
    z: float = 100.0,
    linear_deflection: float = 0.5,
) -> Any:
    """Create a meshed box shape (Open CASCADE TopoDS_Shape)."""
    shape = BRepPrimAPI_MakeBox(x, y, z).Shape()
    BRepMesh_IncrementalMesh(shape, linear_deflection)
    return shape


def create_sphere(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 60.0,
    linear_deflection: float = 0.3,
) -> Any:
    """Create a meshed sphere shape."""
    shape = BRepPrimAPI_MakeSphere(gp_Pnt(*center), radius).Shape()
    BRepMesh_IncrementalMesh(shape, linear_deflection)
    return shape


def create_pyramid(
    dx: float = 100.0,
    dy: float = 100.0,
    dz: float = 100.0,
    ltx: float = 0.0,
    linear_deflection: float = 0.5,
) -> Any:
    """Create a meshed pyramid (wedge with zero top edge) shape.

    Args:
        dx, dy, dz: Base dimensions and height.
        ltx: Top x-length (0 = point = pyramid, >0 = truncated wedge).
    """
    shape = BRepPrimAPI_MakeWedge(dx, dz, dy, ltx).Shape()
    BRepMesh_IncrementalMesh(shape, linear_deflection)
    return shape


def load_step_file(
    file_path: str | Path,
    linear_deflection: float = 0.1,
) -> Any:
    """Load a STEP file from the given path and return a meshed shape.

    Args:
        file_path: Path to the .stp or .step file.
        linear_deflection: Tessellation quality (smaller = finer mesh).

    Returns:
        TopoDS_Shape (meshed) suitable for shape_to_mesh / shape_to_edges.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file could not be read or transferred.
    """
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

    BRepMesh_IncrementalMesh(shape, linear_deflection)
    return shape
