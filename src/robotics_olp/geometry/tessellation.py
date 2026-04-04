"""
Relative tessellation parameters for OCC BRep meshing.

Computes linear and angular deflection from shape bounding box diagonal
so triangle count scales correctly for tiny parts and large assemblies.
"""

from __future__ import annotations

from enum import Enum

from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.TopoDS import TopoDS_Shape

_MIN_LINEAR_MM = 0.01
_MAX_LINEAR_MM = 10.0


class TessQuality(Enum):
    """Preset tessellation quality levels."""
    HIGH = "high"       # 0.1 % of diagonal, 11.5 deg
    VIEWING = "viewing" # 0.2 % of diagonal, 23 deg (faster, good for real-time)


_QUALITY_PARAMS: dict[TessQuality, tuple[float, float]] = {
    TessQuality.HIGH:    (0.001, 0.2),   # rel_deflection, angular_rad
    TessQuality.VIEWING: (0.002, 0.4),
}


def mesh_shape(
    shape: TopoDS_Shape,
    quality: TessQuality = TessQuality.HIGH,
) -> None:
    """Mesh *shape* in-place with deflection computed from its bounding box."""
    linear, angular = compute_tessellation_params(shape, quality)
    BRepMesh_IncrementalMesh(shape, linear, False, angular, True)


def compute_tessellation_params(
    shape: TopoDS_Shape,
    quality: TessQuality = TessQuality.HIGH,
) -> tuple[float, float]:
    """Compute (linear_deflection, angular_deflection) from shape bounding box.

    Parameters
    ----------
    quality : TessQuality
        HIGH (default) uses fine tessellation for best visual quality.
        VIEWING uses coarser tessellation for faster loading.
    """
    rel_deflection, angular_rad = _QUALITY_PARAMS[quality]

    bbox = Bnd_Box()
    brepbndlib.Add(shape, bbox, False)

    if bbox.IsVoid():
        return _MIN_LINEAR_MM, angular_rad

    x_min, y_min, z_min, x_max, y_max, z_max = bbox.Get()
    diag = (
        (x_max - x_min) ** 2
        + (y_max - y_min) ** 2
        + (z_max - z_min) ** 2
    ) ** 0.5

    if diag <= 0:
        return _MIN_LINEAR_MM, angular_rad

    linear = max(
        _MIN_LINEAR_MM,
        min(diag * rel_deflection, _MAX_LINEAR_MM),
    )
    return linear, angular_rad
