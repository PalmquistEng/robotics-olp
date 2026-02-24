"""
Relative tessellation parameters for OCC BRep meshing.

Computes linear and angular deflection from shape bounding box diagonal
so triangle count scales correctly for tiny parts and large assemblies.
"""

from __future__ import annotations

from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.TopoDS import TopoDS_Shape

# 0.1% of model diagonal; clamped to avoid extreme values
_REL_DEFLECTION = 0.001
_MIN_LINEAR_MM = 0.01
_MAX_LINEAR_MM = 10.0
_ANGULAR_RAD = 0.2  # ~11.5°


def mesh_shape(shape: TopoDS_Shape) -> None:
    """Mesh *shape* in-place with deflection computed from its bounding box.

    Uses BRepMesh_IncrementalMesh with:
    - linear_deflection = clamp(diag * 0.001, 0.01, 50) mm
    - angular_deflection = 0.3 rad (~17°)
    """
    linear, angular = compute_tessellation_params(shape)
    BRepMesh_IncrementalMesh(shape, linear, False, angular, True)


def compute_tessellation_params(shape: TopoDS_Shape) -> tuple[float, float]:
    """Compute (linear_deflection, angular_deflection) from shape bounding box.

    Returns
    -------
    linear_deflection : float
        Chordal tolerance in mm, clamped to [0.01, 50].
    angular_deflection : float
        Angular tolerance in radians (~17°).
    """
    bbox = Bnd_Box()
    brepbndlib.Add(shape, bbox, False)  # False = use geometry, not triangulation

    if bbox.IsVoid():
        return _MIN_LINEAR_MM, _ANGULAR_RAD

    x_min, y_min, z_min, x_max, y_max, z_max = bbox.Get()
    diag = (
        (x_max - x_min) ** 2
        + (y_max - y_min) ** 2
        + (z_max - z_min) ** 2
    ) ** 0.5

    if diag <= 0:
        return _MIN_LINEAR_MM, _ANGULAR_RAD

    linear = max(
        _MIN_LINEAR_MM,
        min(diag * _REL_DEFLECTION, _MAX_LINEAR_MM),
    )
    return linear, _ANGULAR_RAD
