"""
Relative tessellation parameters for OCC BRep meshing.

Computes linear and angular deflection from a shape's bounding-box
diagonal so triangle count scales correctly for tiny parts and large
assemblies.

Empirically, **relative linear deflection above 0.1 % of the bounding-
box diagonal hangs OCC's ``StdPrs_ShadedShape`` face-boundary polyline
builder** on dense BRep topology (observed on Reiku corrugated hoses
with 1 000+ corrugation faces and on several other mesh-rich STEP
assemblies). Anything coarser than 0.001 produces enough near-
degenerate triangles on small fillets / corrugations that ``ctx.Display``
stalls indefinitely. Keep both presets at / below that threshold.

``STANDARD`` (0.1 %, ~17°) is the default — the coarsest setting we've
confirmed safe across the test corpus. ``HIGH`` (0.05 %, ~11.5°)
is for screenshots / reports where extra chord fidelity is worth the
larger triangle budget.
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
    """Tessellation quality presets."""

    STANDARD = "standard"  # 0.1 % of diagonal, 17°   — default
    HIGH = "high"          # 0.05 % of diagonal, 11.5° — screenshots / reports


# Relative linear deflection >0.001 triggers the OCC face-boundary hang
# described in the module docstring; do NOT raise these values without
# re-testing the dense-BRep assemblies (especially Reiku corrugated hoses).
_QUALITY_PARAMS: dict[TessQuality, tuple[float, float]] = {
    # (relative linear deflection, angular deflection in radians)
    TessQuality.STANDARD: (0.001, 0.3),
    TessQuality.HIGH: (0.0005, 0.2),
}


def mesh_shape(
    shape: TopoDS_Shape,
    quality: TessQuality = TessQuality.STANDARD,
) -> None:
    """Mesh *shape* in-place with deflection computed from its bounding box."""
    linear, angular = compute_tessellation_params(shape, quality)
    BRepMesh_IncrementalMesh(shape, linear, False, angular, True)


def compute_tessellation_params(
    shape: TopoDS_Shape,
    quality: TessQuality = TessQuality.STANDARD,
) -> tuple[float, float]:
    """Compute (linear_deflection, angular_deflection) from shape bounding box.

    Parameters
    ----------
    quality : TessQuality
        ``STANDARD`` (default) — 0.1 % linear / ~17° angular. This is
        the coarsest setting that has been confirmed safe across the
        test corpus; going coarser hangs OCC's face-boundary builder
        on dense BRep topology (see module docstring).
        ``HIGH`` tightens the linear term to 0.05 % for screenshots /
        reports. Roughly 2× more triangles than STANDARD.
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
