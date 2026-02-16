"""Open CASCADE primitive shapes (box, sphere, pyramid)."""

from __future__ import annotations

from typing import Any

from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeWedge
from OCC.Core.TopoDS import TopoDS_Shape

from robotics_olp.app.config.models import CadConfig


def create_box(
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    linear_deflection: float | None = None,
    config: CadConfig | None = None,
) -> Any:
    """Create a meshed box shape."""
    cfg = config or CadConfig()
    x = x if x is not None else cfg.box_dims[0]
    y = y if y is not None else cfg.box_dims[1]
    z = z if z is not None else cfg.box_dims[2]
    ld = linear_deflection if linear_deflection is not None else cfg.linear_deflection
    shape = BRepPrimAPI_MakeBox(x, y, z).Shape()
    BRepMesh_IncrementalMesh(shape, ld)
    return shape


def create_sphere(
    center: tuple[float, float, float] | None = None,
    radius: float | None = None,
    linear_deflection: float | None = None,
    config: CadConfig | None = None,
) -> Any:
    """Create a meshed sphere shape."""
    from OCC.Core.gp import gp_Pnt

    cfg = config or CadConfig()
    center = center if center is not None else cfg.sphere_center
    radius = radius if radius is not None else cfg.sphere_radius
    ld = linear_deflection if linear_deflection is not None else cfg.linear_deflection_sphere
    shape = BRepPrimAPI_MakeSphere(gp_Pnt(*center), radius).Shape()
    BRepMesh_IncrementalMesh(shape, ld)
    return shape


def create_pyramid(
    dx: float | None = None,
    dy: float | None = None,
    dz: float | None = None,
    ltx: float | None = None,
    linear_deflection: float | None = None,
    config: CadConfig | None = None,
) -> TopoDS_Shape:
    """Create a meshed pyramid (wedge with zero top edge)."""
    cfg = config or CadConfig()
    dx = dx if dx is not None else cfg.pyramid_dims[0]
    dy = dy if dy is not None else cfg.pyramid_dims[1]
    dz = dz if dz is not None else cfg.pyramid_dims[2]
    ltx = ltx if ltx is not None else cfg.pyramid_ltx
    ld = linear_deflection if linear_deflection is not None else cfg.linear_deflection
    shape = BRepPrimAPI_MakeWedge(dx, dz, dy, ltx).Shape()
    BRepMesh_IncrementalMesh(shape, ld)
    return shape
