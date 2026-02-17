"""Open CASCADE primitive shapes (box, sphere, pyramid)."""

from __future__ import annotations

from typing import Any

from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeWedge
from OCC.Core.TopoDS import TopoDS_Shape

from robotics_olp.app.config.models import CadConfig


def create_box(config: CadConfig | None = None) -> Any:
    """Create a meshed box shape using config dimensions."""
    cfg = config if config is not None else CadConfig()
    x, y, z = cfg.box_dims[0], cfg.box_dims[1], cfg.box_dims[2]
    shape = BRepPrimAPI_MakeBox(x, y, z).Shape()
    BRepMesh_IncrementalMesh(shape, cfg.linear_deflection)
    return shape


def create_sphere(config: CadConfig | None = None) -> Any:
    """Create a meshed sphere shape using config dimensions."""
    from OCC.Core.gp import gp_Pnt

    cfg = config if config is not None else CadConfig()
    shape = BRepPrimAPI_MakeSphere(gp_Pnt(*cfg.sphere_center), cfg.sphere_radius).Shape()
    BRepMesh_IncrementalMesh(shape, cfg.linear_deflection_sphere)
    return shape


def create_pyramid(config: CadConfig | None = None) -> TopoDS_Shape:
    """Create a meshed pyramid (wedge) using config dimensions."""
    cfg = config if config is not None else CadConfig()
    dx, dy, dz = cfg.pyramid_dims[0], cfg.pyramid_dims[1], cfg.pyramid_dims[2]
    shape = BRepPrimAPI_MakeWedge(dx, dz, dy, cfg.pyramid_ltx).Shape()
    BRepMesh_IncrementalMesh(shape, cfg.linear_deflection)
    return shape
