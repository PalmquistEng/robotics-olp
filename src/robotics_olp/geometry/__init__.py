"""Geometry layer: Open CASCADE (shapes, STEP, B-rep extraction)."""

from robotics_olp.geometry.brep import mesh_to_boundary_edges, shape_to_edges, shape_to_mesh
from robotics_olp.geometry.shapes import create_box, create_pyramid, create_sphere
from robotics_olp.geometry.step import load_step_file

__all__ = [
    "create_box",
    "create_sphere",
    "create_pyramid",
    "load_step_file",
    "shape_to_mesh",
    "shape_to_edges",
    "mesh_to_boundary_edges",
]
