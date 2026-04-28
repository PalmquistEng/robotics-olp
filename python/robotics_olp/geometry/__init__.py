"""Geometry layer: Open CASCADE (shapes, STEP, B-rep extraction, color extraction)."""

from robotics_olp.geometry.aag import AAG, FaceIndex, build_aag, connected_components
from robotics_olp.geometry.brep import (
    extract_brep,
    mesh_to_boundary_edges,
    shape_to_brep_and_mesh,
    shape_to_edges,
    shape_to_mesh,
    tessellate,
)
from robotics_olp.geometry.build_assembly import build_assembly_from_xcaf
from robotics_olp.geometry.transform import occ_location_to_4x4, rigid_safe_4x4
from robotics_olp.geometry.build_part import build_part_from_shape, build_part_with_xcaf_colors
from robotics_olp.geometry.color import get_face_colors, get_instance_color, get_shape_default_color
from robotics_olp.geometry.shapes import create_box, create_pyramid, create_sphere
from robotics_olp.geometry.gltf import load_gltf_as_assembly
from robotics_olp.geometry.brep.heal import HealingStats, heal_shape_to_solid
from robotics_olp.geometry.iges import load_iges_healed_bodies
from robotics_olp.geometry.native_brep import load_brep_as_assembly
from robotics_olp.geometry.obj import load_obj_as_assembly
from robotics_olp.geometry.step import load_step_as_assembly, load_step_as_part
from robotics_olp.geometry.stl import load_stl_as_assembly
from robotics_olp.geometry.vrml import load_vrml_as_assembly

__all__ = [
    "AAG",
    "FaceIndex",
    "build_aag",
    "connected_components",
    "create_box",
    "create_sphere",
    "create_pyramid",
    "load_step_as_part",
    "load_step_as_assembly",
    "load_iges_healed_bodies",
    "load_stl_as_assembly",
    "load_gltf_as_assembly",
    "load_vrml_as_assembly",
    "load_obj_as_assembly",
    "load_brep_as_assembly",
    "HealingStats",
    "heal_shape_to_solid",
    "build_part_from_shape",
    "build_part_with_xcaf_colors",
    "build_assembly_from_xcaf",
    "occ_location_to_4x4",
    "rigid_safe_4x4",
    "extract_brep",
    "tessellate",
    "shape_to_mesh",
    "shape_to_edges",
    "mesh_to_boundary_edges",
    "shape_to_brep_and_mesh",
    "get_face_colors",
    "get_shape_default_color",
    "get_instance_color",
]
