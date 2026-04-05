"""B-rep extraction: OCC shape -> domain MeshData/EdgeData or BRepModel/MeshRepresentation."""

from robotics_olp.geometry.brep.extract import (
    extract_brep,
    mesh_to_boundary_edges,
    shape_to_brep_and_mesh,
    shape_to_edges,
    shape_to_mesh,
)
from robotics_olp.geometry.brep.tessellate import tessellate

__all__ = [
    "extract_brep",
    "tessellate",
    "shape_to_mesh",
    "shape_to_edges",
    "mesh_to_boundary_edges",
    "shape_to_brep_and_mesh",
]
