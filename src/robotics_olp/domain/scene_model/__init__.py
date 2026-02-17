"""Scene representation: mesh and edge data models, and domain utilities."""

from robotics_olp.domain.scene_model.mesh import EdgeData, MeshData, Point3D, Polyline, Triangle
from robotics_olp.domain.scene_model.utils import (
    build_grid_placement,
    merge_edges_list,
    merge_meshes,
    offset_edges,
    offset_mesh,
    transform_edges,
    transform_mesh,
)

__all__ = [
    "MeshData",
    "EdgeData",
    "Point3D",
    "Triangle",
    "Polyline",
    "offset_mesh",
    "offset_edges",
    "merge_meshes",
    "merge_edges_list",
    "transform_mesh",
    "transform_edges",
    "build_grid_placement",
]
