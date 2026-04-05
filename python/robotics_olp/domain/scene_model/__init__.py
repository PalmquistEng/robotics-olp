"""Scene geometry: lightweight mesh/edge containers and spatial utilities.

This sub-package provides ``MeshData`` and ``EdgeData`` — simple
list-based geometry containers — plus helper functions for offset,
merge, transform, and grid placement.  These are used in the
geometry-extraction pipeline and scene composition layer.

For the product-model mesh with B-Rep face mapping, see
``domain.model.mesh_model.MeshRepresentation``.
"""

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
