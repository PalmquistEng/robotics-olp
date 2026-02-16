"""B-rep extraction: OCC shape -> domain MeshData / EdgeData."""

from robotics_olp.geometry.brep.extract import mesh_to_boundary_edges, shape_to_edges, shape_to_mesh

__all__ = ["shape_to_mesh", "shape_to_edges", "mesh_to_boundary_edges"]
