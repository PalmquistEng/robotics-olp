"""Lightweight mesh and edge data for scene-level geometry operations.

``MeshData`` and ``EdgeData`` are *scene geometry* containers used during
shape extraction (``geometry.brep.extract``), spatial utilities (offset,
merge, transform, grid placement), and preview rendering of raw
tessellations.

These are **not** the product-model mesh — see
``domain.model.mesh_model.MeshRepresentation`` for the GPU-friendly
tessellation with per-face triangle ranges used by ``PartDefinition``.

When to use which
-----------------
* **MeshData / EdgeData** — geometry extraction pipelines, batch
  transform/merge utilities, any code that manipulates raw triangle
  soup without needing B-Rep face mapping.
* **MeshRepresentation** — product model mesh attached to a
  ``PartDefinition``, face-level picking, GPU rendering.
"""

from __future__ import annotations

from pydantic import ConfigDict, Field

from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.core_types import Point3

Point3D = Point3
"""Backward-compatible alias."""

Triangle = tuple[int, int, int]
Polyline = list[Point3]


class MeshData(StrictBaseModel):
    """Triangulated mesh: vertices, normals, triangle indices."""

    model_config = ConfigDict(frozen=False)

    vertices: list[Point3D] = Field(default_factory=list, description="Vertex positions (x, y, z)")
    normals: list[Point3D] = Field(default_factory=list, description="Vertex normals (x, y, z)")
    triangles: list[Triangle] = Field(default_factory=list, description="Triangle indices (i, j, k)")

    def to_dict(self) -> dict[str, list[Point3D] | list[Triangle]]:
        return {"vertices": self.vertices, "normals": self.normals, "triangles": self.triangles}


class EdgeData(StrictBaseModel):
    """B-rep edges as list of polylines (each polyline = list of 3D points)."""

    model_config = ConfigDict(frozen=False)

    polylines: list[Polyline] = Field(default_factory=list, description="One polyline per edge")

    def to_list(self) -> list[Polyline]:
        return self.polylines
