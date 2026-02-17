"""
Mesh representation layer: GPU-friendly tessellation with B-Rep mapping.

Critical: face_triangle_ranges maps each face to a (min, max) triangle index range.
Transforms live on ComponentInstance; never bake into mesh.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field, PrivateAttr

from robotics_olp.domain.model.base import StrictBaseModel

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


# (start, end) = triangle indices for that face, half-open [start, end)
FaceTriangleRange = tuple[int, int]


class MeshRepresentation(StrictBaseModel):
    """
    Tessellated mesh with mapping to B-Rep faces.

    - vertices: (N, 3) positions
    - triangles: (M, 3) vertex indices
    - normals: (N, 3) per-vertex normals
    - face_triangle_ranges: one (start, end) per face; face f has triangles [start, end)
    """

    vertices: list[tuple[float, float, float]] = Field(
        default_factory=list, description="Vertex positions (x, y, z)"
    )
    triangles: list[tuple[int, int, int]] = Field(
        default_factory=list, description="Triangle vertex indices (i, j, k)"
    )
    normals: list[tuple[float, float, float]] = Field(
        default_factory=list, description="Per-vertex normals"
    )
    face_triangle_ranges: list[FaceTriangleRange] = Field(
        default_factory=list,
        description="Per face: (min_triangle_index, max_triangle_index) half-open [start, end); index i = BRepModel.faces[i]",
    )

    _triangle_to_face_cache: np.ndarray | None = PrivateAttr(default=None)

    model_config = {"frozen": False}

    def build_triangle_to_face_cache(self) -> None:
        """Build and store (M,) int array: face index per triangle. O(M) once; then O(1) lookups."""
        if np is None:
            raise RuntimeError("numpy required for build_triangle_to_face_cache")
        n_tri = len(self.triangles)
        out = np.empty(n_tri, dtype=np.int32)
        for face_idx, (start, end) in enumerate(self.face_triangle_ranges):
            out[start:end] = face_idx
        self._triangle_to_face_cache = out

    def _ensure_triangle_to_face_cache(self) -> np.ndarray:
        if self._triangle_to_face_cache is None:
            self.build_triangle_to_face_cache()
        return self._triangle_to_face_cache  # type: ignore[return-value]

    def face_index_for_triangle(self, triangle_index: int) -> int:
        """O(1) after build_triangle_to_face_cache(); uses cache, building it if needed."""
        cache = self._ensure_triangle_to_face_cache()
        if 0 <= triangle_index < len(cache):
            return int(cache[triangle_index])
        return -1

    def invalidate_triangle_to_face_cache(self) -> None:
        """Call after mutating triangles or face_triangle_ranges so cache is rebuilt on next use."""
        self._triangle_to_face_cache = None

    def vertex_array(self) -> Any:
        """(N, 3) float array for rendering."""
        if np is None:
            raise RuntimeError("numpy required for vertex_array")
        return np.array(self.vertices, dtype=np.float64)

    def triangle_array(self) -> Any:
        """(M, 3) int array for rendering."""
        if np is None:
            raise RuntimeError("numpy required for triangle_array")
        return np.array(self.triangles, dtype=np.int32)

    def normal_array(self) -> Any:
        """(N, 3) float array for rendering."""
        if np is None:
            raise RuntimeError("numpy required for normal_array")
        return np.array(self.normals, dtype=np.float64)

    def triangle_to_face_array(self) -> Any:
        """(M,) int array: face index per triangle. Uses cache (built once), then O(1) indexing."""
        return self._ensure_triangle_to_face_cache().copy()
