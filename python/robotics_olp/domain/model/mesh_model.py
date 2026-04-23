"""Product-model mesh: GPU-friendly tessellation with B-Rep face mapping.

``MeshRepresentation`` is the mesh owned by a ``PartDefinition``.  Its
``face_triangle_ranges`` field maps each B-Rep face to a half-open
``[start, end)`` triangle-index range, enabling face-level picking and
per-face highlighting.

This is **not** the scene-level geometry container — see
``domain.scene_model.mesh.MeshData`` for the lightweight triangle soup
used in extraction pipelines and spatial utilities.

Invariants
----------
* Transforms live on ``ComponentInstance``; never bake into the mesh.
* ``face_triangle_ranges`` indices reference ``triangles`` (not vertices).
"""

from __future__ import annotations

from pydantic import Field, PrivateAttr

from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.core_types import Point3, Vector3
import numpy as np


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

    vertices: list[Point3] = Field(
        default_factory=list, description="Vertex positions (x, y, z)"
    )
    triangles: list[tuple[int, int, int]] = Field(
        default_factory=list, description="Triangle vertex indices (i, j, k)"
    )
    normals: list[Vector3] = Field(
        default_factory=list, description="Per-vertex normals"
    )
    face_triangle_ranges: list[FaceTriangleRange] = Field(
        default_factory=list,
        description="Per face: (min_triangle_index, max_triangle_index) half-open [start, end); index i = BRepModel.faces[i]",
    )

    _triangle_to_face_cache: np.ndarray | None = PrivateAttr(default=None)
    # Geometric-scalar caches. Mesh data is immutable post-load for
    # display purposes, so the property panel (rebuilt on every tree
    # click) can reuse these instead of re-materialising numpy arrays
    # and recomputing O(M) sums per selection on multi-million-triangle
    # parts. ``None`` is a valid bounding-box result (empty mesh), so we
    # use a separate "computed" flag; the scalar caches use ``None``
    # as "not yet computed" since 0.0 is a legitimate value.
    _bounding_box_cache: tuple[Point3, Point3] | None = PrivateAttr(default=None)
    _bounding_box_computed: bool = PrivateAttr(default=False)
    _surface_area_cache: float | None = PrivateAttr(default=None)
    _volume_cache: float | None = PrivateAttr(default=None)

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

    def vertex_array(self) -> np.ndarray:
        """(N, 3) float array for rendering."""
        if np is None:
            raise RuntimeError("numpy required for vertex_array")
        return np.array(self.vertices, dtype=np.float64)

    def triangle_array(self) -> np.ndarray:
        """(M, 3) int array for rendering."""
        if np is None:
            raise RuntimeError("numpy required for triangle_array")
        return np.array(self.triangles, dtype=np.int32)

    def normal_array(self) -> np.ndarray:
        """(N, 3) float array for rendering."""
        if np is None:
            raise RuntimeError("numpy required for normal_array")
        return np.array(self.normals, dtype=np.float64)

    def triangle_to_face_array(self) -> np.ndarray:
        """(M,) int array: face index per triangle. Uses cache (built once), then O(1) indexing."""
        return self._ensure_triangle_to_face_cache().copy()

    # -- Geometric property helpers ------------------------------------------

    def bounding_box(self) -> tuple[Point3, Point3] | None:
        """Axis-aligned bounding box as (min_corner, max_corner), or None if empty."""
        if self._bounding_box_computed:
            return self._bounding_box_cache
        if not self.vertices:
            self._bounding_box_cache = None
            self._bounding_box_computed = True
            return None
        arr = np.array(self.vertices, dtype=np.float64)
        lo = arr.min(axis=0)
        hi = arr.max(axis=0)
        result = (
            (float(lo[0]), float(lo[1]), float(lo[2])),
            (float(hi[0]), float(hi[1]), float(hi[2])),
        )
        self._bounding_box_cache = result
        self._bounding_box_computed = True
        return result

    def surface_area(self) -> float:
        """Total surface area computed from triangles."""
        if self._surface_area_cache is not None:
            return self._surface_area_cache
        if not self.vertices or not self.triangles:
            self._surface_area_cache = 0.0
            return 0.0
        verts = np.array(self.vertices, dtype=np.float64)
        tris = np.array(self.triangles, dtype=np.int32)
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        crosses = np.cross(v1 - v0, v2 - v0)
        area = float(0.5 * np.sum(np.linalg.norm(crosses, axis=1)))
        self._surface_area_cache = area
        return area

    def volume(self) -> float:
        """Signed volume via divergence theorem (accurate for watertight meshes)."""
        if self._volume_cache is not None:
            return self._volume_cache
        if not self.vertices or not self.triangles:
            self._volume_cache = 0.0
            return 0.0
        verts = np.array(self.vertices, dtype=np.float64)
        tris = np.array(self.triangles, dtype=np.int32)
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        vol = float(abs(np.sum(
            v0[:, 0] * (v1[:, 1] * v2[:, 2] - v1[:, 2] * v2[:, 1])
            + v1[:, 0] * (v2[:, 1] * v0[:, 2] - v2[:, 2] * v0[:, 1])
            + v2[:, 0] * (v0[:, 1] * v1[:, 2] - v0[:, 2] * v1[:, 1])
        ) / 6.0))
        self._volume_cache = vol
        return vol

    def center_of_gravity(self) -> Point3 | None:
        """Volume-weighted centroid (COG) in mm. None if empty or zero volume."""
        if not self.vertices or not self.triangles:
            return None
        verts = np.array(self.vertices, dtype=np.float64)
        tris = np.array(self.triangles, dtype=np.int32)
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        signed_vol = (
            v0[:, 0] * (v1[:, 1] * v2[:, 2] - v1[:, 2] * v2[:, 1])
            + v1[:, 0] * (v2[:, 1] * v0[:, 2] - v2[:, 2] * v0[:, 1])
            + v2[:, 0] * (v0[:, 1] * v1[:, 2] - v0[:, 2] * v1[:, 1])
        ) / 6.0
        total_vol = float(np.sum(signed_vol))
        if abs(total_vol) < 1e-15:
            return None
        centroid = (v0 + v1 + v2) / 4.0
        cog = np.sum(centroid * signed_vol[:, np.newaxis], axis=0) / total_vol
        return (float(cog[0]), float(cog[1]), float(cog[2]))
