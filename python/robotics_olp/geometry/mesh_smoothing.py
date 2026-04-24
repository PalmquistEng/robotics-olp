"""
Crease-aware smooth-shading for mesh-only geometry (STL / glTF / VRML).

The AIS renderer shades B-rep faces by deriving smooth normals from their
underlying parametric surface. Mesh-based formats (STL, glTF, VRML) carry
no surface — the reader produces *surfaceless* faces whose only content is
a :class:`Poly_Triangulation`. With no surface and no per-node normals on
the triangulation, OCC falls back to flat per-triangle shading and every
triangle edge becomes visible — extremely ugly around cylindrical holes
and fillets.

This module rebuilds each triangulation with **crease-aware** per-node
normals using a two-stage algorithm:

1. Vectorised numpy setup — weld coincident vertices (CAD-exported STL
   often has sub-µm float drift that defeats OCC's tight hash-weld),
   compute per-triangle face normals and areas, group triangle-corners
   by welded vertex.
2. Per-vertex greedy clustering (pure-Python lists and floats to keep
   the inner loop out of numpy's per-element overhead). Each incident
   triangle joins the first existing cluster whose *running* normalised
   average is within the crease threshold; otherwise it opens a new
   cluster. One output node is emitted per cluster — corners sharing a
   cluster share a node (smooth shading across them), corners in
   different clusters get different nodes (sharp crease between them).

The *running* average is the critical detail: a chain of normals that
gradually rotates around an edge (e.g. 5 triangles each 20° apart on a
coarsely-tessellated cylinder) stays in one cluster because each new
triangle is compared to a running average that drifts with the chain.
A naïve "compare to global average" approach splits the chain endpoints
and introduces visible shading seams between adjacent triangles.

Exposed helpers:

* :func:`smooth_triangulation_with_creases` — returns a new triangulation
* :func:`smooth_faces_in_shape` — walks every *unique* face in a
  ``TopoDS_Shape`` (deduplicated by underlying ``TShape`` so shared
  prototypes aren't re-processed per instance) and swaps its
  triangulation in place.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.gp import gp_Pnt, gp_Vec3f
from OCC.Core.Poly import Poly_Triangle, Poly_Triangulation
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

_log = logging.getLogger(__name__)

# Crease angle (degrees) above which adjacent triangles are treated as
# belonging to *different* smoothing groups. 30° is the standard default
# in 3D-DCC tools and works well for mechanical CAD-exported meshes
# where 45°/90° corners are common but curved holes are tessellated with
# inter-triangle angles well below the threshold.
DEFAULT_CREASE_ANGLE_DEG = 30.0

# Absolute weld tolerance (mm). Covers sub-µm float drift between
# coincident vertices that sneaks past OCC's hash-weld (which uses
# ``Precision::Confusion`` ~ 1e-7). 1e-5 mm is still 100× below any
# practical CAD precision.
WELD_TOL_MM = 1e-5


def _triangulation_to_arrays(
    triangulation: Poly_Triangulation,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(positions[N,3], triangles[M,3])`` as 0-indexed numpy arrays.

    Bulk-copies straight out of OCC's internal arrays via ``to_numpy_array``
    rather than the per-node ``triangulation.Node(i)`` loop; on multi-kNode
    faces this is 100–250× faster and shaves real seconds off the smoothing
    pass for STL/glTF/VRML imports of large assemblies.
    """
    positions = triangulation.MapNodeArray().to_numpy_array().astype(np.float64, copy=False)
    # ``MapTriangleArray`` returns 1-indexed int64 — drop to 0-indexed once.
    tris = triangulation.MapTriangleArray().to_numpy_array() - 1
    return positions, tris


def _weld_indices(positions: np.ndarray, tol_mm: float) -> np.ndarray:
    """Map every input vertex to a canonical welded index via quantization.

    Returns an ``(N,)`` int array where ``out[i]`` is the welded vertex id
    for input vertex ``i``.
    """
    quantized = np.round(positions / tol_mm).astype(np.int64)
    _, inverse = np.unique(quantized, axis=0, return_inverse=True)
    return inverse.astype(np.int64)


def smooth_triangulation_with_creases(
    triangulation: Poly_Triangulation,
    crease_angle_deg: float = DEFAULT_CREASE_ANGLE_DEG,
) -> Poly_Triangulation:
    """Return a new :class:`Poly_Triangulation` with crease-aware smooth normals.

    Same triangle count as the input; node count grows at creases where
    incident triangles fall into multiple smoothing groups. See the
    module docstring for the algorithm and why running-average
    clustering is used instead of a global-average approximation.
    """
    positions, tris = _triangulation_to_arrays(triangulation)
    n_tris = len(tris)
    if n_tris == 0:
        return triangulation

    # --- Vectorised setup -------------------------------------------------

    e1 = positions[tris[:, 1]] - positions[tris[:, 0]]
    e2 = positions[tris[:, 2]] - positions[tris[:, 0]]
    face_n = np.cross(e1, e2)
    face_mag = np.linalg.norm(face_n, axis=1)
    valid_face = face_mag > 1e-20
    face_unit = face_n / np.where(valid_face, face_mag, 1.0)[:, None]
    face_area = face_mag * 0.5

    welded = _weld_indices(positions, WELD_TOL_MM)
    welded_per_corner = welded[tris.flatten()]
    tri_per_corner = np.repeat(np.arange(n_tris, dtype=np.int64), 3)

    # Sort corners by welded id so contiguous ranges belong to the same
    # welded vertex. `boundaries` gives the range [boundaries[g],
    # boundaries[g+1]) of corners for welded-group g.
    order = np.argsort(welded_per_corner, kind="stable")
    sorted_welded = welded_per_corner[order]
    sorted_tri = tri_per_corner[order]
    boundaries = np.concatenate([
        np.array([0], dtype=np.int64),
        np.where(np.diff(sorted_welded) != 0)[0] + 1,
        np.array([len(sorted_welded)], dtype=np.int64),
    ])

    # --- Pure-Python per-vertex clustering --------------------------------
    #
    # The inner loop is in Python on purpose: typical vertex degree is
    # 4–10 so numpy-per-iteration overhead (each ~1-5 µs) dominates
    # real float math (~100 ns). Pulling arrays into flat Python lists
    # up front makes the hot path run at essentially interpreted-float
    # speed, which is ≈ 10× faster than the same code with numpy
    # scalar ops inside.

    face_unit_flat = face_unit.flatten().tolist()
    face_area_list = face_area.tolist()
    sorted_tri_list = sorted_tri.tolist()
    order_list = order.tolist()
    tris_flat_list = tris.flatten().tolist()
    positions_flat_list = positions.flatten().tolist()
    boundaries_list = boundaries.tolist()
    n_groups = len(boundaries_list) - 1

    cos_thresh = math.cos(math.radians(crease_angle_deg))
    # Compare dot²·sign instead of sqrt(mag²)·cos_thresh — cheaper, and
    # the threshold stays positive for crease < 90° which is our only
    # practical range, so the squared test is a clean equivalence.
    cos_thresh_sq = cos_thresh * cos_thresh

    new_positions: list[tuple[float, float, float]] = []
    new_normals: list[tuple[float, float, float]] = []
    corner_to_new = [0] * len(sorted_tri_list)

    for g in range(n_groups):
        start = boundaries_list[g]
        end = boundaries_list[g + 1]

        # Welded-vertex position (any corner at this welded id agrees to
        # WELD_TOL_MM, so the first one is representative).
        orig_vtx = tris_flat_list[order_list[start]]
        base = 3 * orig_vtx
        px = positions_flat_list[base]
        py = positions_flat_list[base + 1]
        pz = positions_flat_list[base + 2]

        # Clusters stored as parallel lists for cache-friendly access.
        # Each cluster's accumulated (area-weighted) normal is
        # (cluster_cx[i], cluster_cy[i], cluster_cz[i]); its members list
        # holds sorted-corner indices for later re-indexing.
        cluster_cx: list[float] = []
        cluster_cy: list[float] = []
        cluster_cz: list[float] = []
        cluster_members: list[list[int]] = []

        for corner_idx in range(start, end):
            tri_idx = sorted_tri_list[corner_idx]
            fni0 = 3 * tri_idx
            fnx = face_unit_flat[fni0]
            fny = face_unit_flat[fni0 + 1]
            fnz = face_unit_flat[fni0 + 2]
            area = face_area_list[tri_idx]

            placed = False
            for ci in range(len(cluster_cx)):
                cx = cluster_cx[ci]
                cy = cluster_cy[ci]
                cz = cluster_cz[ci]
                mag_sq = cx * cx + cy * cy + cz * cz
                if mag_sq < 1e-40:
                    # Degenerate cluster from prior zero-area tri; seed
                    # it with this face.
                    cluster_cx[ci] = fnx * area
                    cluster_cy[ci] = fny * area
                    cluster_cz[ci] = fnz * area
                    cluster_members[ci].append(corner_idx)
                    placed = True
                    break
                dot_times_mag = fnx * cx + fny * cy + fnz * cz
                # dot(fn, cum_unit) >= cos_thresh
                # ⇔ dot_times_mag / sqrt(mag_sq) >= cos_thresh
                # ⇔ dot_times_mag > 0 AND
                #   dot_times_mag² >= cos_thresh² · mag_sq
                if (
                    dot_times_mag > 0.0
                    and dot_times_mag * dot_times_mag >= cos_thresh_sq * mag_sq
                ):
                    cluster_cx[ci] = cx + fnx * area
                    cluster_cy[ci] = cy + fny * area
                    cluster_cz[ci] = cz + fnz * area
                    cluster_members[ci].append(corner_idx)
                    placed = True
                    break
            if not placed:
                cluster_cx.append(fnx * area)
                cluster_cy.append(fny * area)
                cluster_cz.append(fnz * area)
                cluster_members.append([corner_idx])

        # Emit one output node per cluster, all sharing this welded
        # vertex's position.
        for ci in range(len(cluster_cx)):
            cx = cluster_cx[ci]
            cy = cluster_cy[ci]
            cz = cluster_cz[ci]
            mag_sq = cx * cx + cy * cy + cz * cz
            if mag_sq < 1e-40:
                nx, ny, nz = 0.0, 0.0, 1.0
            else:
                inv_mag = 1.0 / math.sqrt(mag_sq)
                nx = cx * inv_mag
                ny = cy * inv_mag
                nz = cz * inv_mag
            new_idx = len(new_positions)
            new_positions.append((px, py, pz))
            new_normals.append((nx, ny, nz))
            for corner_idx in cluster_members[ci]:
                corner_to_new[corner_idx] = new_idx

    # Un-sort: move per-sorted-corner output indices back to the
    # original triangle-corner order so we can reshape to (n_tris, 3).
    corner_to_new_arr = np.asarray(corner_to_new, dtype=np.int64)
    unsorted = np.empty_like(corner_to_new_arr)
    unsorted[order] = corner_to_new_arr
    new_tris = unsorted.reshape(n_tris, 3)

    total_out = len(new_positions)
    out = Poly_Triangulation(total_out, n_tris, False, True)
    for k in range(total_out):
        p = new_positions[k]
        n = new_normals[k]
        out.SetNode(k + 1, gp_Pnt(p[0], p[1], p[2]))
        out.SetNormal(k + 1, gp_Vec3f(n[0], n[1], n[2]))
    for k in range(n_tris):
        a, b, c = new_tris[k]
        out.SetTriangle(k + 1, Poly_Triangle(int(a) + 1, int(b) + 1, int(c) + 1))

    _log.debug(
        "crease-smooth: %d → %d nodes, %d tris (crease=%.0f°)",
        triangulation.NbNodes(), total_out, n_tris, crease_angle_deg,
    )
    return out


def smooth_faces_in_shape(
    shape: TopoDS_Shape,
    crease_angle_deg: float = DEFAULT_CREASE_ANGLE_DEG,
) -> int:
    """Swap every unique face's triangulation in *shape* for a smooth-normal one.

    Uses :class:`TopTools_IndexedMapOfShape` to deduplicate faces by their
    underlying ``TShape`` — important for XCAF hierarchies where a single
    prototype face is referenced by many component instances. Without
    deduplication the same triangulation would be re-smoothed once per
    instance (wasted work, and subtly incorrect because each pass
    re-processes its own output).

    Existing per-node normals (if any) are deliberately overwritten —
    the mesh-format readers that supply them (e.g. VRML, some glTF
    exporters) tend to emit smooth averages across every welded vertex,
    which softens mechanical 90° corners into rounded-cube shading. Our
    crease-aware pass is almost always a visual improvement.

    Returns the number of unique faces actually smoothed.
    """
    mp = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, mp)

    builder = BRep_Builder()
    count = 0
    for i in range(1, mp.Size() + 1):
        face = topods.Face(mp.FindKey(i))
        tri = BRep_Tool.Triangulation(face, TopLoc_Location())
        if tri is not None and tri.NbTriangles() > 0:
            smoothed = smooth_triangulation_with_creases(tri, crease_angle_deg)
            builder.UpdateFace(face, smoothed)
            count += 1
    return count
