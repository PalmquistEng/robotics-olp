"""Special-case anchor resolvers for face-centric measurements.

Three measurement flavours need anchors that the generic pick-anchor
path can't produce on its own:

* **Point-to-plane perpendicular distance** — one pick is a planar FACE,
  the other resolves to a point; we want the perpendicular foot on the
  plane, not the clicked ray-hit.
* **Plane-to-plane perpendicular distance** — two parallel planar FACE
  picks; same as above but the "point" is the click on face 2.
* **Axis-to-axis distance** — two cylindrical / conical FACE picks; we
  want the closest-point pair on the two infinite axes.

These all live here to keep the main anchors mixin close to its 500-line
budget. All three helpers take world-space ``FaceSurfaceInfo`` objects
(already transformed by :func:`resolve_face_surface_info`) plus the
original pick world points, and return a pair of world anchors.
"""

from __future__ import annotations

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import SurfaceType
from robotics_olp.domain.services.face_measurement import (
    closest_points_between_lines,
    point_to_plane_foot,
)
from robotics_olp.ui.widgets.measurement_panel_state import FaceSurfaceInfo

# Coaxial guard tolerances. *Parallel* tolerance compares the magnitude
# of the cross product of the two unit axis directions — below this the
# axes are (anti-)parallel. *Gap* tolerance is the shortest axis-to-axis
# distance in world millimetres; below this a pair of *parallel* axes
# counts as coincident (coaxial). Non-parallel axes with a shortest
# distance of zero are *intersecting*, which is still a meaningful
# geometric relationship and stays committable — hence the split.
_COAXIAL_PARALLEL_TOL = 1e-9
_COAXIAL_GAP_TOL_MM = 1e-6


def is_planar_face(face: FaceSurfaceInfo | None) -> bool:
    """True when *face* is a planar face with a resolved world normal."""
    return (
        face is not None
        and face.surface_type == SurfaceType.PLANE
        and face.plane_normal is not None
    )


def is_axis_face(face: FaceSurfaceInfo | None) -> bool:
    """True when *face* has a resolved axis (cylinder or cone)."""
    return (
        face is not None
        and face.surface_type in (SurfaceType.CYLINDER, SurfaceType.CONE)
        and face.axis_dir is not None
        and face.axis_point is not None
    )


def perpendicular_anchors_point_to_plane(
    plane_pick_point: Point3,
    plane_face: FaceSurfaceInfo,
    off_plane_point: Point3,
) -> tuple[Point3, Point3] | None:
    """Anchors ``(foot_on_plane, off_plane_point)`` for a point-to-plane dim.

    *plane_pick_point* is a world point **on the plane** (typically the
    user's click on the planar face) and *off_plane_point* is the
    non-face anchor (vertex / POI / a click on a different face).
    Returns ``None`` when *plane_face* isn't a planar face with a
    resolved world normal.
    """
    if not is_planar_face(plane_face) or plane_face.plane_normal is None:
        return None
    foot = point_to_plane_foot(
        off_plane_point, plane_pick_point, plane_face.plane_normal,
    )
    return (foot, off_plane_point)


def axis_to_axis_anchors(
    face1: FaceSurfaceInfo, face2: FaceSurfaceInfo,
) -> tuple[Point3, Point3] | None:
    """Closest-point pair on the two face axes (cylinder / cone).

    Returns ``None`` unless both faces expose an axis (see
    :func:`is_axis_face`). For parallel axes the helper projects
    *face2*'s anchor onto *face1*'s axis so the dim still bridges the
    actual parallel separation.
    """
    if not (is_axis_face(face1) and is_axis_face(face2)):
        return None
    if (
        face1.axis_point is None
        or face1.axis_dir is None
        or face2.axis_point is None
        or face2.axis_dir is None
    ):
        return None
    return closest_points_between_lines(
        face1.axis_point, face1.axis_dir,
        face2.axis_point, face2.axis_dir,
    )


def axes_are_coaxial(
    face1: FaceSurfaceInfo | None,
    face2: FaceSurfaceInfo | None,
    *,
    parallel_tol: float = _COAXIAL_PARALLEL_TOL,
    gap_tol_mm: float = _COAXIAL_GAP_TOL_MM,
) -> bool:
    """True iff *face1* and *face2* share the same axis line.

    Coaxial = axes are (anti-)parallel **and** the shortest axis-to-axis
    distance is ≈ 0. Returns ``False`` for:

    * non-axis face pairs (not enough information to decide — caller is
      responsible for filtering to AXIS_AXIS combos first);
    * parallel-but-offset axes (two separate holes on the same wall —
      a real, measurable parallel separation);
    * non-parallel axes that happen to intersect (e.g. cross-drilled
      bores meeting at a point — the shortest axis-to-axis distance is
      zero, but the geometric relationship is meaningful so the commit
      path is allowed to record it as ``0 mm``).

    Kept as a pure function so the commit-path guard can be unit-tested
    without a live controller / viewer.
    """
    if not (is_axis_face(face1) and is_axis_face(face2)):
        return False
    assert face1 is not None and face2 is not None
    assert face1.axis_dir is not None and face2.axis_dir is not None
    d1 = np.asarray(face1.axis_dir, dtype=np.float64)
    d2 = np.asarray(face2.axis_dir, dtype=np.float64)
    n1 = float(np.linalg.norm(d1))
    n2 = float(np.linalg.norm(d2))
    if n1 <= 0.0 or n2 <= 0.0:
        return False
    cross_norm = float(np.linalg.norm(np.cross(d1 / n1, d2 / n2)))
    if cross_norm > parallel_tol:
        return False
    pair = axis_to_axis_anchors(face1, face2)
    if pair is None:
        return False
    a1 = np.asarray(pair[0], dtype=np.float64)
    a2 = np.asarray(pair[1], dtype=np.float64)
    gap = float(np.linalg.norm(a1 - a2))
    return gap <= gap_tol_mm
