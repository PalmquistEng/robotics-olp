"""Derive a face's axial center-line segment in world space.

Used by the axis-to-axis distance dim so each cylindrical / conical
face gets a visible "bore axis" line that extends slightly past the
face extent. No OCC dependency — we work off the BRep face's adjacent
edges (already tessellated into polylines during import) and project
each polyline vertex onto the face axis.

Keeping the helper standalone means the axis extent can be unit-tested
with synthetic ``BRepModel`` fixtures without spinning up a viewer.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import BRepModel
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.ui.controllers.measurement_face_anchors import is_axis_face
from robotics_olp.ui.controllers.measurement_geometry import transform_point
from robotics_olp.ui.widgets.measurement_panel_state import FaceSurfaceInfo


def face_axis_centerline(
    brep: BRepModel,
    face_local_idx: int,
    axis_point_world: Point3,
    axis_dir_world: Point3,
    world_matrix: np.ndarray,
    *,
    overshoot_factor: float = 0.1,
    min_span_mm: float = 1.0,
    must_include_world: Iterable[Point3] = (),
) -> tuple[Point3, Point3] | None:
    """Two world points spanning *face_local_idx*'s axial extent.

    We iterate every edge whose ``adjacent_face_indices`` includes the
    face, transform each polyline vertex to world, project it onto
    ``axis_point_world + t · axis_dir_world``, and take ``[t_min, t_max]``.
    Any *must_include_world* point is projected onto the same axis and
    the range is widened to include it — this is how axis-to-axis dims
    keep the center line reaching the dim foot even when two cylinders
    are nearly perpendicular and the foot sits far outside the face's
    own axial extent. The returned segment is that range padded by
    *overshoot_factor* on each side (drafting convention).

    Returns ``None`` when the axis direction is zero-length or no
    polyline points could be projected (degenerate face or an axis
    that never got populated). The caller should fall back to not
    rendering a center line rather than guessing.
    """
    u = np.asarray(axis_dir_world, dtype=np.float64)
    u_len = float(np.linalg.norm(u))
    if u_len < 1e-12:
        return None
    u /= u_len
    origin = np.asarray(axis_point_world, dtype=np.float64)

    t_min: float | None = None
    t_max: float | None = None

    def _widen(t: float) -> None:
        nonlocal t_min, t_max
        t_min = t if t_min is None or t < t_min else t_min
        t_max = t if t_max is None or t > t_max else t_max

    for edge in brep.edges:
        if face_local_idx not in edge.adjacent_face_indices:
            continue
        for p_local in edge.polyline or ():
            p_world = transform_point(p_local, world_matrix)
            v = np.asarray(p_world, dtype=np.float64) - origin
            _widen(float(np.dot(v, u)))

    if t_min is None or t_max is None:
        return None

    # Dim-foot inclusion: the axis-to-axis closest-point-on-axis may
    # lie outside the face range (classic case: two perpendicular
    # holes). Widen first, then apply overshoot pad so the final
    # segment overshoots the foot as well.
    for p in must_include_world:
        v = np.asarray(p, dtype=np.float64) - origin
        _widen(float(np.dot(v, u)))

    span = t_max - t_min
    if span < 1e-9:
        # Degenerate (e.g. no incident edges projected distinct params) —
        # give the caller a visible stub centred on the projected points.
        half = 0.5 * max(min_span_mm, 1.0)
        t_min -= half
        t_max += half
        span = t_max - t_min
    # Honour a caller-requested zero overshoot exactly; only clamp to a
    # small visible floor when the caller did ask for some padding but
    # the span is so tiny that the multiplication underflows useful
    # drafting overshoot.
    pad = overshoot_factor * span
    if overshoot_factor > 0.0:
        pad = max(pad, 1e-6)
    t_lo = t_min - pad
    t_hi = t_max + pad

    p_lo = origin + t_lo * u
    p_hi = origin + t_hi * u
    return (
        (float(p_lo[0]), float(p_lo[1]), float(p_lo[2])),
        (float(p_hi[0]), float(p_hi[1]), float(p_hi[2])),
    )


def _face_centerline_for_pick(
    pick: PickResult,
    face_info: FaceSurfaceInfo | None,
    find_instance,  # Callable[[UUID], ComponentInstance | None]
    resolve_brep_face_index,  # Callable[[Part, int], int | None]
    world_matrix_for,  # Callable[[ComponentInstance], np.ndarray]
    *,
    must_include_world: Iterable[Point3] = (),
    overshoot_factor: float = 0.1,
) -> tuple[Point3, Point3] | None:
    if (
        pick.mode != PickMode.FACE
        or pick.face_index is None
        or not is_axis_face(face_info)
        or face_info is None
        or face_info.axis_point is None
        or face_info.axis_dir is None
    ):
        return None
    inst = find_instance(pick.instance_id)
    if inst is None:
        return None
    brep = getattr(inst.part, "brep", None)
    if brep is None:
        return None
    fi = resolve_brep_face_index(inst.part, pick.face_index)
    if fi is None:
        return None
    mat = world_matrix_for(inst)
    return face_axis_centerline(
        brep, fi, face_info.axis_point, face_info.axis_dir, mat,
        overshoot_factor=overshoot_factor,
        must_include_world=must_include_world,
    )


def _pad_segment_mm(
    seg: tuple[Point3, Point3], pad_mm: float,
) -> tuple[Point3, Point3]:
    """Extend *seg* by *pad_mm* at **both** ends along its own direction.

    Used to apply the shared axis-to-axis overshoot so two bores of
    different lengths still overshoot the dim feet by the same amount.
    Returns *seg* unchanged when *pad_mm* ≤ 0 or the segment is
    degenerate (zero-length, nothing to pad along).
    """
    if pad_mm <= 0.0:
        return seg
    a = np.asarray(seg[0], dtype=np.float64)
    b = np.asarray(seg[1], dtype=np.float64)
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1e-12:
        return seg
    u = d / length
    a2 = a - pad_mm * u
    b2 = b + pad_mm * u
    return (
        (float(a2[0]), float(a2[1]), float(a2[2])),
        (float(b2[0]), float(b2[1]), float(b2[2])),
    )


# Overshoot applied past each dim foot when drawing the two axis
# center lines. Expressed as a fraction of the *longer* of the two raw
# face-extent spans so both bores overshoot by the same absolute mm —
# drafting convention, and avoids the "short cylinder has a short
# overshoot, long cylinder has a long overshoot" asymmetry.
_AXIS_TO_AXIS_OVERSHOOT_FACTOR = 0.1


def centerlines_for_axis_to_axis(
    ref1: PickResult,
    ref2: PickResult,
    face1: FaceSurfaceInfo | None,
    face2: FaceSurfaceInfo | None,
    find_instance,
    resolve_brep_face_index,
    world_matrix_for,
    *,
    foot1_world: Point3 | None = None,
    foot2_world: Point3 | None = None,
) -> list[tuple[Point3, Point3]]:
    """Two axis center-line segments for an axis-to-axis dim.

    *foot1_world* / *foot2_world* are the dim's world-space anchor
    points (closest-point-on-axis for each face). When supplied they
    are projected onto the respective axis and the returned segment is
    widened to include them, so the center line always reaches the
    dim even when the two axes are near-perpendicular and the foot
    lands beyond the face extent.

    Both segments are extended past the face extent by the **same**
    absolute overshoot length (``_AXIS_TO_AXIS_OVERSHOOT_FACTOR`` ×
    the larger of the two raw spans). This keeps the "past the dim"
    portion of each center line visually consistent even when the two
    cylinders have very different bore lengths. Returns an empty list
    when neither face is axis-bearing; one or two segments otherwise,
    in ``ref1`` / ``ref2`` order.
    """
    inc1: tuple[Point3, ...] = () if foot1_world is None else (foot1_world,)
    inc2: tuple[Point3, ...] = () if foot2_world is None else (foot2_world,)
    # Two-pass: first compute each segment *without* any overshoot so
    # the raw face-extent spans drive a shared pad distance; then
    # apply that pad symmetrically to both segments.
    seg1_raw = _face_centerline_for_pick(
        ref1, face1, find_instance, resolve_brep_face_index, world_matrix_for,
        must_include_world=inc1, overshoot_factor=0.0,
    )
    seg2_raw = _face_centerline_for_pick(
        ref2, face2, find_instance, resolve_brep_face_index, world_matrix_for,
        must_include_world=inc2, overshoot_factor=0.0,
    )

    def _span_mm(seg: tuple[Point3, Point3] | None) -> float:
        if seg is None:
            return 0.0
        a = np.asarray(seg[0], dtype=np.float64)
        b = np.asarray(seg[1], dtype=np.float64)
        return float(np.linalg.norm(b - a))

    shared_pad_mm = (
        max(_span_mm(seg1_raw), _span_mm(seg2_raw))
        * _AXIS_TO_AXIS_OVERSHOOT_FACTOR
    )

    out: list[tuple[Point3, Point3]] = []
    if seg1_raw is not None:
        out.append(_pad_segment_mm(seg1_raw, shared_pad_mm))
    if seg2_raw is not None:
        out.append(_pad_segment_mm(seg2_raw, shared_pad_mm))
    return out
