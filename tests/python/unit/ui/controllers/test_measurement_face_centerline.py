"""Unit tests for :func:`face_axis_centerline`.

Covers the axial-extent helper used by the axis-to-axis measurement
center-line render path. Uses synthetic ``BRepModel`` fixtures so we
don't need an OCC round-trip to exercise the projection + padding
logic.
"""

from __future__ import annotations

import numpy as np

from robotics_olp.domain.model.brep_model import (
    BRepModel,
    CurveType,
    Edge,
    Face,
    SurfaceType,
)
from robotics_olp.ui.controllers.measurement_face_centerline import (
    centerlines_for_axis_to_axis,
    face_axis_centerline,
)

_IDENTITY = np.eye(4)


def _cylinder_brep(
    face_idx: int = 0,
    *,
    bottom_z: float = 0.0,
    top_z: float = 10.0,
    radius: float = 3.0,
    segments: int = 16,
) -> BRepModel:
    """Synthetic cylindrical face flanked by two circular rim edges.

    The rim edges are sampled as polylines at ``z = bottom_z`` and
    ``z = top_z``; both carry ``adjacent_face_indices=[face_idx]`` so
    the axial-extent pass picks them up.
    """
    face = Face(occ_index=0, surface_type=SurfaceType.CYLINDER, radius=radius)
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    bottom_polyline = [
        (float(radius * np.cos(a)), float(radius * np.sin(a)), bottom_z)
        for a in angles
    ]
    top_polyline = [
        (float(radius * np.cos(a)), float(radius * np.sin(a)), top_z)
        for a in angles
    ]
    bottom_edge = Edge(
        occ_index=0,
        polyline=bottom_polyline,
        curve_type=CurveType.CIRCLE,
        adjacent_face_indices=[face_idx],
    )
    top_edge = Edge(
        occ_index=1,
        polyline=top_polyline,
        curve_type=CurveType.CIRCLE,
        adjacent_face_indices=[face_idx],
    )
    return BRepModel(faces=[face], edges=[bottom_edge, top_edge])


def test_face_axis_centerline_spans_rim_range_with_pad() -> None:
    brep = _cylinder_brep(bottom_z=0.0, top_z=10.0)
    p_lo, p_hi = face_axis_centerline(
        brep,
        face_local_idx=0,
        axis_point_world=(0.0, 0.0, 0.0),
        axis_dir_world=(0.0, 0.0, 1.0),
        world_matrix=_IDENTITY,
        overshoot_factor=0.1,
    )
    # Z extent is [0, 10] padded ±1.0 → [-1, 11].
    assert p_lo[2] < 0.0
    assert p_hi[2] > 10.0
    assert p_hi[2] - p_lo[2] == 12.0
    assert p_lo[0] == 0.0 and p_lo[1] == 0.0
    assert p_hi[0] == 0.0 and p_hi[1] == 0.0


def test_face_axis_centerline_respects_world_translation() -> None:
    brep = _cylinder_brep(bottom_z=0.0, top_z=4.0)
    tr = np.eye(4)
    tr[0, 3] = 20.0
    tr[2, 3] = 100.0
    p_lo, p_hi = face_axis_centerline(
        brep,
        face_local_idx=0,
        # Axis reference expressed in world space (matches how the
        # mixin feeds already-transformed FaceSurfaceInfo data).
        axis_point_world=(20.0, 0.0, 100.0),
        axis_dir_world=(0.0, 0.0, 1.0),
        world_matrix=tr,
        overshoot_factor=0.0,
    )
    assert p_lo == (20.0, 0.0, 100.0)
    assert p_hi == (20.0, 0.0, 104.0)


def test_face_axis_centerline_projects_oblique_axis() -> None:
    brep = _cylinder_brep(bottom_z=-2.0, top_z=2.0)
    # Non-unit axis direction — helper renormalises.
    p_lo, p_hi = face_axis_centerline(
        brep,
        face_local_idx=0,
        axis_point_world=(0.0, 0.0, 0.0),
        axis_dir_world=(0.0, 0.0, 7.0),
        world_matrix=_IDENTITY,
        overshoot_factor=0.0,
    )
    assert p_lo[2] == -2.0
    assert p_hi[2] == 2.0


def test_face_axis_centerline_returns_none_for_zero_direction() -> None:
    brep = _cylinder_brep()
    assert face_axis_centerline(
        brep,
        face_local_idx=0,
        axis_point_world=(0.0, 0.0, 0.0),
        axis_dir_world=(0.0, 0.0, 0.0),
        world_matrix=_IDENTITY,
    ) is None


def test_face_axis_centerline_returns_none_when_no_adjacent_edges() -> None:
    brep = _cylinder_brep()
    # Query for a face index no edge references.
    assert face_axis_centerline(
        brep,
        face_local_idx=99,
        axis_point_world=(0.0, 0.0, 0.0),
        axis_dir_world=(0.0, 0.0, 1.0),
        world_matrix=_IDENTITY,
    ) is None


def test_face_axis_centerline_ignores_non_adjacent_edges() -> None:
    brep = _cylinder_brep(bottom_z=0.0, top_z=5.0)
    # Stray far-away edge belonging to a different face.
    far_edge = Edge(
        occ_index=2,
        polyline=[(0.0, 0.0, 1000.0), (0.0, 0.0, 1001.0)],
        curve_type=CurveType.LINE,
        adjacent_face_indices=[42],
    )
    brep.edges.append(far_edge)
    p_lo, p_hi = face_axis_centerline(
        brep,
        face_local_idx=0,
        axis_point_world=(0.0, 0.0, 0.0),
        axis_dir_world=(0.0, 0.0, 1.0),
        world_matrix=_IDENTITY,
        overshoot_factor=0.0,
    )
    # The far_edge must not leak into the extent.
    assert p_lo[2] == 0.0
    assert p_hi[2] == 5.0


def test_face_axis_centerline_must_include_widens_range() -> None:
    """Dim foot outside the rim extent should widen the segment.

    Classic perpendicular-bores case: face rim lives in z∈[0, 5] but
    the axis-to-axis foot sits at z=50 on the extended axis. The
    returned segment must reach z=50 (plus overshoot pad), otherwise
    the dot-dash center line visually detaches from the dim.
    """
    brep = _cylinder_brep(bottom_z=0.0, top_z=5.0)
    p_lo, p_hi = face_axis_centerline(
        brep,
        face_local_idx=0,
        axis_point_world=(0.0, 0.0, 0.0),
        axis_dir_world=(0.0, 0.0, 1.0),
        world_matrix=_IDENTITY,
        overshoot_factor=0.0,
        must_include_world=((0.0, 0.0, 50.0),),
    )
    assert p_lo[2] == 0.0
    assert p_hi[2] == 50.0


def test_face_axis_centerline_must_include_extends_behind_origin() -> None:
    """Foot behind the face's axial origin should widen the low end."""
    brep = _cylinder_brep(bottom_z=0.0, top_z=5.0)
    p_lo, p_hi = face_axis_centerline(
        brep,
        face_local_idx=0,
        axis_point_world=(0.0, 0.0, 0.0),
        axis_dir_world=(0.0, 0.0, 1.0),
        world_matrix=_IDENTITY,
        overshoot_factor=0.0,
        must_include_world=((0.0, 0.0, -12.0),),
    )
    assert p_lo[2] == -12.0
    assert p_hi[2] == 5.0


def test_face_axis_centerline_must_include_inside_does_not_shrink() -> None:
    """Foot already inside the rim extent must leave the range unchanged."""
    brep = _cylinder_brep(bottom_z=0.0, top_z=10.0)
    p_lo, p_hi = face_axis_centerline(
        brep,
        face_local_idx=0,
        axis_point_world=(0.0, 0.0, 0.0),
        axis_dir_world=(0.0, 0.0, 1.0),
        world_matrix=_IDENTITY,
        overshoot_factor=0.0,
        must_include_world=((0.0, 0.0, 3.5),),
    )
    assert p_lo[2] == 0.0
    assert p_hi[2] == 10.0


def test_centerlines_for_axis_to_axis_share_overshoot() -> None:
    """Two bores with very different lengths must overshoot by the same mm.

    Drafting convention: the part of each center line that sticks out
    past its face extent should be visually consistent so neither side
    looks "stubby" next to the other. The shared overshoot is derived
    from the *longer* of the two raw spans.
    """
    from uuid import uuid4

    from robotics_olp.domain.model.selection import PickMode, PickResult
    from robotics_olp.ui.widgets.measurement_panel_state import FaceSurfaceInfo

    short_brep = _cylinder_brep(face_idx=0, bottom_z=0.0, top_z=5.0)
    long_brep = _cylinder_brep(face_idx=0, bottom_z=0.0, top_z=50.0)

    short_id, long_id = uuid4(), uuid4()

    class _Part:
        def __init__(self, brep: BRepModel) -> None:
            self.brep = brep

    class _Stub:
        def __init__(self, brep: BRepModel) -> None:
            self.part = _Part(brep)

    instances = {
        short_id: _Stub(short_brep),
        long_id: _Stub(long_brep),
    }

    def find_instance(uid):
        return instances.get(uid)

    def resolve(_part, face_idx):
        return face_idx

    def mat_for(_inst):
        return _IDENTITY

    ref1 = PickResult(
        mode=PickMode.FACE, instance_id=short_id, face_index=0,
    )
    ref2 = PickResult(
        mode=PickMode.FACE, instance_id=long_id, face_index=0,
    )
    face1 = FaceSurfaceInfo(
        surface_type=SurfaceType.CYLINDER,
        axis_point=(0.0, 0.0, 0.0), axis_dir=(0.0, 0.0, 1.0),
    )
    face2 = FaceSurfaceInfo(
        surface_type=SurfaceType.CYLINDER,
        axis_point=(100.0, 0.0, 0.0), axis_dir=(0.0, 0.0, 1.0),
    )
    segs = centerlines_for_axis_to_axis(
        ref1, ref2, face1, face2, find_instance, resolve, mat_for,
    )
    assert len(segs) == 2
    # Short bore raw span = 5, long bore raw span = 50. Shared pad =
    # 10 % × max(5, 50) = 5 on each end. Both segments should be
    # exactly 10 mm longer than their raw face extent.
    (a1, b1), (a2, b2) = segs
    short_len = b1[2] - a1[2]
    long_len = b2[2] - a2[2]
    assert short_len == 5.0 + 2 * 5.0     # 5 + 2·shared_pad
    assert long_len == 50.0 + 2 * 5.0
    # Crucial invariant — equal overshoot on each end:
    assert a1[2] == 0.0 - 5.0
    assert a2[2] == 0.0 - 5.0
    assert b1[2] == 5.0 + 5.0
    assert b2[2] == 50.0 + 5.0


def test_face_axis_centerline_min_span_fallback() -> None:
    # All edge polyline points share the same axial coord (t_min == t_max).
    face = Face(occ_index=0, surface_type=SurfaceType.CYLINDER, radius=2.0)
    flat_edge = Edge(
        occ_index=0,
        polyline=[(2.0, 0.0, 5.0), (0.0, 2.0, 5.0), (-2.0, 0.0, 5.0)],
        curve_type=CurveType.CIRCLE,
        adjacent_face_indices=[0],
    )
    brep = BRepModel(faces=[face], edges=[flat_edge])
    p_lo, p_hi = face_axis_centerline(
        brep,
        face_local_idx=0,
        axis_point_world=(0.0, 0.0, 0.0),
        axis_dir_world=(0.0, 0.0, 1.0),
        world_matrix=_IDENTITY,
        overshoot_factor=0.0,
        min_span_mm=2.0,
    )
    # Min span 2 → ±1 around t=5.
    assert p_lo[2] == 4.0
    assert p_hi[2] == 6.0
