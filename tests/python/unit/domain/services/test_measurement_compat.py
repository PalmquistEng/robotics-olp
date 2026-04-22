"""Unit tests for :mod:`robotics_olp.domain.services.measurement_compat`.

Covers the pure pair classifier used by the measurement commit path:

* :func:`classify_pick` — per-pick kind derivation (vertex / POI /
  edge / planar / axis / curved).
* :func:`classify_pair` — supported pairs map to the right
  :class:`MeasurementCombo`; unsupported pairs carry a non-empty
  rejection ``reason`` for the status-bar toast.

All tests are pure Python (no Qt / OCC) — the classifier only needs
:class:`PickResult` (simple Pydantic model) and :class:`SurfaceType`
(enum).
"""

from __future__ import annotations

from uuid import uuid4

from robotics_olp.domain.model.brep_model import SurfaceType
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.domain.services.measurement_compat import (
    MeasurementCombo,
    PickKind,
    classify_pair,
    classify_pick,
)


def _pick(
    mode: PickMode,
    *,
    face_index: int | None = None,
    edge_index: int | None = None,
    vertex_index: int | None = None,
    source_face_index: int | None = None,
    instance_id: object | None = None,
) -> PickResult:
    """Minimal :class:`PickResult` for classifier tests."""
    return PickResult(
        mode=mode,
        instance_id=instance_id if instance_id is not None else uuid4(),
        face_index=face_index,
        edge_index=edge_index,
        vertex_index=vertex_index,
        source_face_index=source_face_index,
    )


# ---------------------------------------------------------------------------
# classify_pick
# ---------------------------------------------------------------------------


class TestClassifyPickSingle:
    def test_vertex_is_point(self) -> None:
        assert classify_pick(_pick(PickMode.VERTEX, vertex_index=0)) == PickKind.POINT

    def test_poi_is_point(self) -> None:
        # POI surface type is ignored — POIs are always single points.
        assert classify_pick(_pick(PickMode.POI)) == PickKind.POINT
        assert (
            classify_pick(_pick(PickMode.POI), SurfaceType.CYLINDER) == PickKind.POINT
        )

    def test_edge_is_edge(self) -> None:
        assert classify_pick(_pick(PickMode.EDGE, edge_index=0)) == PickKind.EDGE

    def test_instance_is_unknown(self) -> None:
        assert classify_pick(_pick(PickMode.INSTANCE)) == PickKind.UNKNOWN

    def test_face_plane_is_planar(self) -> None:
        assert (
            classify_pick(_pick(PickMode.FACE, face_index=0), SurfaceType.PLANE)
            == PickKind.PLANAR_FACE
        )

    def test_face_cylinder_is_axis(self) -> None:
        assert (
            classify_pick(_pick(PickMode.FACE, face_index=0), SurfaceType.CYLINDER)
            == PickKind.AXIS_FACE
        )

    def test_face_cone_is_axis(self) -> None:
        assert (
            classify_pick(_pick(PickMode.FACE, face_index=0), SurfaceType.CONE)
            == PickKind.AXIS_FACE
        )

    def test_face_sphere_is_curved(self) -> None:
        assert (
            classify_pick(_pick(PickMode.FACE, face_index=0), SurfaceType.SPHERE)
            == PickKind.CURVED_FACE
        )

    def test_face_torus_is_curved(self) -> None:
        assert (
            classify_pick(_pick(PickMode.FACE, face_index=0), SurfaceType.TORUS)
            == PickKind.CURVED_FACE
        )

    def test_face_spline_is_curved(self) -> None:
        assert (
            classify_pick(_pick(PickMode.FACE, face_index=0), SurfaceType.BSPLINE)
            == PickKind.CURVED_FACE
        )

    def test_face_without_surface_type_is_curved(self) -> None:
        # Conservative: an unresolved FACE pick is treated as curved so
        # the pair classifier rejects it instead of falling back to
        # silent point-to-point distance.
        assert (
            classify_pick(_pick(PickMode.FACE, face_index=0), None)
            == PickKind.CURVED_FACE
        )


# ---------------------------------------------------------------------------
# classify_pair — supported combos
# ---------------------------------------------------------------------------


class TestClassifyPairSupported:
    def test_point_point(self) -> None:
        a = _pick(PickMode.VERTEX, vertex_index=0)
        b = _pick(PickMode.POI)
        d = classify_pair(a, b)
        assert d.supported
        assert d.combo == MeasurementCombo.POINT_POINT
        assert d.reason == ""

    def test_point_edge_either_order(self) -> None:
        p = _pick(PickMode.VERTEX, vertex_index=0)
        e = _pick(PickMode.EDGE, edge_index=0)
        for ref1, ref2 in [(p, e), (e, p)]:
            d = classify_pair(ref1, ref2)
            assert d.supported
            assert d.combo == MeasurementCombo.POINT_EDGE

    def test_point_planar_face(self) -> None:
        p = _pick(PickMode.VERTEX, vertex_index=0)
        f = _pick(PickMode.FACE, face_index=0)
        d = classify_pair(p, f, None, SurfaceType.PLANE)
        assert d.supported
        assert d.combo == MeasurementCombo.POINT_PLANAR_FACE

    def test_poi_planar_face(self) -> None:
        p = _pick(PickMode.POI)
        f = _pick(PickMode.FACE, face_index=0)
        d = classify_pair(p, f, None, SurfaceType.PLANE)
        assert d.supported
        assert d.combo == MeasurementCombo.POINT_PLANAR_FACE

    def test_edge_edge(self) -> None:
        e1 = _pick(PickMode.EDGE, edge_index=0)
        e2 = _pick(PickMode.EDGE, edge_index=1)
        d = classify_pair(e1, e2)
        assert d.supported
        assert d.combo == MeasurementCombo.EDGE_EDGE

    def test_planar_planar(self) -> None:
        f1 = _pick(PickMode.FACE, face_index=0)
        f2 = _pick(PickMode.FACE, face_index=1)
        d = classify_pair(f1, f2, SurfaceType.PLANE, SurfaceType.PLANE)
        assert d.supported
        assert d.combo == MeasurementCombo.PLANAR_PLANAR

    def test_axis_axis_cylinder_cylinder(self) -> None:
        f1 = _pick(PickMode.FACE, face_index=0)
        f2 = _pick(PickMode.FACE, face_index=1)
        d = classify_pair(f1, f2, SurfaceType.CYLINDER, SurfaceType.CYLINDER)
        assert d.supported
        assert d.combo == MeasurementCombo.AXIS_AXIS

    def test_axis_axis_cone_cylinder(self) -> None:
        # Cone + Cylinder both expose an axis; axis-to-axis still applies.
        f1 = _pick(PickMode.FACE, face_index=0)
        f2 = _pick(PickMode.FACE, face_index=1)
        d = classify_pair(f1, f2, SurfaceType.CONE, SurfaceType.CYLINDER)
        assert d.supported
        assert d.combo == MeasurementCombo.AXIS_AXIS


# ---------------------------------------------------------------------------
# classify_pair — rejected combos
# ---------------------------------------------------------------------------


class TestClassifyPairRejected:
    def test_point_cylinder_rejected(self) -> None:
        p = _pick(PickMode.VERTEX, vertex_index=0)
        f = _pick(PickMode.FACE, face_index=0)
        d = classify_pair(p, f, None, SurfaceType.CYLINDER)
        assert not d.supported
        assert d.combo == MeasurementCombo.UNSUPPORTED
        assert "point" in d.reason.lower()
        assert "cylindrical" in d.reason.lower()

    def test_point_sphere_rejected(self) -> None:
        p = _pick(PickMode.POI)
        f = _pick(PickMode.FACE, face_index=0)
        d = classify_pair(p, f, None, SurfaceType.SPHERE)
        assert not d.supported
        assert "curved" in d.reason.lower()

    def test_edge_planar_rejected(self) -> None:
        e = _pick(PickMode.EDGE, edge_index=0)
        f = _pick(PickMode.FACE, face_index=0)
        d = classify_pair(e, f, None, SurfaceType.PLANE)
        assert not d.supported
        assert "edge" in d.reason.lower()
        assert "planar" in d.reason.lower()

    def test_edge_cylinder_rejected(self) -> None:
        e = _pick(PickMode.EDGE, edge_index=0)
        f = _pick(PickMode.FACE, face_index=0)
        d = classify_pair(e, f, None, SurfaceType.CYLINDER)
        assert not d.supported
        assert d.reason != ""

    def test_planar_cylinder_rejected(self) -> None:
        # Mixed face pair that current code doesn't handle cleanly.
        f1 = _pick(PickMode.FACE, face_index=0)
        f2 = _pick(PickMode.FACE, face_index=1)
        d = classify_pair(f1, f2, SurfaceType.PLANE, SurfaceType.CYLINDER)
        assert not d.supported

    def test_planar_curved_rejected(self) -> None:
        f1 = _pick(PickMode.FACE, face_index=0)
        f2 = _pick(PickMode.FACE, face_index=1)
        d = classify_pair(f1, f2, SurfaceType.PLANE, SurfaceType.SPHERE)
        assert not d.supported

    def test_curved_curved_rejected(self) -> None:
        f1 = _pick(PickMode.FACE, face_index=0)
        f2 = _pick(PickMode.FACE, face_index=1)
        d = classify_pair(f1, f2, SurfaceType.SPHERE, SurfaceType.TORUS)
        assert not d.supported

    def test_axis_curved_rejected(self) -> None:
        f1 = _pick(PickMode.FACE, face_index=0)
        f2 = _pick(PickMode.FACE, face_index=1)
        d = classify_pair(f1, f2, SurfaceType.CYLINDER, SurfaceType.SPHERE)
        assert not d.supported

    def test_axis_planar_rejected(self) -> None:
        f1 = _pick(PickMode.FACE, face_index=0)
        f2 = _pick(PickMode.FACE, face_index=1)
        d = classify_pair(f1, f2, SurfaceType.CYLINDER, SurfaceType.PLANE)
        assert not d.supported

    def test_instance_anything_rejected(self) -> None:
        i = _pick(PickMode.INSTANCE)
        p = _pick(PickMode.VERTEX, vertex_index=0)
        d = classify_pair(i, p)
        assert not d.supported

    def test_rejection_reason_is_symmetric(self) -> None:
        # Same pair reported in either order should produce the same
        # reason string, so the toast reads consistently regardless of
        # click order.
        p = _pick(PickMode.VERTEX, vertex_index=0)
        f = _pick(PickMode.FACE, face_index=0)
        d_ab = classify_pair(p, f, None, SurfaceType.CYLINDER)
        d_ba = classify_pair(f, p, SurfaceType.CYLINDER, None)
        assert d_ab.reason == d_ba.reason


# ---------------------------------------------------------------------------
# classify_pair — pick_kind preservation (ordering vs. combo equivalence)
# ---------------------------------------------------------------------------


class TestClassifyPairOrdering:
    def test_pick_kinds_preserve_call_order(self) -> None:
        p = _pick(PickMode.VERTEX, vertex_index=0)
        e = _pick(PickMode.EDGE, edge_index=0)
        d = classify_pair(p, e)
        assert d.pick_kind1 == PickKind.POINT
        assert d.pick_kind2 == PickKind.EDGE
        d_swapped = classify_pair(e, p)
        assert d_swapped.pick_kind1 == PickKind.EDGE
        assert d_swapped.pick_kind2 == PickKind.POINT
        # Both map to the same combo regardless of order.
        assert d.combo == d_swapped.combo == MeasurementCombo.POINT_EDGE


# ---------------------------------------------------------------------------
# classify_pair — same-face rejection
# ---------------------------------------------------------------------------


class TestClassifyPairSameFaceRejected:
    """Two picks resolving to the *same* face have no meaningful dim."""

    def test_two_arbitrary_points_on_same_planar_face(self) -> None:
        # Two surface-clicks on the same planar face → reject (would
        # otherwise collapse to POINT_PLANAR_FACE with distance 0).
        instance = uuid4()
        f1 = _pick(
            PickMode.FACE, face_index=7, instance_id=instance,
        )
        f2 = _pick(
            PickMode.FACE, face_index=7, instance_id=instance,
        )
        d = classify_pair(f1, f2, SurfaceType.PLANE, SurfaceType.PLANE)
        assert not d.supported
        assert d.combo == MeasurementCombo.UNSUPPORTED
        assert "same face" in d.reason.lower()

    def test_two_arbitrary_points_on_same_cylinder(self) -> None:
        # Same face AXIS_AXIS would otherwise collapse to the same axis.
        instance = uuid4()
        f1 = _pick(
            PickMode.FACE, face_index=3, instance_id=instance,
        )
        f2 = _pick(
            PickMode.FACE, face_index=3, instance_id=instance,
        )
        d = classify_pair(f1, f2, SurfaceType.CYLINDER, SurfaceType.CYLINDER)
        assert not d.supported
        assert "same face" in d.reason.lower()

    def test_face_center_poi_plus_face_click_same_face(self) -> None:
        # POI surface-centre + arbitrary click on the *same* face →
        # reject (same-face path supersedes POINT_PLANAR_FACE).
        instance = uuid4()
        poi = _pick(
            PickMode.POI, source_face_index=2, instance_id=instance,
        )
        f = _pick(
            PickMode.FACE, face_index=2, instance_id=instance,
        )
        d = classify_pair(poi, f, None, SurfaceType.PLANE)
        assert not d.supported
        assert "same face" in d.reason.lower()

    def test_different_faces_same_instance_still_supported(self) -> None:
        # Control: different face indexes on the same instance are
        # supported (standard planar-planar angle / parallel dist).
        instance = uuid4()
        f1 = _pick(
            PickMode.FACE, face_index=1, instance_id=instance,
        )
        f2 = _pick(
            PickMode.FACE, face_index=2, instance_id=instance,
        )
        d = classify_pair(f1, f2, SurfaceType.PLANE, SurfaceType.PLANE)
        assert d.supported
        assert d.combo == MeasurementCombo.PLANAR_PLANAR

    def test_same_face_index_different_instances_still_supported(
        self,
    ) -> None:
        # Control: same face index on two different instances (e.g.
        # the same STEP imported twice) must NOT be treated as the
        # same face — they're distinct faces in world space.
        f1 = _pick(
            PickMode.FACE, face_index=5, instance_id=uuid4(),
        )
        f2 = _pick(
            PickMode.FACE, face_index=5, instance_id=uuid4(),
        )
        d = classify_pair(f1, f2, SurfaceType.PLANE, SurfaceType.PLANE)
        assert d.supported
        assert d.combo == MeasurementCombo.PLANAR_PLANAR

    def test_edge_on_face_not_considered_same_face(self) -> None:
        # Edges (even face-boundary edges) are classified by their
        # edge_index; same-face rule should only fire for FACE / POI
        # face-centre picks.
        instance = uuid4()
        e = _pick(
            PickMode.EDGE, edge_index=0, instance_id=instance,
        )
        f = _pick(
            PickMode.FACE, face_index=0, instance_id=instance,
        )
        d = classify_pair(e, f, None, SurfaceType.CYLINDER)
        # Still rejected, but for the edge-vs-cylinder reason — NOT
        # the same-face reason — so the toast stays accurate.
        assert not d.supported
        assert "same face" not in d.reason.lower()
