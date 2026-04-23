"""Commit paths for distance, angle, and 3-point-angle measurements.

Owns the committed-measurement dict, distance commit (+ angle
delegate for straight non-parallel lines), two-line angle commit,
three-point angle commit, and the "upgrade last vertex–vertex
distance to a 3-point angle" window.
"""

from __future__ import annotations

import logging
import math
from uuid import UUID

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import CurveType
from robotics_olp.domain.model.measurement import (
    Measurement,
    MeasurementMethod,
    MeasurementType,
    MeasurementUnit,
    MeasurementValue,
)
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.domain.services.measurement_compat import MeasurementCombo
from robotics_olp.ui.controllers.measurement_face_anchors import is_planar_face

log = logging.getLogger(__name__)


class MeasurementCommitMixin:
    """Distance + angle + three-point-angle commit paths."""

    def _ensure_committed_measurements(self) -> dict:
        d = getattr(self, "_committed_measurements", None)
        if d is None:
            d = {}
            self._committed_measurements = d
        return d

    def _clear_committed_measurements(self) -> None:
        """Drop all committed measurements (dict + viewer). Called on model load."""
        self._committed_measurements = {}
        precisions = getattr(self, "_measurement_precisions", None)
        if precisions is not None:
            precisions.clear()
        coord_systems = getattr(self, "_measurement_coord_systems", None)
        if coord_systems is not None:
            coord_systems.clear()
        if hasattr(self._viewer, "clear_measurements"):
            self._viewer.clear_measurements()

    def _clear_unpinned_committed_measurements(self) -> None:
        """Remove committed dims not in ``_pinned_measurement_ids``."""
        pinned: set[UUID] | None = getattr(self, "_pinned_measurement_ids", None)
        committed = self._ensure_committed_measurements()
        # Close 3-point-angle promote window if its target is about to go.
        candidate = getattr(self, "_three_point_angle_candidate", None)
        if candidate is not None:
            stored_id = candidate[0]
            if not pinned or stored_id not in pinned:
                self._three_point_angle_candidate = None
        if not pinned:
            self._clear_committed_measurements()
            return
        viewer = self._viewer
        precisions = getattr(self, "_measurement_precisions", None)
        coord_systems = getattr(self, "_measurement_coord_systems", None)
        for mid in list(committed.keys()):
            if mid in pinned:
                continue
            committed.pop(mid, None)
            if precisions is not None:
                precisions.pop(mid, None)
            if coord_systems is not None:
                coord_systems.pop(mid, None)
            remove = getattr(viewer, "remove_measurement", None)
            if remove is not None:
                remove(mid)

    def _clear_three_point_angle_candidate(self) -> None:
        """Drop the "promote to 3-point angle" window, if any."""
        if getattr(self, "_three_point_angle_candidate", None) is not None:
            self._three_point_angle_candidate = None

    def _set_three_point_angle_candidate_if_applicable(
        self,
        ref1: PickResult,
        world1: Point3,
        ref2: PickResult,
        world2: Point3,
        measurement_id: UUID,
    ) -> None:
        """Mark the just-committed distance as eligible for 3-point upgrade.

        Only vertex-or-POI pairs qualify (see :meth:`_is_point_pick`):
        if either anchor involves an edge or a face, the candidate
        window is closed and the next click starts a fresh measurement.
        On an eligible pair, the next vertex / POI pick promotes the
        distance into a 3-point angle with *ref2* as apex.
        """
        if self._is_point_pick(ref1) and self._is_point_pick(ref2):
            self._three_point_angle_candidate = (
                measurement_id, ref1, world1, ref2, world2,
            )
        else:
            self._clear_three_point_angle_candidate()

    def _format_angle_label(
        self, value_deg: float, method: MeasurementMethod,  # noqa: ARG002
    ) -> str:
        """Format an angle label at commit time using the panel default.

        No "MIN:" / "MAX:" prefix — the arc geometry already encodes it.
        Per-measurement precision overrides are applied later via
        :meth:`MeasurementPanelActionsMixin._apply_measurement_method`.
        """
        decimals = getattr(self, "_measurement_panel_precision", None)
        d = max(0, min(8, int(decimals))) if decimals is not None else 2
        return f"{float(value_deg):.{d}f}\u00b0"

    def _try_commit_angle_measurement(
        self, ref1: PickResult, ref2: PickResult,
    ) -> Measurement | None:
        """Commit an ANGLE dim when the pair qualifies.

        Tried in order: two straight non-parallel line edges (arc between
        the lines); two planar FACE picks with non-parallel normals
        (dihedral-style angle between the faces). Returns ``None`` for
        any other pair so the caller falls back to the distance pipeline.
        """
        line_angle = self._try_commit_line_line_angle(ref1, ref2)
        if line_angle is not None:
            return line_angle
        return self._try_commit_face_face_angle(ref1, ref2)

    def _try_commit_line_line_angle(
        self, ref1: PickResult, ref2: PickResult,
    ) -> Measurement | None:
        """Angle path for two straight-line edge picks."""
        resolved1 = self._resolve_edge_for_pick(ref1)
        resolved2 = self._resolve_edge_for_pick(ref2)
        if resolved1 is None or resolved2 is None:
            return None
        edge1, mat1 = resolved1
        edge2, mat2 = resolved2
        if (
            getattr(edge1, "curve_type", None) != CurveType.LINE
            or getattr(edge2, "curve_type", None) != CurveType.LINE
        ):
            return None
        hint1 = self._edge_seed_world_point(ref1)
        hint2 = self._edge_seed_world_point(ref2)
        if hint1 is None or hint2 is None:
            return None
        from robotics_olp.domain.services.line_angle import line_angle_info
        info = line_angle_info(edge1, mat1, hint1, edge2, mat2, hint2)
        if info is None:
            return None
        return self._commit_angle_measurement(ref1, ref2, info, hint1, hint2)

    def _try_commit_face_face_angle(
        self, ref1: PickResult, ref2: PickResult,
    ) -> Measurement | None:
        """Angle path for two planar FACE picks with non-parallel normals.

        The arc visual reuses :meth:`_commit_angle_measurement`: each
        plane contributes a pick-point + outward-normal ray,
        :func:`plane_angle_info` resolves the apex, and the user's
        clicks double as extension-line anchors.
        """
        if ref1.mode != PickMode.FACE or ref2.mode != PickMode.FACE:
            return None
        face1 = self._face_surface_world(ref1)
        face2 = self._face_surface_world(ref2)
        if not (is_planar_face(face1) and is_planar_face(face2)):
            return None
        inst1 = self._find_instance(ref1.instance_id)
        inst2 = self._find_instance(ref2.instance_id)
        if inst1 is None or inst2 is None:
            return None
        hint1 = self._pick_anchor_world(inst1, ref1)
        hint2 = self._pick_anchor_world(inst2, ref2)
        if (
            hint1 is None or hint2 is None
            or face1 is None or face2 is None
            or face1.plane_normal is None or face2.plane_normal is None
        ):
            return None
        from robotics_olp.domain.services.face_measurement import plane_angle_info
        info = plane_angle_info(
            hint1, face1.plane_normal, hint2, face2.plane_normal,
        )
        if info is None:
            return None
        return self._commit_angle_measurement(ref1, ref2, info, hint1, hint2)

    def _commit_angle_measurement(
        self,
        ref1: PickResult,
        ref2: PickResult,
        info: "LineAngleInfo",  # noqa: F821 — string annotation avoids top-level cycle
        hint1_world: Point3,
        hint2_world: Point3,
    ) -> Measurement | None:
        """Commit an ANGLE dim and hand the visual to the viewer.

        Mirrors the distance commit path's teardown / pin-clear. Stores
        MIN + MAX so the panel radios don't re-run the geometry.
        """
        tear_preview = getattr(self, "_tear_down_edge_preview", None)
        if tear_preview is not None:
            try:
                tear_preview()
            except (AttributeError, TypeError, RuntimeError):
                log.debug("edge-preview teardown failed", exc_info=True)

        self._clear_unpinned_committed_measurements()

        min_deg = math.degrees(info.angle_min_rad)
        max_deg = math.degrees(info.angle_max_rad)

        m = Measurement(
            ref1=ref1,
            ref2=ref2,
            values=(
                MeasurementValue(
                    type=MeasurementType.ANGLE,
                    value=float(min_deg),
                    unit=MeasurementUnit.DEG,
                    method=MeasurementMethod.MIN,
                ),
                MeasurementValue(
                    type=MeasurementType.ANGLE,
                    value=float(max_deg),
                    unit=MeasurementUnit.DEG,
                    method=MeasurementMethod.MAX,
                ),
            ),
        )
        self._ensure_committed_measurements()[m.id] = m

        label = self._format_angle_label(min_deg, MeasurementMethod.MIN)
        anchors = [(ref1, hint1_world), (ref2, hint2_world)]
        add_angle = getattr(self._viewer, "add_angle_measurement", None)
        if add_angle is None:
            log.info(
                "commit skipped: viewer has no add_angle_measurement "
                "(angle measurement requires updated viewer)",
            )
            return None
        add_angle(
            m.id,
            info.apex,
            info.dir1,
            info.dir2,
            info.normal,
            info.angle_min_rad,
            info.angle_max_rad,
            label,
            hint1_world,
            hint2_world,
            MeasurementMethod.MIN,
            anchors,
            info.foot1,
            info.foot2,
        )
        log.info("Angle committed: %s = %s", m.id, label)
        # Angle dims don't feed into the 3-point upgrade flow — the
        # candidate window was for the previous *distance* dim.
        self._clear_three_point_angle_candidate()
        on_committed = getattr(self, "_on_measurement_committed", None)
        if on_committed is not None:
            on_committed(m.id)
        return m

    def _try_promote_to_three_point_angle(self, new_pick: PickResult) -> bool:
        """Upgrade the most-recent vertex–vertex distance into a 3-point angle.

        Consumes ``_three_point_angle_candidate`` (cleared either way):
        on success the stored distance is removed and a fresh 3-point
        angle dim is committed (outer legs = stored picks, apex = 2nd
        stored pick). On failure the caller falls through to the normal
        single-pick flow.
        """
        candidate = getattr(self, "_three_point_angle_candidate", None)
        # Always consume the window: a non-upgrading pick still means
        # the user has moved on past the 3-point opportunity.
        self._three_point_angle_candidate = None
        if candidate is None:
            return False
        if not self._is_point_pick(new_pick):
            return False

        stored_id, ref1, world1, ref2, world2 = candidate
        # Same-anchor guard: picking the same physical point twice
        # doesn't form a leg. Uses
        # :meth:`_measurement_picks_same_anchor` so face picks at
        # different surface points on the same face count as distinct
        # anchors (topology key alone would conflate them).
        if (
            self._measurement_picks_same_anchor(new_pick, ref1)
            or self._measurement_picks_same_anchor(new_pick, ref2)
        ):
            return False

        inst = self._find_instance(new_pick.instance_id)
        if inst is None:
            return False
        world3 = self._pick_anchor_world(inst, new_pick)
        if world3 is None:
            return False

        # Stored distance may have been removed between the 2nd and
        # 3rd click; in that case there's nothing to upgrade — start a
        # fresh single-pick flow instead.
        committed = self._ensure_committed_measurements()
        if stored_id not in committed:
            return False

        from robotics_olp.domain.services.line_angle import three_point_angle_info
        info = three_point_angle_info(world1, world2, world3)
        if info is None:
            # Collinear or degenerate — distance reading was already
            # the right answer. Keep it; caller proceeds as a normal
            # first pick.
            return False

        # Drop the now-stale distance (domain entry + viewer visual)
        # before committing the new angle so we don't leave a ghost
        # line alongside the arc.
        committed.pop(stored_id, None)
        pinned: set[UUID] | None = getattr(self, "_pinned_measurement_ids", None)
        if pinned is not None:
            pinned.discard(stored_id)
        precisions = getattr(self, "_measurement_precisions", None)
        if precisions is not None:
            precisions.pop(stored_id, None)
        coord_systems = getattr(self, "_measurement_coord_systems", None)
        if coord_systems is not None:
            coord_systems.pop(stored_id, None)
        remove = getattr(self._viewer, "remove_measurement", None)
        if remove is not None:
            remove(stored_id)

        committed_angle = self._commit_three_point_angle_measurement(
            ref1, world1, ref2, world2, new_pick, world3, info,
        )
        return committed_angle is not None

    def _commit_three_point_angle_measurement(
        self,
        ref1: PickResult,
        world1: Point3,
        ref_apex: PickResult,
        world_apex: Point3,
        ref3: PickResult,
        world3: Point3,
        info: "LineAngleInfo",  # noqa: F821
    ) -> Measurement | None:
        """Commit a 3-anchor angle dim with *ref_apex* as the vertex.

        Mirrors :meth:`_commit_angle_measurement` but stores all three
        anchors; the vertex world points double as the viewer's hints,
        and ``info.foot1 == info.foot2 == apex`` drives the existing
        along-leg support-line pass.
        """
        tear_preview = getattr(self, "_tear_down_edge_preview", None)
        if tear_preview is not None:
            try:
                tear_preview()
            except (AttributeError, TypeError, RuntimeError):
                log.debug("edge-preview teardown failed", exc_info=True)

        self._clear_unpinned_committed_measurements()

        min_deg = math.degrees(info.angle_min_rad)
        max_deg = math.degrees(info.angle_max_rad)

        m = Measurement(
            ref1=ref1,
            ref2=ref_apex,
            ref3=ref3,
            values=(
                MeasurementValue(
                    type=MeasurementType.ANGLE,
                    value=float(min_deg),
                    unit=MeasurementUnit.DEG,
                    method=MeasurementMethod.MIN,
                ),
                MeasurementValue(
                    type=MeasurementType.ANGLE,
                    value=float(max_deg),
                    unit=MeasurementUnit.DEG,
                    method=MeasurementMethod.MAX,
                ),
            ),
        )
        self._ensure_committed_measurements()[m.id] = m

        label = self._format_angle_label(min_deg, MeasurementMethod.MIN)
        # Three anchor crosses: outer leg 1, apex, outer leg 2. Rendered
        # by the viewer's existing anchor-overlay pass.
        anchors = [(ref1, world1), (ref_apex, world_apex), (ref3, world3)]
        add_angle = getattr(self._viewer, "add_angle_measurement", None)
        if add_angle is None:
            log.info(
                "commit skipped: viewer has no add_angle_measurement "
                "(3-point angle requires updated viewer)",
            )
            return None
        add_angle(
            m.id,
            info.apex,
            info.dir1,
            info.dir2,
            info.normal,
            info.angle_min_rad,
            info.angle_max_rad,
            label,
            world1,   # hint1 — outer vertex on leg 1
            world3,   # hint2 — outer vertex on leg 2
            MeasurementMethod.MIN,
            anchors,
            info.foot1,
            info.foot2,
            True,     # is_three_point — support legs run all the way to apex
        )
        log.info("3-point angle committed: %s = %s", m.id, label)
        self._clear_three_point_angle_candidate()
        on_committed = getattr(self, "_on_measurement_committed", None)
        if on_committed is not None:
            on_committed(m.id)
        return m

    def _commit_distance_measurement(
        self, ref1: PickResult, ref2: PickResult,
    ) -> Measurement | None:
        """Commit a distance dim (drops unpinned predecessors).

        Two straight non-parallel line edges and two planar non-parallel
        faces are routed to the angle path instead. Unsupported pairs
        (point ↔ cylinder, edge ↔ planar face, …) are rejected up-front
        via :meth:`_classify_measurement_pair` with a status-bar toast.
        """
        decision = self._classify_measurement_pair(ref1, ref2)
        if not decision.supported:
            log.info(
                "commit rejected: %s (kind1=%s, kind2=%s)",
                decision.reason,
                decision.pick_kind1.value, decision.pick_kind2.value,
            )
            self._show_measurement_status_toast(decision.reason)
            return None
        # Geometric guard on top of the type-based classifier: two
        # coaxial cylinders pass the AXIS_AXIS type check but have no
        # meaningful axis-to-axis distance to annotate. Intersecting
        # non-parallel axes (shortest distance also zero) stay
        # committable — see ``_axis_axis_coaxial_rejection_reason``.
        if decision.combo == MeasurementCombo.AXIS_AXIS:
            coaxial_reason = self._axis_axis_coaxial_rejection_reason(ref1, ref2)
            if coaxial_reason is not None:
                log.info("commit rejected (coaxial): %s", coaxial_reason)
                self._show_measurement_status_toast(coaxial_reason)
                return None
        angle_measurement = self._try_commit_angle_measurement(ref1, ref2)
        if angle_measurement is not None:
            return angle_measurement
        anchors = self._anchors_for_method(ref1, ref2, MeasurementMethod.FREE)
        if anchors is None:
            log.info(
                "commit skipped: anchor without world point (ref1=%s, ref2=%s)",
                ref1.mode, ref2.mode,
            )
            return None
        w1, w2 = anchors
        # If the panel mixin has an ephemeral edge preview on display,
        # tear it down here so the incoming committed distance replaces
        # it cleanly (otherwise the preview's radial / length visual
        # lingers alongside the new distance line).
        tear_preview = getattr(self, "_tear_down_edge_preview", None)
        if tear_preview is not None:
            try:
                tear_preview()
            except (AttributeError, TypeError, RuntimeError):
                log.debug("edge-preview teardown failed", exc_info=True)
        dx = float(w2[0]) - float(w1[0])
        dy = float(w2[1]) - float(w1[1])
        dz = float(w2[2]) - float(w1[2])
        dist_mm = (dx * dx + dy * dy + dz * dz) ** 0.5

        # Pinned measurements survive the pre-commit clear; everything
        # else is removed so the "one measurement on screen at a time"
        # policy still holds for unpinned dims.
        self._clear_unpinned_committed_measurements()

        m = Measurement(
            ref1=ref1,
            ref2=ref2,
            values=(
                MeasurementValue(
                    type=MeasurementType.DISTANCE,
                    value=float(dist_mm),
                    unit=MeasurementUnit.MM,
                ),
            ),
        )
        self._ensure_committed_measurements()[m.id] = m
        label = self._format_distance_mm(dist_mm)
        anchors_list: list[tuple[PickResult, Point3]] = [(ref1, w1), (ref2, w2)]
        self._viewer.add_distance_measurement(m.id, w1, w2, label, anchors_list)
        self._maybe_add_axis_center_lines(m.id, ref1, ref2)
        log.info("Measurement committed: %s = %s", m.id, label)
        # Open the 3-point-angle upgrade window when both picks are
        # point-anchors (vertex / POI / face-hit). A follow-up point
        # pick elsewhere then replaces this distance with the angle.
        self._set_three_point_angle_candidate_if_applicable(ref1, w1, ref2, w2, m.id)
        on_committed = getattr(self, "_on_measurement_committed", None)
        if on_committed is not None:
            on_committed(m.id)
        return m
