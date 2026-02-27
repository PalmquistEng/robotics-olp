"""Measurement mode: snap to POIs, accumulate points, render crosshairs."""

from __future__ import annotations

import time

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.selection import PickMode
from robotics_olp.domain.services.snap_resolver import SnapResolver


def _transform_point(pt: Point3, mat: np.ndarray) -> Point3:
    """Apply a 4x4 transform to a 3D point."""
    v = mat @ np.array([pt[0], pt[1], pt[2], 1.0])
    return (float(v[0]), float(v[1]), float(v[2]))


class MeasurementMixin:
    """Mixin providing measurement mode: snap hover, click-to-place a single point.

    Expects on self: _measurement_mode_active, _measurement_points_list,
    _snap_resolver_instance, _viewer, _find_instance.
    """

    _HOVER_INTERVAL_S = 0.033  # ~30 Hz

    def _make_project_to_screen(self):
        """Build a project_to_screen callback that flips Y to top-left origin."""
        h = self._viewer._height  # noqa: SLF001

        def project_to_screen(pt: Point3):
            r = self._viewer.project_world_to_screen(pt)
            if r is None:
                return None
            return (r[0], h - r[1])

        return project_to_screen

    def _resolve_measurement(self, px, py):
        """Shared pick -> resolve logic for hover and click.

        Returns (snap, candidates, resolver, pick_result).
        """
        resolver: SnapResolver | None = getattr(self, "_snap_resolver_instance", None)
        if resolver is None:
            return None, [], None, None

        pick_result = self._viewer.pick_topology_priority(px, py)
        instance = None
        instance_transform = None
        instance_id = None

        if pick_result is not None:
            instance = self._find_instance(pick_result.instance_id)
            if instance is not None:
                instance_transform = instance.transform
                instance_id = pick_result.instance_id

        if pick_result is not None and pick_result.mode == PickMode.INSTANCE:
            pick_result = None

        # Resolve BRep edge index for edge picks
        brep_edge_index = None
        if (
            pick_result is not None
            and pick_result.mode == PickMode.EDGE
            and pick_result.edge_index is not None
            and instance is not None
        ):
            brep_edge_index = self._viewer.resolve_brep_edge_index(
                instance.part, pick_result.edge_index,
            )

        # Clear lock to ensure fresh resolution each hover
        resolver.clear_lock()

        snap, candidates = resolver.resolve_measurement(
            pick_result,
            (px, py),
            instance.part if instance else None,
            instance_transform if instance_transform is not None else np.eye(4),
            instance_id if instance_id is not None else None,
            self._make_project_to_screen(),
            brep_edge_index=brep_edge_index,
        )

        # For edge picks: supplement candidates from boundary polyline directly.
        # The POI system may miss points due to BRep mapping failures.
        if (
            pick_result is not None
            and pick_result.mode == PickMode.EDGE
            and pick_result.edge_index is not None
            and instance is not None
        ):
            candidates = self._build_edge_candidates(
                instance.part, pick_result.edge_index, instance.transform,
                brep_edge_index, candidates,
            )

        return snap, candidates, resolver, pick_result

    def _build_edge_candidates(
        self,
        part,
        boundary_edge_index: int,
        transform: np.ndarray,
        brep_edge_index: int | None,
        existing: list[Point3],
    ) -> list[Point3]:
        """Build candidate world positions for an edge from its boundary polyline.

        Always includes: two endpoints + parametric midpoint.
        If BRep mapping succeeded: also includes circle center (for arcs).
        Deduplicates against existing candidates.
        """
        polyline = self._viewer.get_boundary_polyline(part, boundary_edge_index)
        if not polyline or len(polyline) < 2:
            return existing

        # Endpoints and midpoint in part-local space
        local_pts: list[Point3] = [
            polyline[0],
            polyline[-1],
            polyline[len(polyline) // 2],
        ]

        # Add circle center from BRep if mapping succeeded
        if brep_edge_index is not None and brep_edge_index < len(part.brep.edges):
            edge = part.brep.edges[brep_edge_index]
            if edge.circle_center is not None:
                local_pts.append(edge.circle_center)

        # Transform to world and deduplicate
        tol_sq = 1e-6
        world_pts = list(existing)
        for lp in local_pts:
            wp = _transform_point(lp, transform)
            is_dup = any(
                (wp[0] - e[0]) ** 2 + (wp[1] - e[1]) ** 2 + (wp[2] - e[2]) ** 2 < tol_sq
                for e in world_pts
            )
            if not is_dup:
                world_pts.append(wp)

        return world_pts

    def _on_measurement_hover(self, px: int, py: int) -> None:
        """Run measurement hover: pick topology, resolve snap, show crosshairs + highlight."""
        snap, candidates, _resolver, pick_result = self._resolve_measurement(px, py)
        points = getattr(self, "_measurement_points_list", [])

        # Highlight the hovered topology
        self._viewer.set_hover_highlight(pick_result)

        if snap is not None:
            self._viewer.set_snap_hover_and_points(
                snap.world_position, points, candidates,
            )
        elif candidates:
            # No snap (resolver found nothing) but we have polyline-derived candidates;
            # show them without a hover crosshair.
            self._viewer.set_snap_hover_and_points(None, points, candidates)
        else:
            self._viewer.set_snap_hover_and_points(None, points)

    def _on_measurement_pick(self, px: int, py: int) -> None:
        """Run measurement pick: resolve snap, set single point, show white crosshair."""
        snap, _candidates, resolver, _pick_result = self._resolve_measurement(px, py)
        if snap is not None:
            points = getattr(self, "_measurement_points_list", [])
            points.clear()
            points.append(snap.world_position)
            self._viewer.set_snap_hover_and_points(None, points)
        if resolver is not None:
            resolver.clear_lock()

    def _on_measurement_hover_clear(self) -> None:
        """Clear snap hover and lock when mouse leaves viewport."""
        resolver = getattr(self, "_snap_resolver_instance", None)
        if resolver is not None:
            resolver.clear_lock()
        self._viewer.set_hover_highlight(None)
        points = getattr(self, "_measurement_points_list", [])
        self._viewer.set_snap_hover_and_points(None, points)

    def _on_hover(self, px: int, py: int) -> None:
        """Override: in measurement mode, run measurement hover; else selection hover."""
        if getattr(self, "_measurement_mode_active", False):
            now = time.monotonic()
            if now - getattr(self, "_measurement_hover_time", 0) < self._HOVER_INTERVAL_S:
                return
            self._measurement_hover_time = now
            self._on_measurement_hover(px, py)
        else:
            super()._on_hover(px, py)

    def _on_pick(self, px: int, py: int) -> None:
        """Override: in measurement mode, run measurement pick; else selection pick."""
        if getattr(self, "_measurement_mode_active", False):
            self._on_measurement_pick(px, py)
        else:
            super()._on_pick(px, py)

    def _on_hover_clear(self) -> None:
        """Override: in measurement mode, clear snap; else selection clear."""
        if getattr(self, "_measurement_mode_active", False):
            self._on_measurement_hover_clear()
        else:
            super()._on_hover_clear()
