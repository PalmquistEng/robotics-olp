"""
SnapResolver: centralized snap target resolution from POIs.

Pure domain logic (no Qt, no rendering). Resolves snap targets from POIs,
applies priority rules, and maintains hover-lock stability.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.model.poi import (
    POIGeometryCache,
    POIEntry,
    POITopologyType,
    POIType,
)
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.domain.services.poi_cache import get_or_build_pois

_VERTEX_MATCH_TOL_SQ = 1e-6

# Project world-space point to screen (x, y) or None if off-screen/behind camera
ProjectToScreen = Callable[[Point3], tuple[float, float] | None]


class SnapMode(Enum):
    """Snap behaviour mode."""

    DISABLED = auto()
    SELECTION = auto()
    MEASUREMENT = auto()


@dataclass(frozen=True)
class SnapResult:
    """Resolved snap target."""

    world_position: Point3
    poi_type: POIType
    topology_type: POITopologyType
    topology_index: int
    instance_id: Any


# Priority order: lower index = higher priority
_POI_TYPE_PRIORITY: tuple[POIType, ...] = (
    POIType.VERTEX,
    POIType.EDGE_CENTER,
    POIType.EDGE_MIDPOINT,
    POIType.CYLINDER_AXIS_POINT,
    POIType.FACE_CENTROID,
)

_PRIORITY_RANK = {pt: i for i, pt in enumerate(_POI_TYPE_PRIORITY)}


def _screen_distance(
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    """Euclidean distance in screen space."""
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return (dx * dx + dy * dy) ** 0.5


class SnapResolver:
    """
    Resolves snap targets from POIs with priority rules and hover-lock.

    Caller provides: POI cache, part, instance transform, pick result,
    mouse position, mode, and a projection function.
    """

    def __init__(
        self,
        poi_cache: POIGeometryCache,
        snap_radius_px: int,
        lock_radius_px: int,
        snap_radius_fallback_px: int,
    ) -> None:
        self._poi_cache = poi_cache
        self._snap_radius_px = snap_radius_px
        self._lock_radius_px = lock_radius_px
        self._snap_radius_fallback_px = snap_radius_fallback_px
        self._locked_instance_id: Any | None = None
        self._locked_topology_type: POITopologyType | None = None
        self._locked_topology_index: int | None = None
        self._locked_entry: POIEntry | None = None
        self._locked_world_pos: Point3 | None = None
        self._lock_origin_screen_pos: tuple[float, float] | None = None

    def clear_lock(self) -> None:
        """Clear hover-lock state. Call on click, mode change, selection change, or mouse leave."""
        self._locked_instance_id = None
        self._locked_topology_type = None
        self._locked_topology_index = None
        self._locked_entry = None
        self._locked_world_pos = None
        self._lock_origin_screen_pos = None

    def resolve(
        self,
        pick_result: PickResult | None,
        mouse_screen_pos: tuple[int, int],
        part: PartDefinition | None,
        instance_transform: np.ndarray,
        instance_id: Any,
        mode: SnapMode,
        project_to_screen: ProjectToScreen,
    ) -> SnapResult | None:
        """
        Resolve snap target from pick result and mouse position.

        Hover-lock is active only in MEASUREMENT mode. Lock retention: mouse within
        LOCK_RADIUS of lock origin, or locked POI within SNAP_RADIUS of mouse.

        Args:
            pick_result: Current pick (from PickBuffer). None when nothing hit.
            mouse_screen_pos: Mouse position in screen pixels (x, y).
            part: Part definition for the picked instance. None when no instance.
            instance_transform: 4x4 world transform for the instance.
            instance_id: Instance UUID (for SnapResult).
            mode: Snap mode (DISABLED → None; SELECTION → snap, no lock; MEASUREMENT → snap + lock).
            project_to_screen: World point → (screen_x, screen_y) or None.

        Returns:
            SnapResult if a valid snap target within radius, else None.
        """
        if mode == SnapMode.DISABLED:
            return None

        if pick_result is None or part is None:
            self.clear_lock()
            return None

        # Invalidate lock when instance changes
        if self._locked_instance_id is not None and self._locked_instance_id != instance_id:
            self.clear_lock()

        mouse = (float(mouse_screen_pos[0]), float(mouse_screen_pos[1]))
        use_hover_lock = mode == SnapMode.MEASUREMENT

        # Collect candidates once (used for lock evaluation and new snap)
        candidates = self._collect_candidates(pick_result, part)
        if not candidates:
            self.clear_lock()
            return None

        projected: list[tuple[POIEntry, Point3, tuple[float, float]]] = []
        for entry in candidates:
            world_pos = entry.to_world(instance_transform)
            screen = project_to_screen(world_pos)
            if screen is not None:
                projected.append((entry, world_pos, screen))

        if not projected:
            self.clear_lock()
            return None

        # --- Locked: evaluate retention (MEASUREMENT only) ---
        if use_hover_lock and self._lock_origin_screen_pos is not None and self._locked_entry is not None:
            if self._locked_instance_id == instance_id:
                # Release if new topology clearly dominates and is closer
                locked_rank = _PRIORITY_RANK.get(self._locked_entry.poi_type, 999)
                locked_screen = project_to_screen(self._locked_world_pos) if self._locked_world_pos else None
                locked_dist = _screen_distance(mouse, locked_screen) if locked_screen else float("inf")

                for entry, _wp, sp in projected:
                    if _screen_distance(mouse, sp) > self._snap_radius_px:
                        continue
                    r = _PRIORITY_RANK.get(entry.poi_type, 999)
                    d = _screen_distance(mouse, sp)
                    if r < locked_rank and d < locked_dist:
                        self.clear_lock()
                        break

                # Retention: mouse within LOCK_RADIUS of origin, OR locked POI within SNAP_RADIUS
                if self._lock_origin_screen_pos is not None:
                    dist_from_origin = _screen_distance(mouse, self._lock_origin_screen_pos)
                    poi_within_snap = (
                        locked_screen is not None
                        and _screen_distance(mouse, locked_screen) <= self._snap_radius_px
                    )

                    if (dist_from_origin < self._lock_radius_px or poi_within_snap) and self._locked_world_pos is not None:
                        return self._make_result(
                            self._locked_entry,
                            self._locked_world_pos,
                            instance_id,
                        )
                self.clear_lock()

        def key(item: tuple[POIEntry, Point3, tuple[float, float]]) -> tuple[int, float]:
            entry, _, screen_pos = item
            rank = _PRIORITY_RANK.get(entry.poi_type, 999)
            dist = _screen_distance(mouse, screen_pos)
            return (rank, dist)

        within_radius = [
            (e, wp, sp)
            for e, wp, sp in projected
            if _screen_distance(mouse, sp) <= self._snap_radius_px
        ]

        if not within_radius:
            # Fallback: use closest candidate within fallback radius (e.g. large face centroid)
            within_fallback = [
                (e, wp, sp)
                for e, wp, sp in projected
                if _screen_distance(mouse, sp) <= self._snap_radius_fallback_px
            ]
            if not within_fallback:
                self.clear_lock()
                return None
            best_entry, best_world, _ = min(within_fallback, key=key)
        else:
            best_entry, best_world, _ = min(within_radius, key=key)

        # Establish lock (MEASUREMENT only)
        if use_hover_lock:
            self._locked_instance_id = instance_id
            self._locked_topology_type = best_entry.topology_type
            self._locked_topology_index = best_entry.topology_index
            self._locked_entry = best_entry
            self._locked_world_pos = best_world
            self._lock_origin_screen_pos = mouse

        return self._make_result(best_entry, best_world, instance_id)

    def resolve_measurement(
        self,
        pick_result: PickResult | None,
        mouse_screen_pos: tuple[int, int],
        part: PartDefinition | None,
        instance_transform: np.ndarray,
        instance_id: Any,
        project_to_screen: ProjectToScreen,
        brep_edge_index: int | None = None,
    ) -> tuple[SnapResult | None, list[Point3]]:
        """Resolve snap for measurement mode.

        Returns:
            (best_snap, candidate_world_positions) for the hovered topology.
        """
        if pick_result is None or part is None:
            self.clear_lock()
            return None, []

        if self._locked_instance_id is not None and self._locked_instance_id != instance_id:
            self.clear_lock()

        mouse = (float(mouse_screen_pos[0]), float(mouse_screen_pos[1]))

        candidates = self._collect_candidates_measurement(pick_result, part, brep_edge_index)
        if not candidates:
            self.clear_lock()
            return None, []

        projected: list[tuple[POIEntry, Point3, tuple[float, float]]] = []
        for entry in candidates:
            world_pos = entry.to_world(instance_transform)
            screen = project_to_screen(world_pos)
            if screen is not None:
                projected.append((entry, world_pos, screen))

        if not projected:
            self.clear_lock()
            return None, []

        all_world: list[Point3] = [wp for _, wp, _ in projected]

        def key(item: tuple[POIEntry, Point3, tuple[float, float]]) -> tuple[int, float]:
            entry, _, screen_pos = item
            rank = _PRIORITY_RANK.get(entry.poi_type, 999)
            dist = _screen_distance(mouse, screen_pos)
            return (rank, dist)

        # Lock evaluation
        if self._lock_origin_screen_pos is not None and self._locked_entry is not None:
            if self._locked_instance_id == instance_id:
                locked_rank = _PRIORITY_RANK.get(self._locked_entry.poi_type, 999)
                locked_screen = project_to_screen(self._locked_world_pos) if self._locked_world_pos else None
                locked_dist = _screen_distance(mouse, locked_screen) if locked_screen else float("inf")

                for entry, _wp, sp in projected:
                    if _screen_distance(mouse, sp) > self._snap_radius_px:
                        continue
                    r = _PRIORITY_RANK.get(entry.poi_type, 999)
                    d = _screen_distance(mouse, sp)
                    if r < locked_rank and d < locked_dist:
                        self.clear_lock()
                        break

                if self._lock_origin_screen_pos is not None:
                    dist_from_origin = _screen_distance(mouse, self._lock_origin_screen_pos)
                    poi_within_snap = (
                        locked_screen is not None
                        and _screen_distance(mouse, locked_screen) <= self._snap_radius_px
                    )
                    if (dist_from_origin < self._lock_radius_px or poi_within_snap) and self._locked_world_pos is not None:
                        result = self._make_result(self._locked_entry, self._locked_world_pos, instance_id)
                        return result, all_world
                self.clear_lock()

        best_entry, best_world, _ = min(projected, key=key)

        self._locked_instance_id = instance_id
        self._locked_topology_type = best_entry.topology_type
        self._locked_topology_index = best_entry.topology_index
        self._locked_entry = best_entry
        self._locked_world_pos = best_world
        self._lock_origin_screen_pos = mouse

        return self._make_result(best_entry, best_world, instance_id), all_world

    def _collect_candidates(self, pick_result: PickResult, part: PartDefinition) -> list[POIEntry]:
        """Collect POI candidates based on pick mode and topology."""
        mode = pick_result.mode

        if mode == PickMode.INSTANCE:
            return []

        pois = get_or_build_pois(self._poi_cache, part)

        if mode == PickMode.VERTEX and pick_result.vertex_index is not None:
            return [p for p in pois if p.topology_type == POITopologyType.VERTEX and p.topology_index == pick_result.vertex_index]

        if mode == PickMode.EDGE and pick_result.edge_index is not None:
            return [p for p in pois if p.topology_type == POITopologyType.EDGE and p.topology_index == pick_result.edge_index]

        if mode == PickMode.FACE and pick_result.face_index is not None:
            return [p for p in pois if p.topology_type == POITopologyType.FACE and p.topology_index == pick_result.face_index]

        return []

    def _collect_candidates_measurement(
        self,
        pick_result: PickResult,
        part: PartDefinition,
        brep_edge_index: int | None = None,
    ) -> list[POIEntry]:
        """Collect measurement candidates for the hovered topology.

        Edge pick indices from the pick buffer are boundary-polyline indices,
        not BRep edge indices.  The caller must resolve the mapping and pass
        the correct ``brep_edge_index``.  Vertex endpoints of the edge are
        included automatically.
        """
        if pick_result.mode == PickMode.EDGE:
            pois = get_or_build_pois(self._poi_cache, part)
            if brep_edge_index is None:
                return [
                    p for p in pois
                    if p.topology_type in (POITopologyType.EDGE, POITopologyType.VERTEX)
                ]
            result = [
                p for p in pois
                if p.topology_type == POITopologyType.EDGE and p.topology_index == brep_edge_index
            ]
            brep = part.brep
            if brep_edge_index < len(brep.edges):
                edge = brep.edges[brep_edge_index]
                if edge.polyline and len(edge.polyline) >= 2:
                    endpoints = (edge.polyline[0], edge.polyline[-1])
                    seen = {(e.topology_type, e.topology_index) for e in result}
                    for p in pois:
                        if p.topology_type != POITopologyType.VERTEX:
                            continue
                        if (p.topology_type, p.topology_index) in seen:
                            continue
                        for ep in endpoints:
                            dx = p.position[0] - ep[0]
                            dy = p.position[1] - ep[1]
                            dz = p.position[2] - ep[2]
                            if dx * dx + dy * dy + dz * dz < _VERTEX_MATCH_TOL_SQ:
                                result.append(p)
                                seen.add((p.topology_type, p.topology_index))
                                break
            return result

        return self._collect_candidates(pick_result, part)

    def _make_result(self, entry: POIEntry, world_pos: Point3, instance_id: Any) -> SnapResult:
        return SnapResult(
            world_position=world_pos,
            poi_type=entry.poi_type,
            topology_type=entry.topology_type,
            topology_index=entry.topology_index,
            instance_id=instance_id,
        )
