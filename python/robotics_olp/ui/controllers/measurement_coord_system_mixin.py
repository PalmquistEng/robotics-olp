"""Display coordinate system per measurement (World / part Local).

Anchors are *always* stored in world coordinates. This mixin only
changes how displayed values (panel coord readouts, projected distance,
tree axis labels, 3D dim-line direction) are *presented*.

Design:

* ``_measurement_coord_system_default`` — the CS applied to the next
  committed measurement; tracked globally and updated via the panel
  dropdown when no measurement is active.
* ``_measurement_coord_systems: dict[UUID, MeasurementCoordinateSystem]``
  — per-measurement override. Stamped at commit time from the
  current default; the panel dropdown rewrites only the active entry.

Transforms are anchored in the first ``PickResult``'s
``ComponentInstance`` world placement: columns 0..2 of the 4x4 give the
world-space directions of the instance's local X / Y / Z axes; column 3
gives the local origin in world.
"""

from __future__ import annotations

import logging
from uuid import UUID

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.measurement import (
    Measurement,
    MeasurementCoordinateSystem,
    MeasurementMethod,
)
from robotics_olp.domain.model.selection import PickResult

log = logging.getLogger(__name__)


# Method -> axis index (0 = local X, 1 = local Y, 2 = local Z). FREE has
# no associated axis (3D distance is invariant under rotation).
_PROJECTION_AXIS_INDEX: dict[MeasurementMethod, int] = {
    MeasurementMethod.PROJECTED_X: 0,
    MeasurementMethod.PROJECTED_Y: 1,
    MeasurementMethod.PROJECTED_Z: 2,
}


class MeasurementCoordSystemMixin:
    """Per-measurement display-CS bookkeeping + world<->CS transforms."""

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def _ensure_measurement_coord_state(self) -> None:
        if not hasattr(self, "_measurement_coord_system_default"):
            self._measurement_coord_system_default = (
                MeasurementCoordinateSystem.WORLD
            )
        if not hasattr(self, "_measurement_coord_systems"):
            self._measurement_coord_systems: dict[
                UUID, MeasurementCoordinateSystem
            ] = {}

    def _coord_system_for(
        self, measurement_id: UUID | None,
    ) -> MeasurementCoordinateSystem:
        """Effective CS for *measurement_id*, falling back to the default."""
        self._ensure_measurement_coord_state()
        if measurement_id is not None:
            cs = self._measurement_coord_systems.get(measurement_id)
            if cs is not None:
                return cs
        return self._measurement_coord_system_default

    def _stamp_coord_system(
        self, measurement_id: UUID,
        cs: MeasurementCoordinateSystem | None = None,
    ) -> None:
        """Record *cs* (or the current default) for *measurement_id*."""
        self._ensure_measurement_coord_state()
        value = cs if cs is not None else self._measurement_coord_system_default
        self._measurement_coord_systems[measurement_id] = value

    def _discard_coord_system(self, measurement_id: UUID | None) -> None:
        if measurement_id is None:
            return
        coord_systems = getattr(self, "_measurement_coord_systems", None)
        if coord_systems is None:
            return
        coord_systems.pop(measurement_id, None)

    # ------------------------------------------------------------------
    # World <-> CS transforms
    # ------------------------------------------------------------------

    def _csys_frame_for_measurement(
        self, m: Measurement | None,
        cs: MeasurementCoordinateSystem | None = None,
    ) -> tuple[Point3, np.ndarray] | None:
        """Return ``(origin_world, R)`` — the CS frame to use for *m*.

        ``R`` is a 3x3 rotation where column ``i`` is the world-space
        direction of the CS's i-th axis. ``origin_world`` is the CS
        origin expressed in world coordinates.

        Returns ``None`` (caller should fall back to world) when:

        * the effective CS is ``WORLD``;
        * *m* is missing;
        * the owning ``ComponentInstance`` cannot be resolved.
        """
        if m is None:
            return None
        effective = cs if cs is not None else self._coord_system_for(m.id)
        if effective == MeasurementCoordinateSystem.WORLD:
            return None
        return self._csys_frame_for_pick(m.ref1)

    def _csys_frame_for_pick(
        self, pick: PickResult | None,
    ) -> tuple[Point3, np.ndarray] | None:
        """World placement of *pick*'s instance as ``(origin, R)``."""
        if pick is None:
            return None
        find_inst = getattr(self, "_find_instance", None)
        world_matrix = getattr(self, "_instance_world_matrix", None)
        if find_inst is None or world_matrix is None:
            return None
        inst = find_inst(pick.instance_id)
        if inst is None:
            return None
        try:
            m4 = np.asarray(world_matrix(inst), dtype=float)
        except (AttributeError, TypeError, ValueError):
            return None
        if m4.shape != (4, 4):
            return None
        rot = m4[:3, :3].copy()
        origin: Point3 = (float(m4[0, 3]), float(m4[1, 3]), float(m4[2, 3]))
        # Orthonormalise columns defensively; the assembly matrix is
        # normally a pure rigid transform but we guard against scale
        # slipping in so R^T behaves like an inverse rotation.
        for i in range(3):
            col = rot[:, i]
            n = float(np.linalg.norm(col))
            if n > 1e-12:
                rot[:, i] = col / n
        return origin, rot

    @staticmethod
    def _world_to_csys(
        world: Point3, origin: Point3, rot: np.ndarray,
    ) -> Point3:
        """Express *world* in the CS ``origin + rot`` frame."""
        dx = float(world[0]) - float(origin[0])
        dy = float(world[1]) - float(origin[1])
        dz = float(world[2]) - float(origin[2])
        # R^T @ v expresses world delta in the CS basis.
        lx = rot[0, 0] * dx + rot[1, 0] * dy + rot[2, 0] * dz
        ly = rot[0, 1] * dx + rot[1, 1] * dy + rot[2, 1] * dz
        lz = rot[0, 2] * dx + rot[1, 2] * dy + rot[2, 2] * dz
        return (float(lx), float(ly), float(lz))

    @staticmethod
    def _csys_axis_world(
        axis_idx: int, rot: np.ndarray,
    ) -> Point3:
        """Unit world-space direction of the CS's *axis_idx*-th axis."""
        col = rot[:, axis_idx]
        return (float(col[0]), float(col[1]), float(col[2]))

    # ------------------------------------------------------------------
    # Display-level conveniences
    # ------------------------------------------------------------------

    def _coord_mm_for_display(
        self,
        world: Point3 | None,
        frame: tuple[Point3, np.ndarray] | None,
    ) -> Point3 | None:
        """Transform *world* into the CS frame (or pass through for WORLD)."""
        if world is None:
            return None
        if frame is None:
            return world
        origin, rot = frame
        return self._world_to_csys(world, origin, rot)

    def _axis_world_dir_for_method(
        self,
        method: MeasurementMethod | None,
        frame: tuple[Point3, np.ndarray] | None,
    ) -> Point3 | None:
        """World direction of the CS axis for *method* (``None`` for FREE)."""
        if method is None:
            return None
        axis_idx = _PROJECTION_AXIS_INDEX.get(method)
        if axis_idx is None:
            return None
        if frame is None:
            # World CS: axis vectors are the standard basis.
            components = [0.0, 0.0, 0.0]
            components[axis_idx] = 1.0
            return (components[0], components[1], components[2])
        _, rot = frame
        return self._csys_axis_world(axis_idx, rot)

    def _axis_world_dir_for_measurement(
        self,
        m: Measurement | None,
        method: MeasurementMethod | None,
    ) -> Point3 | None:
        """World direction of the projection axis for *m* under its CS.

        Returns ``None`` for FREE (no projection) and for measurements
        displayed in WORLD CS (the viewer's fallback already produces the
        world axis vector).
        """
        if method is None or _PROJECTION_AXIS_INDEX.get(method) is None:
            return None
        frame = self._csys_frame_for_measurement(m)
        if frame is None:
            return None
        return self._axis_world_dir_for_method(method, frame)

    @staticmethod
    def _projected_distance_along_axis(
        p1: Point3, p2: Point3, axis_world_dir: Point3 | None,
    ) -> float:
        """``|(p2 - p1) · axis|`` for an axis direction, else 3D distance."""
        dx = float(p2[0]) - float(p1[0])
        dy = float(p2[1]) - float(p1[1])
        dz = float(p2[2]) - float(p1[2])
        if axis_world_dir is None:
            return (dx * dx + dy * dy + dz * dz) ** 0.5
        ax, ay, az = (
            float(axis_world_dir[0]),
            float(axis_world_dir[1]),
            float(axis_world_dir[2]),
        )
        length = (ax * ax + ay * ay + az * az) ** 0.5
        if length < 1e-12:
            return (dx * dx + dy * dy + dz * dz) ** 0.5
        return abs((dx * ax + dy * ay + dz * az) / length)
