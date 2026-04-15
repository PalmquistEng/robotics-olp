"""Placeholder hooks for material PBR and snap (not yet wired to AIS)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from robotics_olp.core_types import Point3
    from robotics_olp.domain.model.material import Material


class OccViewerStubsMixin:
    """No-op APIs reserved for future viewer features."""

    def apply_material_pbr(self, instance_id: UUID, material: Material | None) -> None:
        pass

    def clear_snap(self) -> None:
        pass

    def set_snap_hover(self, world_pos: Point3 | None) -> None:
        pass

    def set_snap_points(self, points: list[Point3]) -> None:
        pass

    def set_snap_hover_and_points(
        self,
        hover_pos: Point3 | None,
        points: list[Point3],
        candidates: list[Point3] | None = None,
    ) -> None:
        pass
