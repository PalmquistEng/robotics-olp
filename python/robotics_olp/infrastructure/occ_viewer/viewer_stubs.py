"""Placeholder hooks for material PBR (snap lives in ``viewer_measurement_snap``)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from robotics_olp.domain.model.material import Material


class OccViewerStubsMixin:
    """No-op APIs reserved for future viewer features."""

    def apply_material_pbr(self, instance_id: UUID, material: Material | None) -> None:
        pass
