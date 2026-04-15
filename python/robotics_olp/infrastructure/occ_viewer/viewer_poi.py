"""POI geometry cache accessors."""

from __future__ import annotations

from uuid import UUID

from robotics_olp.domain.model.poi import POIEntry, POIGeometryCache


class OccViewerPoiMixin:
    """Points-of-interest cache (geometry only; listing is still a stub)."""

    def get_poi_cache(self) -> POIGeometryCache:
        return self._poi_cache

    def get_pois_for_instance(self, instance_id: UUID) -> list[POIEntry]:
        return []
