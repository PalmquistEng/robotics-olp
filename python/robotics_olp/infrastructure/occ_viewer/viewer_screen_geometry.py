"""BRep edge index mapping, polylines, and world-to-screen projection."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robotics_olp.core_types import Point3
    from robotics_olp.domain.model.part import PartDefinition


class OccViewerScreenGeometryMixin:
    """Geometry helpers used by measurement / UI overlays."""

    def resolve_brep_edge_index(self, part: PartDefinition, edge_pick_index: int) -> int | None:
        """Map viewport edge index to ``part.brep.edges`` list index (both follow MapShapes order)."""
        edges = part.brep.edges
        if edge_pick_index < 0 or edge_pick_index >= len(edges):
            return None
        e = edges[edge_pick_index]
        if e.occ_index != edge_pick_index:
            for i, ed in enumerate(edges):
                if ed.occ_index == edge_pick_index:
                    return i
            return None
        return edge_pick_index

    def get_boundary_polyline(self, part: PartDefinition, edge_pick_index: int) -> list[Point3] | None:
        """Return sampled edge polyline in part-local mm, or None if unknown."""
        idx = self.resolve_brep_edge_index(part, edge_pick_index)
        if idx is None:
            return None
        poly = part.brep.edges[idx].polyline
        if not poly:
            return None
        return list(poly)

    def project_world_to_screen(self, world_pos: Point3) -> tuple[float, float] | None:
        view = self._viewport.view
        x, y, z = float(world_pos[0]), float(world_pos[1]), float(world_pos[2])
        xp, yp = view.Convert(x, y, z)
        return (float(xp), float(yp))
