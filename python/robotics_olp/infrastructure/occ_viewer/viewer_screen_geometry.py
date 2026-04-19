"""BRep edge index mapping, polylines, and world-to-screen projection."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

import numpy as np

from robotics_olp.geometry.transform import occ_location_to_4x4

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

    def resolve_brep_face_index(self, part: PartDefinition, face_pick_index: int) -> int | None:
        """Map viewport face index to ``part.brep.faces`` list index (same MapShapes order)."""
        faces = part.brep.faces
        if face_pick_index < 0 or face_pick_index >= len(faces):
            return None
        f = faces[face_pick_index]
        if f.occ_index != face_pick_index:
            for i, fc in enumerate(faces):
                if fc.occ_index == face_pick_index:
                    return i
            return None
        return face_pick_index

    def get_boundary_polyline(self, part: PartDefinition, edge_pick_index: int) -> list[Point3] | None:
        """Return sampled edge polyline in part-local mm, or None if unknown."""
        idx = self.resolve_brep_edge_index(part, edge_pick_index)
        if idx is None:
            return None
        poly = part.brep.edges[idx].polyline
        if not poly:
            return None
        return list(poly)

    def world_placement_4x4(self, instance_id: UUID) -> np.ndarray:
        """World row-major 4×4 for *instance_id* as displayed (matches ``ctx.SetLocation`` on AIS)."""
        ais = self._uuid_to_ais.get(instance_id)
        if ais is None:
            return np.eye(4, dtype=np.float64)
        ctx = self._viewport.context
        try:
            return occ_location_to_4x4(ctx.Location(ais))
        except (TypeError, RuntimeError, AttributeError):
            return np.eye(4, dtype=np.float64)

    def project_world_to_screen(self, world_pos: Point3) -> tuple[float, float] | None:
        view = self._viewport.view
        x, y, z = float(world_pos[0]), float(world_pos[1]), float(world_pos[2])
        xp, yp = view.Convert(x, y, z)
        return (float(xp), float(yp))
