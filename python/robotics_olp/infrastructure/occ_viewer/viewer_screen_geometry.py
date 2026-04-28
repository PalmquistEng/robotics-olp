"""BRep edge index mapping, polylines, and world-to-screen projection."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from uuid import UUID

import numpy as np
from OCC.Core.gp import gp_Dir, gp_Lin, gp_Pnt
from OCC.Core.IntCurvesFace import IntCurvesFace_Intersector
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopoDS import topods

from robotics_olp.infrastructure.occ_viewer.shape_display import (
    build_shape_index_map,
)

from robotics_olp.geometry.transform import occ_location_to_4x4

if TYPE_CHECKING:
    from robotics_olp.core_types import Point3
    from robotics_olp.domain.model.part import PartDefinition
    from robotics_olp.domain.model.selection import PickResult

log = logging.getLogger(__name__)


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

    def topo_edge_for_pick(
        self, instance_id: UUID, edge_pick_index: int,
    ) -> Any | None:  # noqa: F821 — returned TopoDS_Edge is OCC-opaque
        """Return the ``TopoDS_Edge`` referenced by a pick, or ``None``.

        Looks the edge up via :meth:`_measurement_maps_tuple_for_instance`
        when that cache is available (same index map used by the picker,
        so selection and analytic queries stay in sync). Falls back to
        building a fresh index map from ``part.occ_shape`` if the cache
        hasn't been primed — for example when the measurement pipeline
        asks before the user has hovered over the instance.

        Used by the measurement anchors mixin to run ``Extrema_ExtPC``
        against the original curve handle, giving freeform edges MIN
        and MAX precision equal to analytic circles.
        """
        ci = getattr(self, "_uuid_to_instance", {}).get(instance_id)
        if ci is None or ci.part.occ_shape is None:
            return None
        edge_map = None
        maps_fn = getattr(self, "_measurement_maps_tuple_for_instance", None)
        if maps_fn is not None:
            trip = maps_fn(instance_id)
            if trip is not None:
                edge_map = trip[1]
        if edge_map is None:
            try:
                edge_map = build_shape_index_map(ci.part.occ_shape, TopAbs_EDGE)
            except (RuntimeError, TypeError):
                return None
        try:
            if edge_pick_index < 0 or edge_pick_index >= edge_map.Size():
                return None
            # Index maps are 1-based; PickResult.edge_index is 0-based.
            return topods.Edge(edge_map.FindKey(edge_pick_index + 1))
        except (RuntimeError, TypeError, AttributeError):
            return None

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
            cap_ais_map = getattr(self, "_section_cap_uuid_to_ais", None)
            if cap_ais_map is not None:
                ais = cap_ais_map.get(instance_id)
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

    def screen_ray_world(
        self, px: int, py: int,
    ) -> tuple[Point3, Point3] | None:
        """Eye point + forward ray direction (world-space) at screen ``(px, py)``.

        Uses ``V3d_View.ConvertWithProj`` which returns the near-plane
        3D point under the cursor plus the projection direction at that
        pixel. This is independent of any selector / AIS state, so it
        works reliably even after hover overlays have been rebuilt.

        Returns ``(eye, direction)`` as world-space ``Point3`` tuples, or
        ``None`` if the view isn't ready to unproject.
        """
        view = self._viewport.view
        try:
            ex, ey, ez, dx, dy, dz = view.ConvertWithProj(int(px), int(py))
        except (AttributeError, TypeError, RuntimeError, ValueError):
            return None
        n = (dx * dx + dy * dy + dz * dz) ** 0.5
        if n < 1e-12:
            return None
        return (
            (float(ex), float(ey), float(ez)),
            (float(dx) / n, float(dy) / n, float(dz) / n),
        )

    def face_pick_world_hit(
        self, pick: PickResult, px: int, py: int,
    ) -> Point3 | None:
        """Exact 3D ray-hit on the TopoDS_Face referenced by *pick*.

        Uses ``IntCurvesFace_Intersector`` which handles *any* surface
        type (plane, cylinder, cone, sphere, torus, BSpline, revolved,
        swept, …), so this works for planar **and** curved faces alike.
        Independent of the AIS selector / overlay state.

        Returns ``None`` if *pick* isn't a FACE, the face shape can't be
        resolved, the ray doesn't intersect the trimmed face, or the
        view isn't ready to unproject.
        """
        if pick.mode.name != "FACE" or pick.face_index is None:
            return None
        sub = self._get_subshape_from_result(pick)
        if sub is None or sub.ShapeType() != TopAbs_FACE:
            return None
        ray = self.screen_ray_world(px, py)
        if ray is None:
            return None
        eye, dirw = ray

        # The TopoDS_Face geometry lives in part-local space; the AIS
        # draws it in world via ``SetLocation``. For the analytic
        # intersector we need to either (a) transform the face into
        # world coords or (b) transform the ray into local coords —
        # (b) is cheaper and avoids copying the shape.
        ais_obj = self._uuid_to_ais.get(pick.instance_id)
        if ais_obj is None:
            cap_ais_map = getattr(self, "_section_cap_uuid_to_ais", None)
            if cap_ais_map is not None:
                ais_obj = cap_ais_map.get(pick.instance_id)
        if ais_obj is not None:
            try:
                loc = self._viewport.context.Location(ais_obj)
                trsf = loc.Transformation()
                inv = trsf.Inverted()
            except (AttributeError, TypeError, RuntimeError):
                inv = None
        else:
            inv = None

        eye_pt = gp_Pnt(float(eye[0]), float(eye[1]), float(eye[2]))
        # ``gp_Dir`` throws for zero-length vectors — we already
        # normalised the ray in ``screen_ray_world`` so this is safe.
        try:
            dir_d = gp_Dir(float(dirw[0]), float(dirw[1]), float(dirw[2]))
        except (RuntimeError, ValueError):
            return None

        if inv is not None:
            try:
                eye_pt = eye_pt.Transformed(inv)
                dir_d = dir_d.Transformed(inv)
            except (AttributeError, TypeError, RuntimeError):
                pass

        line = gp_Lin(eye_pt, dir_d)
        try:
            inter = IntCurvesFace_Intersector(sub, 1e-6)
            inter.Perform(line, -1.0e12, 1.0e12)
        except (RuntimeError, TypeError):
            return None
        if not inter.IsDone() or inter.NbPnt() < 1:
            return None

        # Pick the nearest intersection in ray-parameter order (closest
        # to the eye). ``WParameter`` is the line parameter so smallest
        # positive is the front-facing hit.
        best_idx = 1
        best_w = inter.WParameter(1)
        for i in range(2, inter.NbPnt() + 1):
            w = inter.WParameter(i)
            if w >= 0 and (best_w < 0 or w < best_w):
                best_w = w
                best_idx = i
        p_local = inter.Pnt(best_idx)

        # Back to world: apply the original forward transformation.
        if ais_obj is not None:
            try:
                trsf = self._viewport.context.Location(ais_obj).Transformation()
                p_world = p_local.Transformed(trsf)
                return (float(p_world.X()), float(p_world.Y()), float(p_world.Z()))
            except (AttributeError, TypeError, RuntimeError):
                pass
        return (float(p_local.X()), float(p_local.Y()), float(p_local.Z()))

    def picked_world_point(self, px: int, py: int) -> Point3 | None:
        """3D ray-hit on the nearest sensitive entity at screen ``(px, py)``.

        Explicitly invokes ``SelectMgr_ViewerSelector.Pick(px, py, view)`` so
        the selector's picked list is populated in-place — we don't rely on
        whatever state a prior ``MoveTo`` / overlay rebuild may have left
        behind (hover-visual rebuilds and snap-point overlays can clobber the
        selector between a ``MoveTo`` and a later ``PickedPoint`` read).

        Returns the 3D intersection of the picking ray with the closest
        picked geometry, or ``None`` if no sensitive entity is under the
        cursor. This lets measurement mode anchor to an arbitrary surface
        point when the click is not snapped to a POI.

        ``Pick`` does *not* mutate the AIS detection state (``HasDetected``,
        ``InitDetected / MoreDetected``), so hover / selection pipelines
        driven by ``MoveTo`` are unaffected.
        """
        ctx = self._viewport.context
        view = self._viewport.view
        try:
            selector = ctx.MainSelector()
            if selector is None:
                return None
            selector.Pick(int(px), int(py), view)
            n_picked = int(selector.NbPicked())
            if n_picked < 1:
                return None
            p = selector.PickedPoint(1)
        except (TypeError, RuntimeError, AttributeError):
            return None
        try:
            return (float(p.X()), float(p.Y()), float(p.Z()))
        except (TypeError, RuntimeError, AttributeError):
            return None
