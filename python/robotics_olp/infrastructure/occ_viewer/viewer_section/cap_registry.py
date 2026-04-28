"""Cap AIS lifecycle and pickable-component registry: removal of stale caps, allocation of synthetic ``ComponentInstance`` UUIDs so caps participate in Measure mode."""

from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from PySide6.QtCore import QTimer

from OCC.Core.AIS import AIS_Shaded, AIS_Shape, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_SOLID
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.Graphic3d import (
    Graphic3d_ClipPlane,
    Graphic3d_MaterialAspect,
)
from OCC.Core.Graphic3d import Graphic3d_NameOfMaterial as _NMat
from OCC.Core.Prs3d import Prs3d_LineAspect
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.part import PartDefinition, PartMetadata
from robotics_olp.domain.model.section import SectionPlaneState, SectionSource

from ._helpers import (
    _CAP_HATCH_ENABLED,
    _DEBUG_SECTION_EDGES,
    _GIZMO_HIT_TOLERANCE_PX,
    _GIZMO_TRANSLATE_RGBA,
    _SKIP_PREVIEW,
    _closest_param_on_axis_to_ray,
    _count_explorer,
    _normalize_vec3,
    _rgba_to_quantity,
    _segment_distance_px,
    _v3_add,
    _v3_cross,
    _v3_dot,
    _v3_norm,
    _v3_scale,
    _v3_sub,
    _v3_unit,
)
from ._types import (
    _CapJob,
    _GizmoHandles,
    _SavedRenderParams,
    _SectionDrag,
    _SectionEntry,
)

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerSectionConfig

log = logging.getLogger(__name__)


class OccViewerSectionCapRegistryMixin:
    """``_remove_cap_ais`` / ``_register_section_cap_instance`` / ``_refresh_cap_topology_activation`` / ``_clear_all_section_cap_registries``."""

    def _remove_cap_ais(self, entry: _SectionEntry) -> None:
        if not entry.cap_ais:
            self._unregister_cap_pickable_uids(entry)
            return
        ctx = self._viewport.context
        for cap in entry.cap_ais:
            try:
                ctx.Remove(cap, False)
            except (TypeError, RuntimeError, AttributeError):
                pass
        entry.cap_ais.clear()
        self._unregister_cap_pickable_uids(entry)

    # ------------------------------------------------------------------
    # Cap → measurable instance plumbing
    # ------------------------------------------------------------------
    #
    # Section caps are real ``AIS_Shape`` objects with proper BRep
    # topology (faces, edges, vertices). To let the user *measure*
    # against them in Measure mode we register a synthetic
    # ``ComponentInstance`` per cap into a pair of parallel pickable
    # registries on the viewer. The picking pipeline consults these
    # in addition to ``_uuid_to_ais`` / ``_uuid_to_instance``, so cap
    # picks resolve through the same code path as ordinary parts —
    # ``PickResult.instance_id`` points at the synthetic instance and
    # ``part.brep`` carries face / edge / vertex props extracted from
    # the cap compound. Visibility, isolation and the assembly tree
    # don't iterate the cap registries, so caps stay scoped to
    # picking and measurement only.

    def _section_cap_registries(self) -> tuple[
        dict[UUID, AIS_Shape], dict[UUID, ComponentInstance],
    ]:
        """(uuid→AIS, uuid→ComponentInstance) for cap picks; lazily created."""
        ais_map = getattr(self, "_section_cap_uuid_to_ais", None)
        if ais_map is None:
            ais_map = {}
            self._section_cap_uuid_to_ais = ais_map  # type: ignore[attr-defined]
        inst_map = getattr(self, "_section_cap_uuid_to_instance", None)
        if inst_map is None:
            inst_map = {}
            self._section_cap_uuid_to_instance = inst_map  # type: ignore[attr-defined]
        return ais_map, inst_map

    def _register_section_cap_instance(
        self,
        cap_ais: AIS_Shape,
        cap_local: Any,
        host_part_name: str | None,
    ) -> UUID | None:
        """Synthesize a ComponentInstance for *cap_ais* and register it for picks.

        Returns the new instance UUID on success, or ``None`` if BRep
        extraction fails. Index ordering of ``part.brep.faces`` /
        ``edges`` / ``vertices`` matches the AIS topology pick indices
        because both go through ``MapShapes`` (TShape identity), so
        topology indices the picker emits resolve straight into the
        synthetic part's BRep without any mapping table.
        """
        try:
            from robotics_olp.geometry.brep.extract import extract_brep
        except (ImportError, AttributeError):
            log.debug("section: extract_brep import failed", exc_info=True)
            return None
        try:
            brep = extract_brep(cap_local)
        except (TypeError, RuntimeError, AttributeError, ValueError):
            log.debug("section: extract_brep on cap failed", exc_info=True)
            return None
        # Empty caps would still register but their picks can't go
        # anywhere — bail to keep the registry tidy.
        if not (brep.faces or brep.edges or brep.vertices):
            return None
        label = host_part_name or "section cap"
        try:
            part = PartDefinition(
                occ_shape=cap_local,
                brep=brep,
                metadata=PartMetadata(name=f"Section cap ({label})"),
            )
            inst = ComponentInstance(part=part, name=part.metadata.name)
        except (TypeError, ValueError):
            log.debug("section: synthetic instance build failed", exc_info=True)
            return None
        ais_map, inst_map = self._section_cap_registries()
        ais_map[inst.id] = cap_ais
        inst_map[inst.id] = inst
        # Make the cap pickable at sub-shape granularity if Measure
        # mode is currently active. Browse mode is left untouched
        # (caps stay non-pickable until topology mode flips on).
        if getattr(self, "_global_topology_picking", False):
            self._activate_cap_topology_modes(cap_ais)
        return inst.id

    def _unregister_section_cap_instance(self, uid: UUID) -> None:
        """Drop the synthetic cap instance for *uid* from both registries."""
        ais_map = getattr(self, "_section_cap_uuid_to_ais", None)
        if ais_map is not None:
            ais_map.pop(uid, None)
        inst_map = getattr(self, "_section_cap_uuid_to_instance", None)
        if inst_map is not None:
            inst_map.pop(uid, None)
        # The picker keeps a per-instance shape-index map cache —
        # drop the cap's entry so the next click on a fresh cap
        # rebuilds against the new BRep, not the previous one.
        maps = getattr(self, "_measurement_shape_index_maps", None)
        if maps is not None:
            maps.pop(uid, None)

    def _unregister_cap_pickable_uids(self, entry: _SectionEntry) -> None:
        """Unregister every synthetic instance attached to *entry*'s caps."""
        if not entry.cap_pickable_uids:
            return
        for uid in entry.cap_pickable_uids:
            self._unregister_section_cap_instance(uid)
        entry.cap_pickable_uids.clear()

    def _activate_cap_topology_modes(self, cap_ais: AIS_Shape) -> None:
        """Activate face/edge/vertex AIS selection on a cap (Measure-mode parity)."""
        try:
            from robotics_olp.infrastructure.occ_viewer.viewer_constants import (
                AIS_SEL_EDGE,
                AIS_SEL_FACE,
                AIS_SEL_VERTEX,
            )
        except ImportError:
            return
        ctx = self._viewport.context
        try:
            ctx.Deactivate(cap_ais)
        except (TypeError, RuntimeError, AttributeError):
            pass
        for mode in (AIS_SEL_FACE, AIS_SEL_EDGE, AIS_SEL_VERTEX):
            try:
                ctx.Activate(cap_ais, mode)
            except (TypeError, RuntimeError, AttributeError):
                pass

    def _deactivate_cap_topology_modes(self, cap_ais: AIS_Shape) -> None:
        """Deactivate sub-shape selection on a cap (Browse-mode parity)."""
        ctx = self._viewport.context
        try:
            ctx.Deactivate(cap_ais)
        except (TypeError, RuntimeError, AttributeError):
            pass

    def _refresh_cap_topology_activation(self, *, topology: bool) -> None:
        """Sync cap pickability to *topology* (called by Measure-mode toggles)."""
        ais_map = getattr(self, "_section_cap_uuid_to_ais", None)
        if not ais_map:
            return
        for cap_ais in ais_map.values():
            if topology:
                self._activate_cap_topology_modes(cap_ais)
            else:
                self._deactivate_cap_topology_modes(cap_ais)

    def _clear_all_section_cap_registries(self) -> None:
        """Discard every cap registration (used on scene unload / clear)."""
        ais_map = getattr(self, "_section_cap_uuid_to_ais", None)
        inst_map = getattr(self, "_section_cap_uuid_to_instance", None)
        if ais_map is not None:
            ais_map.clear()
        if inst_map is not None:
            inst_map.clear()

    def _host_part_name_for_ais(
        self,
        host_ais: Any,
        uuid_to_instance: dict[UUID, ComponentInstance],
    ) -> str | None:
        """Best-effort short name of the part the cap was sliced out of."""
        uid_to_ais = getattr(self, "_uuid_to_ais", None) or {}
        for uid, ais in uid_to_ais.items():
            if ais is host_ais:
                inst = uuid_to_instance.get(uid)
                if inst is None:
                    return None
                name = inst.name or getattr(inst.part.metadata, "name", None)
                return str(name) if name else None
        return None

    def _remove_debug_edges_ais(self, entry: _SectionEntry) -> None:
        if not entry.debug_edges_ais:
            return
        ctx = self._viewport.context
        for ais in entry.debug_edges_ais:
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError, AttributeError):
                pass
        entry.debug_edges_ais.clear()

    def _set_cap_ais_visible(
        self, entry: _SectionEntry, visible: bool,
    ) -> None:
        for cap in entry.cap_ais:
            try:
                cap.SetVisible(visible)
            except (TypeError, RuntimeError, AttributeError):
                pass
        for ais in entry.debug_edges_ais:
            try:
                ais.SetVisible(visible)
            except (TypeError, RuntimeError, AttributeError):
                pass
