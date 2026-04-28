"""Top-level orchestrator: collects per-part jobs, dispatches the parallel BRep phase, then walks results to display caps. Companion helpers expose the cut plane in each part's local (identity) frame."""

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


class OccViewerSectionCapRebuildMixin:
    """``_rebuild_cap_ais_for_section`` plus ``_compute_local_inputs`` / ``_other_section_world_planes`` / ``_transform_planes_to_local``."""

    def _rebuild_cap_ais_for_section(self, entry: _SectionEntry) -> None:
        """Compute and display the cross-section cap for every visible part.

        Two-phase pipeline so the expensive C++ work can run in
        parallel and identical TShape instances can share results:

        Phase A (parallel, off the GUI thread):
          For each visible part build a "job" describing which
          ``TopoDS_TShape`` to cut and the cut plane *expressed in the
          shape's identity (T) frame*. The job runs
          ``BRepAlgoAPI_Common(big_face_at_pln_local, shape_T)`` to
          get the cap as a compound of faces in T-frame, then
          discretizes a hatch overlay also in T-frame. Identical
          ``(TShape, pln_local)`` pairs hit a controller-wide cache
          so an assembly of N copies of the same bolt only pays the
          boolean cost once.

        Phase B (main thread, sequential):
          Wrap each part's local-frame cap+hatch in fresh
          ``AIS_Shape`` objects, set per-instance colour, attach
          the section's clip planes, and ``ctx.SetLocation`` them
          to ``world_loc * nudge`` so they appear in the right
          place. AIS / OCCT context calls all happen here because
          the renderer is GIL-free C++ but not thread-safe with
          respect to context mutation.
        """
        ctx = self._viewport.context
        cfg = self._section_config()
        uid_to_ais = getattr(self, "_uuid_to_ais", None)
        self._remove_cap_ais(entry)
        self._remove_debug_edges_ais(entry)
        if not uid_to_ais:
            log.info("section: cap skipped — no _uuid_to_ais registry")
            return
        if not entry.state.cap_on:
            log.info("section: cap skipped — cap_on=False")
            return
        cap_color_default_q = _rgba_to_quantity(cfg.cap_color)
        tshape_color_cache = self._tshape_color_cache()
        debug_edge_color_q = Quantity_Color(
            1.0, 0.0, 0.0, Quantity_TOC_RGB,
        )
        pln_world = self._effective_pln(entry.state)
        n = self._effective_normal(entry.state)
        diag = 100.0
        try:
            res = self._scene_bbox_center_and_diag()
            if res is not None:
                diag = float(res[1]) or diag
        except (AttributeError, TypeError, RuntimeError):
            pass
        cap_offset_eps = max(1e-3, min(0.05, diag * 1e-5))
        other_clips = [
            e.clip for sid, e in
            self._ensure_section_planes().items()
            if sid != entry.state.id and e.state.enabled
        ]
        # Effective ``gp_Pln`` of every *other* enabled section, used by
        # the geometry phase to actually trim cap topology against the
        # other half-spaces (so measurements / picks see the visible
        # cap, not the full single-section one). Mirror of the GPU-level
        # ``other_clips`` above; the two run in parallel — clip planes
        # for the immediate visual, BRep clipping for the measurable
        # topology.
        other_planes_world = self._other_section_world_planes(
            entry.state.id,
        )

        # ----------------------------------------------------------
        # Phase A — collect per-part jobs (visibility / palette /
        # local-frame inputs) and run the geometry-heavy work in a
        # worker pool. Cache lookups dedupe identical ``(TShape,
        # pln_local)`` so an assembly of repeated parts pays one
        # boolean op per unique combination, regardless of how many
        # instances there are.
        # ----------------------------------------------------------
        jobs: list[_CapJob] = []
        parts_hidden = 0
        for ais in uid_to_ais.values():
            try:
                if not ctx.IsDisplayed(ais):
                    parts_hidden += 1
                    continue
            except (AttributeError, TypeError, RuntimeError):
                pass
            try:
                shape = ais.Shape()
            except (AttributeError, TypeError, RuntimeError):
                log.debug("cap: ais.Shape() failed", exc_info=True)
                continue
            try:
                loc = ctx.Location(ais)
            except (AttributeError, TypeError, RuntimeError):
                loc = None
            if loc is None:
                try:
                    loc = ais.LocalTransformation()
                except (AttributeError, TypeError, RuntimeError):
                    loc = None
            shape_iden, pln_local, world_loc = self._compute_local_inputs(
                shape, loc, pln_world,
            )
            other_pln_locals = self._transform_planes_to_local(
                world_loc, other_planes_world,
            )
            cap_color_q, palette_index = self._cap_style_for_shape(
                shape, tshape_color_cache, cap_color_default_q,
            )
            jobs.append(_CapJob(
                ais=ais,
                world_loc=world_loc,
                shape_iden=shape_iden,
                pln_local=pln_local,
                palette_index=palette_index,
                cap_color_q=cap_color_q,
                other_pln_locals=other_pln_locals,
            ))

        stats: dict[str, int] = {"skipped": 0, "no_edges": 0, "no_wires": 0, "no_face": 0}
        # Geometry phase: dispatch to worker pool. Per-job we get
        # back ``(cap_local, hatch_local, edges_local)``. The
        # ``BRepAlgoAPI_*`` calls release the GIL inside C++ so
        # the pool actually scales with cores.
        results = self._compute_geom_phase_parallel(jobs, diag, stats)

        # ----------------------------------------------------------
        # Phase B — wrap each result in AIS, colour it, place it
        # in world coords, and ``ctx.Display``. Strictly main
        # thread; any of these calls off-thread risks racing the
        # renderer.
        # ----------------------------------------------------------
        caps_made = 0
        edges_made = 0
        uuid_to_instance = getattr(self, "_uuid_to_instance", {}) or {}
        for job, (cap_local, hatch_local, edges_local) in zip(jobs, results):
            if _DEBUG_SECTION_EDGES and edges_local is not None:
                edges_ais = self._display_debug_edges_local(
                    edges_local, job.world_loc, debug_edge_color_q,
                    n, cap_offset_eps, other_clips,
                )
                if edges_ais is not None:
                    entry.debug_edges_ais.append(edges_ais)
                    edges_made += 1
            if cap_local is None:
                continue
            cap_ais = self._display_cap_local(
                cap_local=cap_local,
                world_loc=job.world_loc,
                cap_color_q=job.cap_color_q,
                n=n,
                cap_offset_eps=cap_offset_eps,
                scene_diag=diag,
                other_clips=other_clips,
            )
            if cap_ais is None:
                continue
            entry.cap_ais.append(cap_ais)
            caps_made += 1
            host_part_name = self._host_part_name_for_ais(
                job.ais, uuid_to_instance,
            )
            cap_uid = self._register_section_cap_instance(
                cap_ais=cap_ais,
                cap_local=cap_local,
                host_part_name=host_part_name,
            )
            if cap_uid is not None:
                entry.cap_pickable_uids.append(cap_uid)
            if hatch_local is not None:
                hatch_ais = self._display_hatch_local(
                    hatch_local=hatch_local,
                    world_loc=job.world_loc,
                    cap_local=cap_local,
                    n=n,
                    cap_offset_eps=cap_offset_eps,
                    scene_diag=diag,
                    other_clips=other_clips,
                )
                if hatch_ais is not None:
                    entry.cap_ais.append(hatch_ais)
        log.info(
            "section: rebuilt — caps=%d, debug-edges=%d, "
            "stats(skipped=%d no-edges=%d no-wires=%d no-face=%d), "
            "hidden=%d, visible=%d, total=%d part(s)",
            caps_made,
            edges_made,
            stats.get("skipped", 0),
            stats.get("no_edges", 0),
            stats.get("no_wires", 0),
            stats.get("no_face", 0),
            parts_hidden,
            len(jobs),
            len(jobs) + parts_hidden,
        )


    def _compute_local_inputs(
        self,
        shape: Any,
        loc: Any | None,
        pln_world: gp_Pln,
    ) -> tuple[Any, gp_Pln, Any | None]:
        """Express the cut in the part's identity (T) frame.

        Returns ``(shape_iden, pln_local, world_loc)``:

        * ``shape_iden`` — the same ``TopoDS_Shape`` with its
          intrinsic location stripped (so the boolean kernel
          works in the underlying TShape's identity frame).
        * ``pln_local`` — the section plane expressed in that
          identity frame, so an assembly of N copies of the same
          bolt all map to the *same* ``pln_local`` whenever the
          cut is at the same offset relative to each bolt — that's
          the cache hit.
        * ``world_loc`` — the ``TopLoc_Location`` to apply at
          display time so the cap re-emerges at the right world
          spot (combination of the AIS context location and the
          shape's intrinsic location). ``None`` means identity.
        """
        try:
            from OCC.Core.TopLoc import TopLoc_Location
        except ImportError:
            return shape, pln_world, loc
        try:
            intrinsic = shape.Location()
        except (AttributeError, TypeError, RuntimeError):
            intrinsic = TopLoc_Location()
        intrinsic_id = True
        try:
            intrinsic_id = bool(intrinsic.IsIdentity())
        except (AttributeError, TypeError, RuntimeError):
            intrinsic_id = True
        loc_id = True
        if loc is not None:
            try:
                loc_id = bool(loc.IsIdentity())
            except (AttributeError, TypeError, RuntimeError):
                loc_id = False
        if loc_id and intrinsic_id:
            return shape, pln_world, None
        # Compose: world_loc = loc * intrinsic
        if loc_id:
            world_loc = intrinsic
        elif intrinsic_id:
            world_loc = loc
        else:
            try:
                world_loc = loc.Multiplied(intrinsic)
            except (AttributeError, TypeError, RuntimeError):
                try:
                    world_loc = loc * intrinsic
                except (AttributeError, TypeError, RuntimeError):
                    world_loc = loc
        # Strip intrinsic location so the boolean op runs in T-frame.
        if intrinsic_id:
            shape_iden = shape
        else:
            try:
                shape_iden = shape.Located(TopLoc_Location())
            except (AttributeError, TypeError, RuntimeError):
                shape_iden = shape
        # Plane in T-frame: invert world_loc.
        try:
            inv_trsf = world_loc.Inverted().Transformation()
            pln_local = pln_world.Transformed(inv_trsf)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("cap: pln_world->pln_local failed", exc_info=True)
            return shape, pln_world, loc
        return shape_iden, pln_local, world_loc

    def _other_section_world_planes(
        self, exclude_sid: UUID,
    ) -> tuple[gp_Pln, ...]:
        """Effective ``gp_Pln`` of every enabled section other than *exclude_sid*.

        Each plane carries its kept-side direction as its axis (i.e.
        flip is already baked in via :meth:`_effective_normal`), so a
        downstream consumer just reads ``pln.Axis().Direction()`` to
        know which half-space to keep.
        """
        out: list[gp_Pln] = []
        for sid, entry in self._ensure_section_planes().items():
            if sid == exclude_sid:
                continue
            if not entry.state.enabled:
                continue
            try:
                out.append(self._effective_pln(entry.state))
            except (AttributeError, TypeError, RuntimeError):
                log.debug("section: _effective_pln failed", exc_info=True)
        return tuple(out)

    @staticmethod
    def _transform_planes_to_local(
        world_loc: Any | None, planes_world: tuple[gp_Pln, ...],
    ) -> tuple[gp_Pln, ...]:
        """Express *planes_world* in the part's identity (T) frame.

        Mirror of the inverse-transform step inside
        :meth:`_compute_local_inputs`: we just apply the same
        ``world_loc.Inverted().Transformation()`` to every plane so
        the multi-section clipper runs in the cap's own frame.
        """
        if not planes_world:
            return ()
        if world_loc is None:
            return planes_world
        try:
            inv_trsf = world_loc.Inverted().Transformation()
        except (AttributeError, TypeError, RuntimeError):
            return planes_world
        out: list[gp_Pln] = []
        for pln in planes_world:
            try:
                out.append(pln.Transformed(inv_trsf))
            except (AttributeError, TypeError, RuntimeError):
                out.append(pln)
        return tuple(out)

