"""TShape-keyed cache of cap+edges+hatch geometry plus the thread-pool dispatcher that fills it."""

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
    cap_geom_max_workers_requested,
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


class OccViewerSectionCacheMixin:
    """``_section_geom_cache`` / ``_compute_geom_phase_parallel`` / ``_cached_or_compute_cap`` / ``invalidate_section_geom_cache``."""

    @staticmethod
    def _plane_local_key(
        pln_local: gp_Pln, scene_diag: float,
    ) -> tuple[int, int, int, int]:
        """Quantize a ``gp_Pln`` for use as a cache dict key.

        Two planes that round to the same key share cached cap
        geometry. We quantize the unit normal to ~1e-5 rad
        precision and the signed distance from origin to a
        sub-µm grid scaled by the scene size — both well below
        any visible artefact, both tight enough that nominally
        identical instances dedupe.
        """
        try:
            ax = pln_local.Axis()
            d = ax.Direction()
            o = ax.Location()
            nx, ny, nz = d.X(), d.Y(), d.Z()
            ox, oy, oz = o.X(), o.Y(), o.Z()
            dist = ox * nx + oy * ny + oz * nz
        except (AttributeError, TypeError, RuntimeError):
            return (0, 0, 0, 0)
        norm_q = 1e-5
        dist_q = max(1e-9, scene_diag * 1e-7)
        return (
            int(round(nx / norm_q)),
            int(round(ny / norm_q)),
            int(round(nz / norm_q)),
            int(round(dist / dist_q)),
        )

    def _section_geom_cache(
        self,
    ) -> list[tuple[Any, dict[tuple, dict[str, Any]]]]:
        """Per-TShape geometry cache (lazy-init).

        Outer list: ``[(canonical_shape, plane_dict), ...]`` matched
        by ``IsSame()`` (TShape pointer identity). Inner dict keyed
        by :meth:`_plane_local_key`, value::

            {
                "cap": cap_T_compound | None,
                "hatch": {palette_index: hatch_T_compound | None},
                "edges": edges_T_compound | None,
            }

        ``None`` entries are negative cache results (we tried and
        the geometry doesn't intersect / Common refused / etc.) —
        repeating the work would just produce the same ``None``.
        """
        cache = getattr(self, "_section_geom_cache_list", None)
        if cache is None:
            cache = []
            self._section_geom_cache_list = cache
        return cache

    def _section_geom_cache_lookup(
        self, shape: Any,
    ) -> dict[tuple, dict[str, Any]]:
        """Find / allocate the inner plane-dict for *shape*'s TShape."""
        cache = self._section_geom_cache()
        for canonical, plane_dict in cache:
            try:
                if canonical.IsSame(shape):
                    return plane_dict
            except (AttributeError, TypeError, RuntimeError):
                continue
        plane_dict: dict[tuple, dict[str, Any]] = {}
        cache.append((shape, plane_dict))
        return plane_dict

    def invalidate_section_geom_cache(self) -> None:
        """Drop all cached cap/hatch geometry (call on model reload).

        Cached geometry references concrete ``TopoDS_TShape``
        handles from the old scene; freeing the scene without
        clearing this would leave dangling C++ refs. Safe to call
        any time — next rebuild repopulates lazily.
        """
        cache = getattr(self, "_section_geom_cache_list", None)
        if cache is not None:
            cache.clear()

    def _compute_geom_phase_parallel(
        self,
        jobs: list[_CapJob],
        scene_diag: float,
        stats: dict[str, int],
    ) -> list[tuple[Any | None, Any | None, Any | None]]:
        """Compute ``(cap_local, hatch_local, edges_local)`` for each job.

        The boolean / classifier work releases the GIL inside
        OCCT's C++ kernel, so a thread-pool actually scales —
        single-threaded the same loop pegs one core while the
        rest sit idle. Worker count defaults to ``os.cpu_count()``
        (capped by pending ``misses``); set
        ``ROBOTICS_OLP_CAP_GEOM_MAX_WORKERS`` to clamp on very
        large machines. We dedupe via the per-TShape cache before
        ever touching the pool: identical jobs get a cache-hit
        result and never enter the worker queue.

        Display-side OCCT calls (``ctx.Display`` / ``SetLocation``)
        stay strictly on the main thread because the renderer is
        not safe against concurrent context mutation; this method
        only does *geometry*.
        """
        results: list[tuple[Any | None, Any | None, Any | None]] = [
            (None, None, None) for _ in jobs
        ]
        # Phase 1: cache lookup (cheap, single-threaded). For each
        # job we look up its TShape slot; if both cap and hatch
        # are present we drop the result straight in and skip the
        # worker phase entirely. If the cap is cached but the
        # hatch isn't (rare — palette_index is stable per TShape),
        # we pass the cached cap into the worker so it only
        # rebuilds the hatch.
        # ``misses`` carries: (job_index, plane_dict, key,
        # existing_cap, existing_edges) — the last two are
        # ``None`` if the worker should compute them, otherwise
        # they're just forwarded.
        misses: list[
            tuple[int, dict[tuple, dict[str, Any]], tuple, Any | None, Any | None]
        ] = []
        for idx, job in enumerate(jobs):
            plane_dict = self._section_geom_cache_lookup(job.shape_iden)
            # Cache key spans the primary plane *plus* every other
            # section's plane in the same identity frame. Without the
            # extra component a job that previously cached a single-
            # section cap would resurrect that stale, untrimmed
            # geometry the moment a second section appeared.
            others_key = tuple(sorted(
                self._plane_local_key(p, scene_diag)
                for p in job.other_pln_locals
            ))
            key = (
                self._plane_local_key(job.pln_local, scene_diag),
                others_key,
            )
            slot = plane_dict.get(key)
            if slot is not None:
                cap = slot.get("cap")
                hatch_for_pal = slot.get("hatch", {})
                hatch = hatch_for_pal.get(job.palette_index)
                edges = slot.get("edges")
                if cap is None or hatch is not None or job.palette_index < 0:
                    # Fully cached (or cap is a known-failure /
                    # hatch is suppressed by palette<0): no work.
                    results[idx] = (cap, hatch, edges)
                    continue
                # Cap cached, hatch not yet built for this
                # palette: forward the cap so the worker just
                # builds hatch.
                misses.append((idx, plane_dict, key, cap, edges))
                continue
            misses.append((idx, plane_dict, key, None, None))

        if not misses:
            return results

        try:
            from concurrent.futures import ThreadPoolExecutor
        except ImportError:
            ThreadPoolExecutor = None  # type: ignore[assignment]

        def _work(
            miss_entry: tuple[int, Any, Any, Any | None, Any | None],
        ) -> tuple[int, dict[str, Any], dict[str, int]]:
            job_idx, _pd, _k, existing_cap, existing_edges = miss_entry
            job = jobs[job_idx]
            local_stats: dict[str, int] = {}
            if existing_cap is not None:
                cap = existing_cap
                edges_local = existing_edges
            else:
                cap = self._cached_or_compute_cap(
                    job.shape_iden, job.pln_local, local_stats,
                )
                edges_local = None
                if _DEBUG_SECTION_EDGES:
                    edges_local = self._section_edges_compound(
                        job.shape_iden, job.pln_local,
                    )
            # Multi-section topology trim: split the single-section
            # cap against every *other* active section's kept half-
            # space so the BRep we hand to AIS/picks/measurements
            # only contains the visible part. Without this the
            # underlying TopoDS face still extends into the slice
            # another section has removed, and a measurement on a
            # clipped edge reports the original (un-trimmed) length
            # — even though the GPU clip plane visually hides the
            # remainder.
            if cap is not None and job.other_pln_locals:
                cap = self._clip_cap_by_other_planes_local(
                    cap, job.other_pln_locals,
                )
                # Drop debug edges if the cap is now empty: the
                # edges reflect the *primary* section only and would
                # otherwise outlive the (now-removed) cap.
                if cap is None and edges_local is not None:
                    edges_local = None
            hatch_local: Any | None = None
            if cap is not None and job.palette_index >= 0:
                hatch_local = self._build_hatch_compound(
                    cap, job.pln_local, job.palette_index, scene_diag,
                )
            return job_idx, {
                "cap": cap,
                "hatch": hatch_local,
                "edges": edges_local,
            }, local_stats

        cpu = os.cpu_count() or 4
        wm_req = cap_geom_max_workers_requested()
        base = wm_req if wm_req is not None else cpu
        max_workers = max(1, min(base, len(misses)))
        if ThreadPoolExecutor is None or max_workers == 1:
            outputs = [_work(m) for m in misses]
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                outputs = list(ex.map(_work, misses))

        for (job_idx, payload, local_stats), miss_entry in zip(
            outputs, misses,
        ):
            _idx2, plane_dict, key, _ec, _ee = miss_entry
            for k, v in local_stats.items():
                stats[k] = stats.get(k, 0) + v
            cap = payload["cap"]
            hatch_local = payload["hatch"]
            edges_local = payload["edges"]
            slot = plane_dict.setdefault(key, {
                "cap": None, "hatch": {}, "edges": None,
            })
            slot["cap"] = cap
            slot["edges"] = edges_local
            pal = jobs[job_idx].palette_index
            if pal >= 0 and cap is not None:
                slot.setdefault("hatch", {})[pal] = hatch_local
            results[job_idx] = (cap, hatch_local, edges_local)
        return results

    def _cached_or_compute_cap(
        self, shape_iden: Any, pln_local: gp_Pln, stats: dict[str, int],
    ) -> Any | None:
        """Compute one cap in the supplied (T-identity) frame.

        Thin wrapper that just calls :meth:`_compute_section_geometry`
        with ``loc=None`` (we already stripped the location). Kept as
        its own method so the worker pool dispatch above stays
        readable, and so the future "cap-only short-circuit" path
        (skip the wire-stitch fallback when Common succeeds) has a
        single landing site.
        """
        cap, _edges = self._compute_section_geometry(
            shape_iden, pln_local, loc=None, stats=stats,
        )
        return cap

