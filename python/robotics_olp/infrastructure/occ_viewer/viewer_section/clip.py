"""Clip-plane construction and view-level attachment. Owns the ``Graphic3d_ClipPlane`` lifecycle along with cap-AIS clip-attachment helpers used by the picking / overlay paths."""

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


class OccViewerSectionClipMixin:
    """``_build_clip_plane`` / ``_apply_state_to_clip`` / ``_attach_clip_plane_to_view`` / ``attach_other_section_clips_to_cap_overlay``."""

    def _build_clip_plane(self, state: SectionPlaneState) -> Graphic3d_ClipPlane:
        """Build a ``Graphic3d_ClipPlane`` for the geometry clip only.

        We keep ``SetCapping(False)`` permanently — the cap fill is
        produced by real geometry (``BRepAlgoAPI_Section`` →
        ``BRepBuilderAPI_MakeFace``) and shown as an ``AIS_Shape``
        overlay; OCCT's stencil-based cap pass is unreliable on
        macOS Core-profile GL and produced different "missing patch"
        artefacts than the boolean path. The ``Graphic3d_ClipPlane``
        is now strictly responsible for cutting the *visible model*
        in half.
        """
        cfg = self._section_config()
        clip = Graphic3d_ClipPlane(self._effective_pln(state))
        clip.SetOn(bool(state.enabled))
        try:
            clip.SetCapping(False)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("Graphic3d_ClipPlane.SetCapping(False) failed", exc_info=True)
        log.info(
            "section: clip plane built — on=%s cap=%s (real-geometry, "
            "stencil disabled) hatch=%s color=%s",
            bool(clip.IsOn()),
            bool(state.cap_on),
            cfg.cap_hatch_on,
            cfg.cap_color,
        )
        return clip

    def _effective_normal(self, state: SectionPlaneState) -> tuple[float, float, float]:
        """Unit normal of the live plane — negated when ``state.flipped``."""
        nx, ny, nz = _normalize_vec3(state.normal)
        if state.flipped:
            return (-nx, -ny, -nz)
        return (nx, ny, nz)

    def _effective_origin(self, state: SectionPlaneState) -> tuple[float, float, float]:
        """Plane location = ``state.origin + offset_mm * reference_normal``.

        Offset slides along the *reference* normal (not the flipped
        normal), so Flip only changes which half is kept — the plane
        itself stays at the same world location. Any other convention
        makes Flip also teleport the plane across the bbox and makes
        the spinner jump around between flip states.
        """
        nx, ny, nz = _normalize_vec3(state.normal)
        ox, oy, oz = state.origin
        t = float(state.offset_mm)
        return (ox + t * nx, oy + t * ny, oz + t * nz)

    def _effective_pln(self, state: SectionPlaneState) -> gp_Pln:
        """``gp_Pln`` passed to ``Graphic3d_ClipPlane.SetEquation``.

        OCCT clips the half-space where ``n·(p - origin) < 0`` and keeps
        ``>= 0`` — i.e. the kept half is *on the normal side*. Flipping
        ``state.normal`` therefore swaps which half disappears; that's
        the observable effect of the Flip button.
        """
        px, py, pz = self._effective_origin(state)
        nx, ny, nz = self._effective_normal(state)
        return gp_Pln(gp_Pnt(px, py, pz), gp_Dir(nx, ny, nz))

    def _effective_preview_pln(self, state: SectionPlaneState) -> gp_Pln:
        """Preview plane = clip plane nudged ε into the kept half-space.

        The translucent preview rectangle lives on the *view* and
        would otherwise be clipped by its own ``Graphic3d_ClipPlane``
        (it sits exactly on the cut). Nudging it by a tiny ε along the
        effective normal puts it on the kept side so it renders in
        full, while the displacement is well below any visible
        precision (≤ 1 µm for a 1 m part).
        """
        px, py, pz = self._effective_origin(state)
        nx, ny, nz = self._effective_normal(state)
        # Scale ε to the scene so it's always imperceptible but
        # reliably larger than OCCT's clipping epsilon. Floors at
        # 1e-3 mm for tiny scenes and caps at 1e-1 mm for huge ones.
        corners = getattr(self, "_cached_bbox_corners", None)
        if corners:
            xs = [c[0] for c in corners]
            ys = [c[1] for c in corners]
            zs = [c[2] for c in corners]
            diag = (
                (max(xs) - min(xs)) ** 2
                + (max(ys) - min(ys)) ** 2
                + (max(zs) - min(zs)) ** 2
            ) ** 0.5
        else:
            diag = 1000.0
        eps = max(1e-3, min(1e-1, diag * 1e-5))
        return gp_Pln(
            gp_Pnt(px + eps * nx, py + eps * ny, pz + eps * nz),
            gp_Dir(nx, ny, nz),
        )

    def _apply_state_to_clip(self, entry: _SectionEntry) -> None:
        """Push ``entry.state`` into the live ``Graphic3d_ClipPlane``."""
        clip = entry.clip
        state = entry.state
        try:
            clip.SetEquation(self._effective_pln(state))
        except (AttributeError, TypeError, RuntimeError):
            log.debug("Graphic3d_ClipPlane.SetEquation failed", exc_info=True)
        try:
            clip.SetCapping(False)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("Graphic3d_ClipPlane.SetCapping(False) failed", exc_info=True)
        try:
            clip.SetOn(state.enabled)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("Graphic3d_ClipPlane.SetOn failed", exc_info=True)
        if entry.preview_ais is not None:
            try:
                entry.preview_ais.SetVisible(
                    bool(state.enabled and state.preview_visible),
                )
            except (AttributeError, TypeError, RuntimeError):
                pass
        # Manipulator handles ride along with the preview's visibility
        # so disabling clip or hiding the gizmo via the panel hides
        # them in one place.
        self._set_section_gizmo_visible(
            entry, bool(state.enabled and state.preview_visible),
        )
        # View-level clipping reads the plane equation directly each
        # frame, so a plain Redraw is enough — no per-AIS Redisplay
        # walk needed.

    def _attach_clip_plane_to_view(self, entry: _SectionEntry) -> None:
        """Attach the section's clip plane to every regular instance AIS.

        OCCT applies ``V3d_View.AddClipPlane`` to **every** Z-layer,
        including ``Topmost``, so a view-level clip would also amputate
        hover highlights, dimension lines / text, the scene coordinate
        trihedron and any other overlay sitting on top of model
        geometry. Attaching the same ``Graphic3d_ClipPlane`` to each
        model AIS keeps the cut applied to bodies (and their wireframe
        overlays) while leaving overlays / gizmos / trihedron entirely
        unclipped — they simply never hold the plane.

        Cap AIS for *other* sections still need this section's plane
        too (so a cap doesn't bleed past a newer cut); that's already
        wired through :meth:`_attach_clip_to_existing_caps` /
        :meth:`_detach_clip_from_existing_caps`.

        Flip / offset / enable updates still work because we re-use
        the same ``Graphic3d_ClipPlane`` object and mutate its equation
        via :meth:`_apply_state_to_clip`; OCCT picks up the new equation
        on the next redraw regardless of where the plane is attached.
        """
        clip = entry.clip
        uid_to_ais = getattr(self, "_uuid_to_ais", None) or {}
        wf_overlays = getattr(self, "_wf_edge_overlays", None) or {}
        attached = 0
        for ais in uid_to_ais.values():
            try:
                ais.AddClipPlane(clip)
                attached += 1
            except (AttributeError, TypeError, RuntimeError):
                log.debug(
                    "section: per-instance AddClipPlane failed",
                    exc_info=True,
                )
        for wf in wf_overlays.values():
            try:
                wf.AddClipPlane(clip)
            except (AttributeError, TypeError, RuntimeError):
                log.debug(
                    "section: per-overlay AddClipPlane failed",
                    exc_info=True,
                )
        log.info(
            "section: clip plane attached to %d instance(s) (object-level)",
            attached,
        )

    def _detach_clip_plane_from_view(self, entry: _SectionEntry) -> None:
        """Remove this section's clip plane from every instance / wireframe overlay."""
        clip = entry.clip
        uid_to_ais = getattr(self, "_uuid_to_ais", None) or {}
        wf_overlays = getattr(self, "_wf_edge_overlays", None) or {}
        for ais in uid_to_ais.values():
            try:
                ais.RemoveClipPlane(clip)
            except (AttributeError, TypeError, RuntimeError):
                log.debug(
                    "section: per-instance RemoveClipPlane failed",
                    exc_info=True,
                )
        for wf in wf_overlays.values():
            try:
                wf.RemoveClipPlane(clip)
            except (AttributeError, TypeError, RuntimeError):
                log.debug(
                    "section: per-overlay RemoveClipPlane failed",
                    exc_info=True,
                )
        # Defensive: an older code path used ``V3d_View.AddClipPlane``
        # so detach there too in case any historical state lingers.
        try:
            self._viewport.view.RemoveClipPlane(clip)
        except (AttributeError, TypeError, RuntimeError):
            pass

    def attach_active_section_clips_to_ais(self, ais: Any) -> None:
        """Attach every active section's clip plane to *ais*.

        Used by the loader when displaying new instance / wireframe AIS
        objects after sections have already been created — without this,
        late-arriving bodies wouldn't be cut by existing sections.
        """
        planes = self._ensure_section_planes()
        if not planes:
            return
        for entry in planes.values():
            try:
                ais.AddClipPlane(entry.clip)
            except (AttributeError, TypeError, RuntimeError):
                log.debug(
                    "section: late AddClipPlane failed", exc_info=True,
                )

    def _owning_section_sid_for_cap_uid(self, cap_uid: UUID) -> UUID | None:
        """Return the section UUID that owns *cap_uid*, or ``None`` if not a cap."""
        planes = getattr(self, "_section_planes", None)
        if not planes:
            return None
        for sid, entry in planes.items():
            if cap_uid in entry.cap_pickable_uids:
                return sid
        return None

    def attach_other_section_clips_to_cap_overlay(
        self, ais: Any, cap_uid: UUID,
    ) -> None:
        """Attach **other** active sections' clip planes to a cap-owned overlay.

        A cap face represents the cross-section of a body against its
        *own* section plane — attaching that section's clip plane
        would amputate the cap entirely (it sits exactly on the cut
        plane). But when **another** section is active and intersects
        the cap region, the cap visually only exists in the volume
        kept by **all** sections; without this hover / selection
        overlays would paint the *full* cap face, including the
        slice that another section has already removed.

        Mirrors the geometry-time logic in :meth:`_rebuild_cap_ais_for_section`,
        which feeds the cap *AIS itself* with ``other_clips`` for the
        same reason.
        """
        if ais is None:
            return
        own_sid = self._owning_section_sid_for_cap_uid(cap_uid)
        planes = self._ensure_section_planes()
        if not planes:
            return
        for sid, entry in planes.items():
            if sid == own_sid:
                continue
            if not entry.state.enabled:
                continue
            try:
                ais.AddClipPlane(entry.clip)
            except (AttributeError, TypeError, RuntimeError):
                log.debug(
                    "cap overlay: AddClipPlane(other section) failed",
                    exc_info=True,
                )

    def _attach_clip_to_existing_caps(
        self, clip: Graphic3d_ClipPlane,
    ) -> None:
        """Attach *clip* to every cap / debug-edge AIS of existing sections.

        Called when a new section is added: its clip plane must clip
        every pre-existing cap so those caps don't bleed into the
        region the new section has removed.
        """
        for entry in self._ensure_section_planes().values():
            for ais in (*entry.cap_ais, *entry.debug_edges_ais):
                try:
                    ais.AddClipPlane(clip)
                except (AttributeError, TypeError, RuntimeError):
                    log.debug(
                        "cap: AddClipPlane(new section) on existing cap failed",
                        exc_info=True,
                    )

    def _detach_clip_from_existing_caps(
        self, clip: Graphic3d_ClipPlane,
    ) -> None:
        """Remove *clip* from every cap AIS of remaining sections.

        Called when a section is removed: its clip plane is going away
        and must no longer clip other sections' caps.
        """
        for entry in self._ensure_section_planes().values():
            for ais in (*entry.cap_ais, *entry.debug_edges_ais):
                try:
                    ais.RemoveClipPlane(clip)
                except (AttributeError, TypeError, RuntimeError):
                    log.debug(
                        "cap: RemoveClipPlane on existing cap failed",
                        exc_info=True,
                    )
