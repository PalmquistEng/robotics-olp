"""Section (cutting-plane) rendering on top of the AIS viewer.

Owns the live ``Graphic3d_ClipPlane`` handles and the translucent
plane-preview AIS shown to the user. Public API returns UUIDs that
the UI layer stores in its :class:`SectionPlaneState` objects.

The plane the user conceptually sees is::

    origin_eff = origin + offset_mm * normal
    normal_eff = -normal if flipped else normal

Only ``origin_eff`` / ``normal_eff`` make it into the OCCT equation —
the reference ``origin`` / ``normal`` stay stable so the offset
spinner behaves as a simple linear slider along a fixed axis.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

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
from robotics_olp.domain.model.section import SectionPlaneState, SectionSource

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerSectionConfig

log = logging.getLogger(__name__)


# Diagnostic: set ``ROBOTICS_OLP_NO_PREVIEW=1`` to skip creating the
# translucent preview rectangle. The preview sits exactly on the cut
# plane (ε-nudged) and, even though its fragments are semi-transparent,
# it still writes to the depth buffer — which, in the wrong pass order,
# can hide the cap fill drawn by OCCT's stencil pass. Running without
# the preview lets us isolate whether the cap is actually being drawn
# at all.
_SKIP_PREVIEW = os.environ.get("ROBOTICS_OLP_NO_PREVIEW", "").lower() in {"1", "true", "yes"}


# Cap rendering: pure boolean. We build *real* cap faces using
# ``BRepAlgoAPI_Section`` to get the intersection curves, stitch
# them into closed wires, classify outer-vs-hole by spatial
# containment, and display the result as ``AIS_Shape``. This gives
# us correct geometry that works with picking and measurement, and
# is stable across OpenGL backends — OCCT's stencil-based cap
# (``Graphic3d_ClipPlane.SetCapping(True)``) is silently broken on
# macOS Core-profile GL and we no longer attempt to use it.

# Diagnostic: visualise the raw section edges (the curves
# ``BRepAlgoAPI_Section`` produces) as red ``AIS_Shape``. Helps
# diagnose cap-fill failures by showing whether the
# *intersection* step found anything — if the red edges are
# present but the cap face isn't, the cap pipeline (Common /
# wire-stitch fallback) is at fault.
#
# Default off because computing the edges runs a second boolean
# op (``BRepAlgoAPI_Section``) on top of the ``BRepAlgoAPI_Common``
# we already do for the cap, roughly doubling rebuild cost on
# large assemblies. Set ``ROBOTICS_OLP_SECTION_DEBUG=1`` to
# enable when investigating cap issues.
_DEBUG_SECTION_EDGES = os.environ.get(
    "ROBOTICS_OLP_SECTION_DEBUG", "0",
).lower() in {"1", "true", "yes"}

# Cross-hatching of cap faces in the engineering-drawing
# convention (different hatch direction per part instance, in
# 45° steps). The hatch is rendered as real line geometry —
# parallel lines clipped to each cap face by
# ``IntCurvesFace_Intersector`` and shown as a thin black
# wireframe ``AIS_Shape`` overlaid on the solid-coloured cap.
# We don't use OCCT's ``Aspect_IS_HATCH`` interior style
# because it leaves the inter-line gaps transparent (so you
# can see straight through the cap), and on macOS Core-profile
# GL the stipple rendering is unreliable anyway. Set
# ``ROBOTICS_OLP_CAP_HATCH=0`` to disable the overlay if the
# extra geometry slows rebuilds too much on your hardware.
_CAP_HATCH_ENABLED = os.environ.get(
    "ROBOTICS_OLP_CAP_HATCH", "1",
).lower() in {"1", "true", "yes"}


@dataclass
class _SectionEntry:
    """Live viewer state for one section plane."""

    state: SectionPlaneState
    clip: Graphic3d_ClipPlane
    preview_ais: AIS_Shape | None = None
    # Computed cross-section cap AIS, one per clipped part. We draw
    # these ourselves because OCCT's stencil-based capping is
    # unreliable on macOS Core-profile OpenGL — see
    # :meth:`_rebuild_cap_ais_for_section`.
    cap_ais: list[AIS_Shape] = None  # type: ignore[assignment]
    # Diagnostic AIS showing the raw section edges (red wireframe).
    # One per part that produced edges. Toggled on by
    # ``_DEBUG_SECTION_EDGES``.
    debug_edges_ais: list[AIS_Shape] = None  # type: ignore[assignment]
    # Cached scene bbox corners (world-space, 8 floats×3) so pose-only
    # updates (offset / flip) don't walk the scene again. Set to an
    # empty tuple when no bbox is available.
    scene_bbox_corners: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if self.cap_ais is None:
            self.cap_ais = []
        if self.debug_edges_ais is None:
            self.debug_edges_ais = []


@dataclass
class _SavedRenderParams:
    """Snapshot of RenderingParams fields we toggle for cap-compatible drawing.

    OCCT's stencil-based capping pass is silently broken by a few
    modern rendering features — we flip them off while any section
    plane is active and restore them when the last section goes away.
    """

    transparency_method: int = 0
    to_enable_depth_prepass: bool = False
    is_shadow_enabled: bool = False
    to_enable_alpha_to_coverage: bool = False
    shading_model: int = 0
    captured: bool = False


def _rgba_to_quantity(rgba: tuple[float, float, float, float]) -> Quantity_Color:
    r, g, b, _a = rgba
    return Quantity_Color(float(r), float(g), float(b), Quantity_TOC_RGB)


def _normalize_vec3(v: Point3) -> tuple[float, float, float]:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    n = (x * x + y * y + z * z) ** 0.5
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    return (x / n, y / n, z / n)


def _count_explorer(explorer: Any) -> int:
    """Count visits of a ``TopExp_Explorer`` (no-op fallback returns -1)."""
    try:
        n = 0
        while explorer.More():
            n += 1
            explorer.Next()
        return n
    except (AttributeError, RuntimeError, TypeError):
        return -1


class OccViewerSectionMixin:
    """Cutting-plane rendering: ``add_section`` / update / remove.

    Sections are attached to the ``V3d_View`` (not individual AIS)
    so they clip the entire scene, including overlays.
    """

    _section_planes: dict[UUID, _SectionEntry]

    # ------------------------------------------------------------------
    # Config accessor — lazy so existing __init__ doesn't have to change
    # when the config is piped through later.
    # ------------------------------------------------------------------

    def _section_config(self) -> "ViewerSectionConfig":
        cfg = getattr(self, "_section_cfg", None)
        if cfg is not None:
            return cfg
        from robotics_olp.config.models import ViewerSectionConfig
        cfg = ViewerSectionConfig()
        self._section_cfg = cfg
        return cfg

    def set_section_config(self, cfg: "ViewerSectionConfig") -> None:
        """Controller hook to inject the project-level ``ViewerSectionConfig``."""
        self._section_cfg = cfg

    def _ensure_section_planes(self) -> dict[UUID, _SectionEntry]:
        planes = getattr(self, "_section_planes", None)
        if planes is None:
            planes = {}
            self._section_planes = planes
        return planes

    # ------------------------------------------------------------------
    # Cap-rebuild debounce
    # ------------------------------------------------------------------
    #
    # Cap geometry is expensive: ``BRepAlgoAPI_Splitter`` runs once per
    # part, and big assemblies (~1700 parts) cost several hundred
    # milliseconds per rebuild. Dragging the offset slider would
    # otherwise trigger dozens of rebuilds per second. We coalesce all
    # pose updates that arrive within ``_CAP_REBUILD_DELAY_MS`` into a
    # single rebuild, so interactive drag only pays the cap cost once
    # after the user pauses.
    _CAP_REBUILD_DELAY_MS = 150

    def _schedule_cap_rebuild(self, entry: _SectionEntry) -> None:
        pending = getattr(self, "_cap_rebuild_pending", None)
        if pending is None:
            pending = set()
            self._cap_rebuild_pending = pending
        pending.add(entry.state.id)

        timer = getattr(self, "_cap_rebuild_timer", None)
        if timer is None:
            timer = QTimer()
            timer.setSingleShot(True)
            timer.timeout.connect(self._flush_pending_cap_rebuilds)
            self._cap_rebuild_timer = timer
        timer.start(self._CAP_REBUILD_DELAY_MS)

    def _flush_pending_cap_rebuilds(self) -> None:
        pending = getattr(self, "_cap_rebuild_pending", None) or set()
        self._cap_rebuild_pending = set()
        planes = self._ensure_section_planes()
        for sid in pending:
            entry = planes.get(sid)
            if entry is None:
                continue
            if not (entry.state.enabled and entry.state.cap_on):
                continue
            self._rebuild_cap_ais_for_section(entry)
        self._redraw_view()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_section(
        self,
        *,
        origin: Point3,
        normal: Point3,
        name: str = "Section",
        source: SectionSource = SectionSource.CUSTOM,
        offset_mm: float = 0.0,
        flipped: bool = False,
        cap_on: bool = True,
        enabled: bool = True,
        ref_pick: Any | None = None,
    ) -> UUID:
        """Create a new section plane and display it. Returns its id."""
        nx, ny, nz = _normalize_vec3(normal)
        state = SectionPlaneState(
            name=name,
            source=source,
            origin=(float(origin[0]), float(origin[1]), float(origin[2])),
            normal=(nx, ny, nz),
            offset_mm=float(offset_mm),
            flipped=bool(flipped),
            enabled=bool(enabled),
            cap_on=bool(cap_on),
            ref_pick=ref_pick,
        )
        first_section = not self._ensure_section_planes()
        clip = self._build_clip_plane(state)
        entry = _SectionEntry(state=state, clip=clip)
        planes = self._ensure_section_planes()
        # Attach the new plane to every existing cap AIS so those caps
        # are now also clipped by this new section.
        self._attach_clip_to_existing_caps(entry.clip)
        planes[state.id] = entry
        self._attach_clip_plane_to_view(entry)
        if first_section:
            self._enter_section_render_mode()
        self._log_scene_solid_counts()
        self._rebuild_cap_ais_for_section(entry)
        self._rebuild_preview_ais(entry)
        self._redraw_view()
        return state.id

    def list_sections(self) -> list[SectionPlaneState]:
        """Snapshot of current section states (stable order: insertion)."""
        return [e.state for e in self._ensure_section_planes().values()]

    def set_section_offset(self, sid: UUID, mm: float) -> None:
        self._update_state(sid, lambda s: s.model_copy(update={"offset_mm": float(mm)}))

    def flip_section(self, sid: UUID) -> None:
        self._update_state(
            sid, lambda s: s.model_copy(update={"flipped": not s.flipped}),
        )

    def set_section_flipped(self, sid: UUID, flipped: bool) -> None:
        self._update_state(
            sid, lambda s: s.model_copy(update={"flipped": bool(flipped)}),
        )

    def set_section_enabled(self, sid: UUID, on: bool) -> None:
        self._update_state(
            sid, lambda s: s.model_copy(update={"enabled": bool(on)}),
        )

    def set_section_cap(self, sid: UUID, on: bool) -> None:
        self._update_state(
            sid, lambda s: s.model_copy(update={"cap_on": bool(on)}),
        )

    def set_section_preview_visible(self, sid: UUID, on: bool) -> None:
        """Show / hide the translucent plane-rectangle gizmo for one section.

        Independent of :meth:`set_section_enabled` — clipping and cap
        fill stay live while the gizmo is hidden, giving the user a
        clean section view via the panel's "OK" button.
        """
        self._update_state(
            sid,
            lambda s: s.model_copy(update={"preview_visible": bool(on)}),
        )

    def remove_section(self, sid: UUID) -> None:
        planes = self._ensure_section_planes()
        entry = planes.pop(sid, None)
        if entry is None:
            return
        pending = getattr(self, "_cap_rebuild_pending", None)
        if pending is not None:
            pending.discard(sid)
        self._detach_clip_plane_from_view(entry)
        self._remove_cap_ais(entry)
        self._remove_debug_edges_ais(entry)
        self._remove_preview_ais(entry)
        # Detach the removed section's clip plane from remaining caps —
        # otherwise they'd still be clipped by a section that no longer
        # exists.
        self._detach_clip_from_existing_caps(entry.clip)
        if not planes:
            self._exit_section_render_mode()
        self._redraw_view()

    def clear_sections(self) -> None:
        planes = self._ensure_section_planes()
        if not planes:
            return
        pending = getattr(self, "_cap_rebuild_pending", None)
        if pending is not None:
            pending.clear()
        timer = getattr(self, "_cap_rebuild_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except (AttributeError, RuntimeError):
                pass
        for entry in list(planes.values()):
            self._detach_clip_plane_from_view(entry)
            self._remove_cap_ais(entry)
            self._remove_debug_edges_ais(entry)
            self._remove_preview_ais(entry)
        planes.clear()
        self._exit_section_render_mode()
        self._redraw_view()

    def refresh_section_previews(self) -> None:
        """Re-size plane-preview AIS when the scene bbox might have changed.

        Call after ``load_assembly`` / isolation changes so the ghost
        plane covers the newly visible content. The boolean cross-
        section geometry is rebuilt for the new scene too.
        """
        for entry in self._ensure_section_planes().values():
            self._rebuild_cap_ais_for_section(entry)
            self._rebuild_preview_ais(entry)
        self._redraw_view()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _update_state(
        self,
        sid: UUID,
        mutate,  # Callable[[SectionPlaneState], SectionPlaneState]
    ) -> None:
        planes = self._ensure_section_planes()
        entry = planes.get(sid)
        if entry is None:
            return
        old = entry.state
        new = mutate(old)
        entry.state = new
        self._apply_state_to_clip(entry)
        pose_changed = (
            old.origin != new.origin
            or old.normal != new.normal
            or old.offset_mm != new.offset_mm
            or old.flipped != new.flipped
        )
        if new.cap_on and (pose_changed or not entry.cap_ais):
            # Debounce so dragging the offset slider doesn't trigger
            # a full boolean rebuild per pixel of mouse movement. The
            # GPU clip plane still follows the slider instantly; only
            # the cap-fill geometry waits for the pause.
            self._schedule_cap_rebuild(entry)
        elif not new.cap_on and entry.cap_ais:
            self._remove_cap_ais(entry)
            self._remove_debug_edges_ais(entry)
        self._set_cap_ais_visible(entry, bool(new.enabled and new.cap_on))
        if (old.origin != new.origin) or (old.normal != new.normal):
            self._rebuild_preview_ais(entry)
        elif old.preview_visible != new.preview_visible:
            # Toggling the OK / Show-plane button: drop or rebuild the
            # gizmo entirely so a hidden one releases its AIS resources
            # and a re-shown one reflects any pose drift since hiding.
            if new.preview_visible:
                self._rebuild_preview_ais(entry)
            else:
                self._remove_preview_ais(entry)
        else:
            self._refresh_preview_pose(entry)
        self._redraw_view()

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
        # View-level clipping reads the plane equation directly each
        # frame, so a plain Redraw is enough — no per-AIS Redisplay
        # walk needed.

    def _attach_clip_plane_to_view(self, entry: _SectionEntry) -> None:
        """Attach the clip plane to the view so all model geometry is cut.

        We attach view-level so a single clip plane affects every
        ``AIS_Shape`` in the scene — cheaper than walking the whole
        registry to set per-object planes, and behaves correctly when
        new parts are added later. Cap AIS / debug-edge AIS are nudged
        onto the kept side so the same clip doesn't hide them.

        Flip / offset updates still work because we re-use the same
        ``Graphic3d_ClipPlane`` object and mutate its equation via
        :meth:`_apply_state_to_clip`; the view picks up the new
        equation on the next redraw.
        """
        view = self._viewport.view
        try:
            view.AddClipPlane(entry.clip)
        except (AttributeError, TypeError, RuntimeError):
            log.warning(
                "section: V3d_View.AddClipPlane failed", exc_info=True,
            )
            return
        try:
            count = int(view.PlaneLimit())
        except (AttributeError, TypeError, RuntimeError):
            count = -1
        log.info(
            "section: clip plane attached to view (real-geometry cap); "
            "view plane-limit=%s",
            count,
        )

    def _detach_clip_plane_from_view(self, entry: _SectionEntry) -> None:
        """Remove the clip plane from wherever :meth:`_attach_clip_plane_to_view` put it."""
        view = self._viewport.view
        try:
            view.RemoveClipPlane(entry.clip)
        except (AttributeError, TypeError, RuntimeError):
            log.debug(
                "V3d_View.RemoveClipPlane failed", exc_info=True,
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

    def _log_scene_solid_counts(self) -> None:
        """Summarize shape topology in the scene — solids cap, faces don't.

        We walk ``self._uuid_to_ais`` rather than iterating the OCCT
        context (faster, no API variance) and classify each underlying
        ``TopoDS_Shape`` into solids / shells / compounds-containing-solids
        / other. If the scene has zero solid-like shapes, cap fill
        *cannot* render and the user needs to know it's an import-layer
        issue (STL / GLB / WRL produce open faces, not solids).
        """
        uid_to_ais = getattr(self, "_uuid_to_ais", None)
        if not uid_to_ais:
            return
        try:
            from OCC.Core.TopAbs import (
                TopAbs_COMPOUND,
                TopAbs_SHELL,
                TopAbs_SOLID,
            )
            from OCC.Core.TopExp import TopExp_Explorer
        except ImportError:
            return
        solids = shells = compounds_with_solid = other = 0
        total = 0
        for ais in uid_to_ais.values():
            total += 1
            try:
                shape = ais.Shape()
            except (AttributeError, TypeError, RuntimeError):
                other += 1
                continue
            try:
                stype = shape.ShapeType()
            except (AttributeError, TypeError, RuntimeError):
                other += 1
                continue
            if stype == TopAbs_SOLID:
                solids += 1
            elif stype == TopAbs_SHELL:
                shells += 1
            elif stype == TopAbs_COMPOUND:
                exp = TopExp_Explorer(shape, TopAbs_SOLID)
                if exp.More():
                    compounds_with_solid += 1
                else:
                    other += 1
            else:
                other += 1
        cappable = solids + compounds_with_solid + shells
        log.info(
            "section: scene topology — %d AIS total, cappable=%d "
            "(solids=%d, shells=%d, compounds-with-solid=%d), "
            "non-cappable=%d",
            total, cappable, solids, shells, compounds_with_solid, other,
        )
        if cappable == 0 and total > 0:
            log.warning(
                "section: no cappable shapes in scene — OCCT will clip "
                "geometry but cannot fill the cut because none of the "
                "AIS objects are closed solids or shells (typical for "
                "mesh imports: STL / GLB / WRL / OBJ).",
            )

    def _enter_section_render_mode(self) -> None:
        """Switch view rendering into a cap-compatible configuration.

        OCCT's stencil-based capping is subtly incompatible with a few
        modern rendering features enabled by default in this app:

        * ``TransparencyMethod`` — OIT variants share stencil state
          with their own passes, clobbering cap stencils.
        * ``ToEnableDepthPrepass`` — depth-only prepasses reset the
          stencil cleared value on some drivers, so the cap's counter
          never flips to "inside solid".
        * ``IsShadowEnabled`` — shadow-map passes also use stencil.
        * ``ShadingModel = TOSM_PBR`` — PBR's fragment path in OCCT
          has historically not drawn capping color on macOS GL core
          profile. Switching to ``TOSM_FRAGMENT`` (per-fragment Phong)
          is the standard workaround and draws caps reliably.

        All four are restored verbatim when the last section is gone.
        """
        saved = getattr(self, "_section_saved_params", None)
        if saved is None:
            saved = _SavedRenderParams()
            self._section_saved_params = saved
        if saved.captured:
            return
        view = self._viewport.view
        try:
            params = view.ChangeRenderingParams()
        except (AttributeError, TypeError, RuntimeError):
            log.debug("ChangeRenderingParams failed", exc_info=True)
            return
        try:
            saved.transparency_method = int(params.TransparencyMethod)
            saved.to_enable_depth_prepass = bool(params.ToEnableDepthPrepass)
            saved.is_shadow_enabled = bool(params.IsShadowEnabled)
            try:
                saved.to_enable_alpha_to_coverage = bool(params.ToEnableAlphaToCoverage)
            except AttributeError:
                saved.to_enable_alpha_to_coverage = False
            try:
                saved.shading_model = int(view.ShadingModel())
            except (AttributeError, TypeError, RuntimeError):
                saved.shading_model = 0
            saved.captured = True
        except AttributeError:
            log.debug("RenderingParams attr missing", exc_info=True)
            return
        try:
            from OCC.Core.Graphic3d import Graphic3d_RTM_BLEND_UNORDERED
            params.TransparencyMethod = Graphic3d_RTM_BLEND_UNORDERED
        except (ImportError, AttributeError, TypeError, RuntimeError):
            log.debug("set TransparencyMethod=UNORDERED failed", exc_info=True)
        try:
            params.ToEnableDepthPrepass = False
        except (AttributeError, TypeError):
            pass
        try:
            params.IsShadowEnabled = False
        except (AttributeError, TypeError):
            pass
        try:
            params.ToEnableAlphaToCoverage = False
        except (AttributeError, TypeError):
            pass
        try:
            from OCC.Core.Graphic3d import Graphic3d_TOSM_FRAGMENT
            view.SetShadingModel(Graphic3d_TOSM_FRAGMENT)
        except (ImportError, AttributeError, TypeError, RuntimeError):
            log.debug("SetShadingModel(FRAGMENT) failed", exc_info=True)
        log.info(
            "section: entered cap-compatible render mode "
            "(was: transparency=%s, prepass=%s, shadows=%s, "
            "alpha2cov=%s, shading=%s)",
            saved.transparency_method,
            saved.to_enable_depth_prepass,
            saved.is_shadow_enabled,
            saved.to_enable_alpha_to_coverage,
            saved.shading_model,
        )

    def _exit_section_render_mode(self) -> None:
        """Restore the rendering params saved by :meth:`_enter_section_render_mode`."""
        saved = getattr(self, "_section_saved_params", None)
        if saved is None or not saved.captured:
            return
        view = self._viewport.view
        try:
            params = view.ChangeRenderingParams()
        except (AttributeError, TypeError, RuntimeError):
            return
        try:
            params.TransparencyMethod = saved.transparency_method
        except (AttributeError, TypeError):
            pass
        try:
            params.ToEnableDepthPrepass = saved.to_enable_depth_prepass
        except (AttributeError, TypeError):
            pass
        try:
            params.IsShadowEnabled = saved.is_shadow_enabled
        except (AttributeError, TypeError):
            pass
        try:
            params.ToEnableAlphaToCoverage = saved.to_enable_alpha_to_coverage
        except (AttributeError, TypeError):
            pass
        if saved.shading_model:
            try:
                view.SetShadingModel(saved.shading_model)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("restore SetShadingModel failed", exc_info=True)
        saved.captured = False
        log.info("section: restored original render mode")

    def _redraw_view(self) -> None:
        """Invalidate then redraw so clip-plane updates aren't cached away.

        ``Graphic3d_ClipPlane.SetEquation`` bumps the plane's internal
        modification counter, and a plain ``Redraw`` is *usually*
        enough for the view to pick it up — but on some backends the
        offscreen frame buffer is re-used and we keep seeing the old
        cut. Calling ``Invalidate`` first makes it a hard refresh.
        """
        view = self._viewport.view
        try:
            view.Invalidate()
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            view.Redraw()
        except (AttributeError, TypeError, RuntimeError):
            log.debug("V3d_View.Redraw failed", exc_info=True)

    # ------------------------------------------------------------------
    # Preview plane (translucent rectangle showing the cut orientation)
    # ------------------------------------------------------------------

    def _scene_bbox_corners(
        self,
    ) -> tuple[tuple[float, float, float], ...]:
        """8 world-space bbox corners over all displayed AIS, or ``()``.

        We return corners (not just min/max) because the preview
        rectangle is sized by *projecting* the bbox onto the section
        plane — only the plane-aligned extents matter, and for an
        oblique plane (e.g. picked from a tilted face) the world-axis
        bbox would grossly oversize it.
        """
        try:
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
        except ImportError:
            return ()
        uid_to_ais = getattr(self, "_uuid_to_ais", None)
        if not uid_to_ais:
            return ()
        ctx = self._viewport.context
        box = Bnd_Box()
        box.SetGap(0.0)
        added = 0
        for _uid, ais in uid_to_ais.items():
            try:
                loc = ctx.Location(ais)
            except (AttributeError, TypeError, RuntimeError):
                continue
            shw = self._scene_csys_shape_in_world(ais, loc)
            if shw is None:
                continue
            try:
                brepbndlib.Add(shw, box, False)
                added += 1
            except (TypeError, RuntimeError):
                continue
        if added == 0 or box.IsVoid():
            return ()
        try:
            x_min, y_min, z_min, x_max, y_max, z_max = box.Get()
        except (TypeError, RuntimeError, ValueError):
            return ()
        return tuple(
            (float(xi), float(yi), float(zi))
            for xi in (x_min, x_max)
            for yi in (y_min, y_max)
            for zi in (z_min, z_max)
        )

    def _scene_bbox_center_and_size(
        self,
    ) -> tuple[tuple[float, float, float], float, float] | None:
        """World-space ``(center, diag_mm, max_side_mm)`` over all displayed AIS."""
        corners = self._scene_bbox_corners()
        if not corners:
            return None
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        zs = [c[2] for c in corners]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        cz = 0.5 * (min(zs) + max(zs))
        dx = max(xs) - min(xs)
        dy = max(ys) - min(ys)
        dz = max(zs) - min(zs)
        diag = max(1.0, (dx * dx + dy * dy + dz * dz) ** 0.5)
        max_side = max(1.0, dx, dy, dz)
        return (cx, cy, cz), diag, max_side

    # Back-compat alias — external callers (e.g. SectionMixin) use this
    # to discover the scene centre; drop when we stop caring.
    def _scene_bbox_center_and_diag(
        self,
    ) -> tuple[tuple[float, float, float], float] | None:
        res = self._scene_bbox_center_and_size()
        if res is None:
            return None
        center, diag, _max_side = res
        return center, diag

    def _plane_local_extent_from_bbox(
        self,
        pln: gp_Pln,
        corners: tuple[tuple[float, float, float], ...],
    ) -> tuple[float, float, float, float] | None:
        """``(umin, umax, vmin, vmax)`` of the bbox corners in the plane's frame.

        The plane-local frame is ``gp_Pln.Position()`` — an ``X``
        direction (u) and ``Y`` direction (v) perpendicular to the
        plane normal. Projecting the eight world-space bbox corners
        and taking their extents gives a rectangle that exactly covers
        the model's footprint on the plane. We then inflate it by the
        configured margin to get the ghost-plane preview.
        """
        if not corners:
            return None
        pos = pln.Position()
        origin = pos.Location()
        ox, oy, oz = origin.X(), origin.Y(), origin.Z()
        xd = pos.XDirection()
        yd = pos.YDirection()
        xx, xy, xz = xd.X(), xd.Y(), xd.Z()
        yx, yy, yz = yd.X(), yd.Y(), yd.Z()
        us: list[float] = []
        vs: list[float] = []
        for cx_, cy_, cz_ in corners:
            dx = cx_ - ox
            dy = cy_ - oy
            dz = cz_ - oz
            us.append(dx * xx + dy * xy + dz * xz)
            vs.append(dx * yx + dy * yy + dz * yz)
        return (min(us), max(us), min(vs), max(vs))

    def _preview_face_bounds(
        self,
        entry: _SectionEntry,
        pln: gp_Pln,
    ) -> tuple[float, float, float, float] | None:
        """``(umin, umax, vmin, vmax)`` for the preview face, inflated 20 %.

        The extent comes from the bbox corners projected onto the
        plane's own (u, v) axes, so the ghost rectangle tracks the
        model's footprint on the cut — not the axis-aligned world
        bbox, which would be far too large for an oblique plane or a
        thin part.
        """
        corners = entry.scene_bbox_corners
        if not corners:
            corners = self._scene_bbox_corners()
            entry.scene_bbox_corners = corners
        if not corners:
            return None
        extent = self._plane_local_extent_from_bbox(pln, corners)
        if extent is None:
            return None
        umin, umax, vmin, vmax = extent
        # Inflate each axis symmetrically by ``preview_scale`` — 0.20
        # means 10 % overhang on each side (total edge = 1.2 × bbox
        # footprint). Small padding floor keeps the preview visible
        # when the plane passes through a degenerate (flat) region.
        margin_frac = max(0.0, float(self._section_config().preview_scale))
        du = max(1.0, umax - umin)
        dv = max(1.0, vmax - vmin)
        pad_u = 0.5 * margin_frac * du
        pad_v = 0.5 * margin_frac * dv
        return (umin - pad_u, umax + pad_u, vmin - pad_v, vmax + pad_v)

    def _configure_preview_material(
        self, ais: AIS_Shape, cfg: "ViewerSectionConfig",
    ) -> None:
        """Force shaded translucent rendering on the preview AIS.

        Sets a fresh ``Graphic3d_MaterialAspect`` with the preview
        color *and* the transparency value in its own material
        channel. Using the material (not just ``ctx.SetTransparency``)
        is what makes the ghost actually render translucent on every
        OCCT path — SetTransparency alone is ignored for shapes that
        haven't built their shading aspect yet.
        """
        alpha = float(cfg.preview_color[3])
        transparency = max(0.0, min(0.95, 1.0 - alpha))
        color_q = _rgba_to_quantity(cfg.preview_color)
        try:
            mat = Graphic3d_MaterialAspect(_NMat.Graphic3d_NOM_PLASTIC)
            mat.SetAmbientColor(color_q)
            mat.SetDiffuseColor(color_q)
            mat.SetSpecularColor(Quantity_Color(0.0, 0.0, 0.0, Quantity_TOC_RGB))
            mat.SetTransparency(transparency)
            ais.SetMaterial(mat)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("preview material set failed", exc_info=True)
        try:
            ais.SetColor(color_q)
        except (TypeError, RuntimeError, AttributeError):
            pass
        try:
            ais.SetTransparency(transparency)
        except (TypeError, RuntimeError, AttributeError):
            pass

    def _rebuild_preview_ais(self, entry: _SectionEntry) -> None:
        """Rebuild the translucent preview face for *entry* in place."""
        cfg = self._section_config()
        ctx = self._viewport.context

        self._remove_preview_ais(entry)

        if _SKIP_PREVIEW:
            log.info(
                "section: ROBOTICS_OLP_NO_PREVIEW set — skipping preview AIS "
                "to isolate cap rendering",
            )
            return

        # User committed this section ("OK" in the panel) — keep the
        # clip + cap live but don't draw the gizmo. They can bring it
        # back via the same toggle.
        if not entry.state.preview_visible:
            return

        if not entry.scene_bbox_corners:
            entry.scene_bbox_corners = self._scene_bbox_corners()
        if not entry.scene_bbox_corners:
            return
        # Cache corners on the viewer for :meth:`_effective_preview_pln`'s
        # ε-scale heuristic; cleared automatically when load_assembly
        # walks the scene next.
        self._cached_bbox_corners = entry.scene_bbox_corners

        # Size the face from the clip-plane's own frame (so u/v are
        # consistent with the bounds calculation), then shift the
        # whole face into the kept half-space for display.
        clip_pln = self._effective_pln(entry.state)
        bounds = self._preview_face_bounds(entry, clip_pln)
        if bounds is None:
            return
        umin, umax, vmin, vmax = bounds
        preview_pln = self._effective_preview_pln(entry.state)
        try:
            face = BRepBuilderAPI_MakeFace(preview_pln, umin, umax, vmin, vmax).Face()
        except (RuntimeError, TypeError):
            log.debug("preview face build failed", exc_info=True)
            return

        ais = AIS_Shape(face)
        try:
            border = Prs3d_LineAspect(
                _rgba_to_quantity(cfg.preview_border_color),
                Aspect_TOL_SOLID,
                float(cfg.preview_border_px),
            )
            drawer = ais.Attributes()
            drawer.SetFaceBoundaryDraw(True)
            drawer.SetFaceBoundaryAspect(border)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("preview border set failed", exc_info=True)

        # Display in shaded mode *first*: transparency is read from the
        # shading aspect's material, which only exists after the first
        # shaded compute. Setting material + transparency before
        # Display is silently ignored on several OCCT versions.
        try:
            ctx.Display(ais, AIS_Shaded, 0, False)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("preview AIS Display failed", exc_info=True)
            return

        self._configure_preview_material(ais, cfg)
        try:
            ctx.Redisplay(ais, False)
        except (TypeError, RuntimeError, AttributeError):
            pass
        try:
            ctx.Deactivate(ais)   # user shouldn't be able to pick the ghost plane
        except (TypeError, RuntimeError, AttributeError):
            pass
        try:
            ais.SetVisible(entry.state.enabled)
        except (AttributeError, TypeError, RuntimeError):
            pass
        entry.preview_ais = ais

    def _refresh_preview_pose(self, entry: _SectionEntry) -> None:
        """Update the preview's shape in place when only offset/flip changed."""
        if entry.preview_ais is None:
            self._rebuild_preview_ais(entry)
            return
        clip_pln = self._effective_pln(entry.state)
        bounds = self._preview_face_bounds(entry, clip_pln)
        if bounds is None:
            self._rebuild_preview_ais(entry)
            return
        umin, umax, vmin, vmax = bounds
        preview_pln = self._effective_preview_pln(entry.state)
        try:
            face = BRepBuilderAPI_MakeFace(
                preview_pln, umin, umax, vmin, vmax,
            ).Face()
            entry.preview_ais.SetShape(face)
            self._viewport.context.Redisplay(entry.preview_ais, False)
        except (RuntimeError, TypeError, AttributeError):
            log.debug("preview pose refresh failed", exc_info=True)

    def _remove_preview_ais(self, entry: _SectionEntry) -> None:
        if entry.preview_ais is None:
            return
        try:
            self._viewport.context.Remove(entry.preview_ais, False)
        except (TypeError, RuntimeError, AttributeError):
            pass
        entry.preview_ais = None

    # ------------------------------------------------------------------
    # Cross-section cap AIS (user-drawn fill for the cut surface)
    # ------------------------------------------------------------------

    def _rebuild_cap_ais_for_section(self, entry: _SectionEntry) -> None:
        """Compute and display the cross-section cap for every visible part.

        Pipeline (per-part):
          1. ``BRepAlgoAPI_Section(world_shape, pln)`` → raw section
             curves (a compound of edges lying exactly on the plane).
          2. ``ShapeAnalysis_FreeBounds.ConnectEdgesToWires`` →
             closed wires (one per loop on the cut plane).
          3. Hole classification via ``BRepClass_FaceClassifier``:
             test each wire's sample point inside every other wire's
             helper face; smallest enclosing wire is the parent. Even
             tree depth = outer wire, odd depth = hole, deeper depths =
             nested island faces.
          4. ``BRepBuilderAPI_MakeFace(plane, outer_wire)`` then
             ``mkface.Add(hole_wire.Reversed())`` for each direct
             child → real cap face with proper hole topology.

        The result is displayed as an ``AIS_Shape`` per part, nudged
        slightly into the kept half-space so the view-level clip plane
        doesn't eat it. With ``_DEBUG_SECTION_EDGES`` on, the raw
        intersection edges from step 1 are also drawn (red, wireframe)
        so we can diagnose whether a missing cap is an *intersection*
        failure or a *hole-classification* failure.

        Picking, measurement, and material assignment all work on these
        cap AIS the same as for any other ``AIS_Shape`` in the scene.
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
        # Per-TShape colour cache. Two parts that share an
        # underlying ``TopoDS_TShape`` (e.g. all M6 bolts in an
        # assembly that were instanced from one template) get
        # the same colour; different templates get visually
        # distinct colours via a golden-ratio HSV walk. The
        # cache is global to the controller so the same bolt
        # gets the same colour across rebuilds and across
        # multiple section planes — i.e. the M6 bolt that's
        # cyan in section A is also cyan in section B.
        tshape_color_cache = self._tshape_color_cache()
        debug_edge_color_q = Quantity_Color(
            1.0, 0.0, 0.0, Quantity_TOC_RGB,
        )
        pln_world = self._effective_pln(entry.state)
        # Draw the cap faces slightly inside the kept half-space so the
        # view-level clip plane doesn't eat them (points exactly on the
        # plane are at the GPU-side clipping boundary and fragments
        # then render inconsistently from frame to frame).
        n = self._effective_normal(entry.state)
        diag = 100.0
        try:
            res = self._scene_bbox_center_and_diag()
            if res is not None:
                diag = float(res[1]) or diag
        except (AttributeError, TypeError, RuntimeError):
            pass
        cap_offset_eps = max(1e-3, min(0.05, diag * 1e-5))
        caps_made = 0
        edges_made = 0
        parts_tried = 0
        parts_hidden = 0
        stats: dict[str, int] = {"skipped": 0, "no_edges": 0, "no_wires": 0, "no_face": 0}
        for ais in uid_to_ais.values():
            try:
                if not ctx.IsDisplayed(ais):
                    parts_hidden += 1
                    continue
            except (AttributeError, TypeError, RuntimeError):
                pass
            parts_tried += 1
            try:
                shape = ais.Shape()
            except (AttributeError, TypeError, RuntimeError):
                log.debug("cap: ais.Shape() failed", exc_info=True)
                continue
            # The model loader uses ``ctx.SetLocation(ais, ...)`` to
            # place parts; ``ais.LocalTransformation()`` is a separate
            # slot that stays identity. Reading ``ctx.Location`` is what
            # matches what the user sees (and the picker's world coords).
            try:
                loc = ctx.Location(ais)
            except (AttributeError, TypeError, RuntimeError):
                loc = None
            if loc is None:
                try:
                    loc = ais.LocalTransformation()
                except (AttributeError, TypeError, RuntimeError):
                    loc = None

            cap_compound, edges_compound = self._compute_section_geometry(
                shape, pln_world, loc, stats=stats,
            )

            # Debug edges: display the raw section curves regardless of
            # whether the cap face built successfully — they're our
            # primary diagnostic when the face-build step fails.
            if _DEBUG_SECTION_EDGES and edges_compound is not None:
                edges_ais = self._build_debug_edges_ais(
                    edges_compound, debug_edge_color_q, n, cap_offset_eps,
                    other_clips=[
                        e.clip for sid, e in
                        self._ensure_section_planes().items()
                        if sid != entry.state.id and e.state.enabled
                    ],
                )
                if edges_ais is not None:
                    entry.debug_edges_ais.append(edges_ais)
                    edges_made += 1

            if cap_compound is None:
                continue

            # Pick a per-TShape colour AND palette index so
            # identical instances (same underlying topology,
            # different placement) share both colour and hatch
            # direction; different instances cycle through both.
            cap_color_q, palette_index = self._cap_style_for_shape(
                shape, tshape_color_cache, cap_color_default_q,
            )
            other_clips = [
                e.clip for sid, e in
                self._ensure_section_planes().items()
                if sid != entry.state.id and e.state.enabled
            ]
            cap_ais = self._build_cap_ais(
                cap_compound, cap_color_q, n,
                cap_offset_eps=cap_offset_eps,
                scene_diag=diag,
                other_clips=other_clips,
                palette_index=palette_index,
            )
            if cap_ais is None:
                continue
            entry.cap_ais.append(cap_ais)
            caps_made += 1

            # Hatch overlay: thin black line wireframe at one
            # of four 45°-stepped directions, picked from the
            # palette index so identical TShape instances share
            # both colour AND hatch direction. Tracked in the
            # same ``cap_ais`` list so ``_remove_cap_ais`` /
            # visibility toggles take it down with the cap.
            hatch_ais = self._build_hatch_overlay_ais(
                cap_compound, pln_world, palette_index, n,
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
            parts_tried,
            parts_tried + parts_hidden,
        )

    def _build_cap_ais(
        self,
        cap_compound: Any,
        cap_color_q: Quantity_Color,
        n: tuple[float, float, float],
        cap_offset_eps: float,
        scene_diag: float,
        other_clips: list[Graphic3d_ClipPlane],
        palette_index: int = -1,
    ) -> AIS_Shape | None:
        """Wrap a cap-face compound into a displayed ``AIS_Shape``.

        Sets the cap colour + matte material, applies the per-part
        anti-clipping nudge, attaches every other section's clip plane
        for cross-plane multi-section support, and displays in shaded
        mode. When ``palette_index >= 0`` and cap hatching is enabled
        (``ROBOTICS_OLP_CAP_HATCH`` defaults on), also applies a
        per-instance hatch pattern at one of four 45°-stepped
        directions so identical TShape instances share both colour
        and hatch direction. Returns ``None`` if the display step
        fails.
        """
        ctx = self._viewport.context
        cap_ais = AIS_Shape(cap_compound)
        try:
            cap_ais.SetColor(cap_color_q)
        except (AttributeError, TypeError, RuntimeError):
            pass
        for mat_name in (
            "Graphic3d_NOM_DEFAULT",
            "Graphic3d_NOM_SHINY_PLASTIFIED",
            "Graphic3d_NOM_NEON_GNC",
            "Graphic3d_NOM_PLASTIC",
        ):
            try:
                mat_enum = getattr(_NMat, mat_name)
                mat = Graphic3d_MaterialAspect(mat_enum)
                try:
                    mat.SetAmbientColor(cap_color_q)
                    mat.SetDiffuseColor(cap_color_q)
                except (AttributeError, TypeError, RuntimeError):
                    pass
                cap_ais.SetMaterial(mat)
                break
            except (AttributeError, TypeError, RuntimeError):
                continue


        # Per-part scaling: small parts get a proportionally larger
        # nudge so concentric caps (bolt-through-plate etc.) get a
        # deterministic depth ordering at the cut plane.
        part_nudge = cap_offset_eps
        try:
            from OCC.Core.Bnd import Bnd_Box as _BB
            from OCC.Core.BRepBndLib import brepbndlib as _bblib
            part_bb = _BB()
            _bblib.Add(cap_compound, part_bb, True)
            if not part_bb.IsVoid():
                pxmn, pymn, pzmn, pxmx, pymx, pzmx = part_bb.Get()
                part_diag = (
                    (pxmx - pxmn) ** 2
                    + (pymx - pymn) ** 2
                    + (pzmx - pzmn) ** 2
                ) ** 0.5
                if part_diag > 1e-9:
                    scale = min(50.0, max(1.0, scene_diag / part_diag))
                    part_nudge = cap_offset_eps * scale
        except (AttributeError, ImportError, TypeError, RuntimeError):
            log.debug("cap: part-size nudge compute failed", exc_info=True)
        try:
            from OCC.Core.TopLoc import TopLoc_Location as _TL
            nudge = gp_Trsf()
            nudge.SetTranslation(gp_Vec(
                n[0] * part_nudge, n[1] * part_nudge, n[2] * part_nudge,
            ))
            ctx.SetLocation(cap_ais, _TL(nudge))
        except (AttributeError, TypeError, RuntimeError, ImportError):
            log.debug("cap: nudge transform build failed", exc_info=True)
        try:
            drawer = cap_ais.Attributes()
            drawer.SetFaceBoundaryDraw(False)
        except (AttributeError, TypeError, RuntimeError):
            pass

        # Multi-plane sectioning: clip the cap by every *other*
        # active section's plane.
        for clip in other_clips:
            try:
                cap_ais.AddClipPlane(clip)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("cap: AddClipPlane(other section) failed", exc_info=True)
        try:
            ctx.Display(cap_ais, AIS_Shaded, 0, False)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("cap AIS Display failed", exc_info=True)
            return None
        return cap_ais

    def _build_debug_edges_ais(
        self,
        edges_compound: Any,
        edge_color_q: Quantity_Color,
        n: tuple[float, float, float],
        cap_offset_eps: float,
        other_clips: list[Graphic3d_ClipPlane],
    ) -> AIS_Shape | None:
        """Display the raw section edges (red, wireframe) for debugging.

        This is a *diagnostic* overlay that shows what
        ``BRepAlgoAPI_Section`` produced before the wire / face build
        steps. If the red edges are present but the cap fill is not,
        the failure is in the hole-classification step, not the
        intersection itself.

        Toggle with ``ROBOTICS_OLP_SECTION_DEBUG=0``.
        """
        ctx = self._viewport.context
        ais = AIS_Shape(edges_compound)
        try:
            ais.SetColor(edge_color_q)
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            line_aspect = Prs3d_LineAspect(
                edge_color_q, Aspect_TOL_SOLID, 2.0,
            )
            drawer = ais.Attributes()
            drawer.SetWireAspect(line_aspect)
            drawer.SetSeenLineAspect(line_aspect)
            drawer.SetUnFreeBoundaryAspect(line_aspect)
            drawer.SetFreeBoundaryAspect(line_aspect)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("debug edges: line aspect set failed", exc_info=True)
        # Nudge onto the kept side, same as caps, so the view clip
        # doesn't hide them.
        try:
            from OCC.Core.TopLoc import TopLoc_Location as _TL
            nudge = gp_Trsf()
            nudge.SetTranslation(gp_Vec(
                n[0] * cap_offset_eps,
                n[1] * cap_offset_eps,
                n[2] * cap_offset_eps,
            ))
            ctx.SetLocation(ais, _TL(nudge))
        except (AttributeError, TypeError, RuntimeError, ImportError):
            log.debug("debug edges: nudge build failed", exc_info=True)
        for clip in other_clips:
            try:
                ais.AddClipPlane(clip)
            except (AttributeError, TypeError, RuntimeError):
                pass
        try:
            ctx.Display(ais, AIS_WireFrame, 0, False)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("debug edges: Display failed", exc_info=True)
            return None
        try:
            ctx.Deactivate(ais)
        except (AttributeError, TypeError, RuntimeError):
            pass
        return ais

    # ------------------------------------------------------------------
    # Cross-section geometry (BRepAlgoAPI_Section + hole classification)
    # ------------------------------------------------------------------

    def _compute_section_geometry(
        self,
        shape: Any,
        pln_world: gp_Pln,
        loc: Any | None,
        stats: dict[str, int] | None = None,
    ) -> tuple[Any | None, Any | None]:
        """Return ``(cap_face_compound, edges_compound)`` for one part.

        Both shapes are returned in WORLD coordinates (we
        ``shape.Moved(loc)`` first), so the caller doesn't need to
        compose the part's location onto the result.

        Pipeline (preferred → fallback):

        1. Build a large planar face on *pln_world* covering the
           shape's bbox plus margin, then compute
           ``BRepAlgoAPI_Common(big_face, world_shape)``. The
           result is the planar cross-section *directly* — a
           ``TopoDS_Compound`` of faces with correct topology,
           correct orientation, and proper hole loops, all done
           by OCCT's boolean kernel. No wire stitching, no
           orientation guessing, no figure-8 pinches to detect.

           Tangent grazing of analytical surfaces (cut plane just
           brushing the side of a cylindrical bolt-hole boss),
           the case that defeated every iteration of the wire-
           stitching pipeline, is handled here as a normal corner
           case of the boolean op and produces a clean cap.

        2. If Common doesn't produce a usable result (degenerate
           solid, tangent-only intersection, OCCT's GTopoCore
           refusing the operation), we fall back to the original
           Section + connect-edges + classify pipeline. This
           keeps shapes that were already rendering correctly
           working, while letting Common take over for the
           pathological cases.

        The edges compound is computed independently via
        ``BRepAlgoAPI_Section`` so the debug-edges overlay
        (``ROBOTICS_OLP_SECTION_DEBUG=1``) still shows the raw
        intersection curves regardless of which pipeline produced
        the cap.
        """
        world_shape = shape
        if loc is not None:
            try:
                if not loc.IsIdentity():
                    world_shape = shape.Moved(loc)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("cap: shape.Moved(ctx_loc) failed", exc_info=True)

        if not self._plane_crosses_shape_bbox(world_shape, pln_world):
            if stats is not None:
                stats["skipped"] = stats.get("skipped", 0) + 1
            return None, None

        # Compute the raw section edges only when the debug overlay
        # is enabled. ``BRepAlgoAPI_Section`` is roughly as expensive
        # as the ``BRepAlgoAPI_Common`` we run below for the cap, so
        # skipping it on the steady-state path roughly halves the
        # rebuild cost on large assemblies.
        if _DEBUG_SECTION_EDGES:
            edges_compound = self._section_edges_compound(
                world_shape, pln_world,
            )
        else:
            edges_compound = None

        # Preferred pipeline: BRepAlgoAPI_Common of a big planar
        # face with the world shape gives us the planar cross
        # section directly. This is the "real geometry" cap the
        # user originally asked for, computed by the same boolean
        # kernel that produces all of OCCT's robust set
        # operations — it handles tangent grazing, holes,
        # nested cavities, and disjoint cross-section pieces
        # without us having to reconstruct any of that topology
        # by hand.
        cap_compound = self._cap_via_common(world_shape, pln_world)
        if cap_compound is not None:
            return cap_compound, edges_compound

        if stats is not None:
            stats["common_failed"] = stats.get("common_failed", 0) + 1

        # Fallback path needs the section edges; if the debug
        # overlay was off we skipped them, so compute lazily now.
        if edges_compound is None:
            edges_compound = self._section_edges_compound(
                world_shape, pln_world,
            )
        if edges_compound is None:
            if stats is not None:
                stats["no_edges"] = stats.get("no_edges", 0) + 1
            return None, None

        # Fallback: legacy Section + wire-stitch + classify.
        wires = self._connect_edges_to_closed_wires(edges_compound, pln_world)
        if not wires:
            if stats is not None:
                stats["no_wires"] = stats.get("no_wires", 0) + 1
            return None, edges_compound

        cap_compound = self._build_cap_faces_with_holes(wires, pln_world)
        if cap_compound is None:
            if stats is not None:
                stats["no_face"] = stats.get("no_face", 0) + 1
        return cap_compound, edges_compound

    def _tshape_color_cache(
        self,
    ) -> list[tuple[Any, Quantity_Color, int]]:
        """Canonical-shape → cap-colour palette (lazy-init).

        A list of ``(canonical_shape, color)`` tuples keyed by
        ``TopoDS_Shape.IsSame`` (which compares the underlying
        ``TopoDS_TShape`` pointer in OCCT C++, ignoring location
        and orientation). We use a list scan rather than a dict
        because pythonocc's ``Handle.HashCode`` is keyed off the
        Python-side handle wrapper — a fresh wrapper is created
        on every ``shape.TShape()`` call, so HashCode is *not*
        stable across rebuilds, which is what was causing cap
        colours to flicker on every offset-slider step.

        ``IsSame`` goes straight to the C++ TShape pointer and
        is stable for the lifetime of the loaded model. The
        scan is O(unique-TShape-count) per part, which for a
        1700-part assembly with ~20 unique parts is a few tens
        of microseconds — negligible compared to the boolean
        op we run for each cap.

        The cache lives on the controller (not per-section) so
        the same underlying topology keeps the same colour
        across cap rebuilds *and* across multiple active
        section planes. The cache resets when the controller
        is recreated (e.g. on model reload).
        """
        cache = getattr(self, "_tshape_color_cache_list", None)
        if cache is None:
            cache = []
            self._tshape_color_cache_list = cache
        return cache

    @staticmethod
    def _color_from_index(index: int) -> Quantity_Color:
        """Generate the *index*-th visually-distinct cap colour.

        Walks HSV hue with the golden-ratio fraction so adjacent
        indices land at maximally separated hues, picks a
        moderate saturation (0.55) and value (0.85) that reads
        as "tinted metal" rather than fully-saturated neon (the
        cap is meant to be a clear cross-section, not the
        scene's focal point).
        """
        import colorsys
        golden = 0.6180339887498949
        h = (index * golden + 0.07) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.55, 0.85)
        return Quantity_Color(
            float(r), float(g), float(b), Quantity_TOC_RGB,
        )

    def _cap_style_for_shape(
        self,
        shape: Any,
        cache: list[tuple[Any, Quantity_Color, int]],
        fallback: Quantity_Color,
    ) -> tuple[Quantity_Color, int]:
        """Resolve / assign the cap (colour, palette index) for a part.

        Walks the canonical-shape list and returns the matching
        ``(color, index)`` for the first entry whose canonical
        shape ``IsSame`` as *shape*. On a miss, allocates the
        next palette slot, stores ``(shape, color, index)`` as
        a new canonical entry, and returns it.

        The palette index is what the hatch-style picker uses
        to choose a hatch direction (4 angles in 45° steps,
        cycling), so two parts that share a TShape get the
        *same* colour AND the *same* hatch direction, while
        different parts cycle through both.

        Returns ``(fallback, -1)`` only if everything raises
        (extremely unusual — means we can't read the TShape at
        all). The ``-1`` index disables hatching for that part.
        """
        for canonical, color, index in cache:
            try:
                if canonical.IsSame(shape):
                    return color, index
            except (AttributeError, TypeError, RuntimeError):
                continue
        try:
            new_index = len(cache)
            new_color = self._color_from_index(new_index)
            cache.append((shape, new_color, new_index))
            return new_color, new_index
        except (AttributeError, TypeError, RuntimeError):
            return fallback, -1

    @staticmethod
    def _emit_hatch_edge(
        builder: Any,
        compound: Any,
        o: Any,
        xd: Any,
        yd: Any,
        perp_off: float,
        t0: float,
        t1: float,
        pu: float,
        pv: float,
        hu: float,
        hv: float,
    ) -> None:
        """Build a 3D edge for one hatch segment and add to compound.

        Both endpoints are specified in (perp, hatch) UV
        coordinates of the cap plane; we convert each to plane
        UV ``(u, v)`` and then to 3D by ``o + u*xd + v*yd``.
        Used by ``_build_hatch_overlay_ais`` so the inner loop
        stays compact.
        """
        try:
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
            from OCC.Core.gp import gp_Pnt
        except ImportError:
            return
        try:
            u0 = perp_off * pu + t0 * hu
            v0 = perp_off * pv + t0 * hv
            u1 = perp_off * pu + t1 * hu
            v1 = perp_off * pv + t1 * hv
            p0 = gp_Pnt(
                o.X() + u0 * xd.X() + v0 * yd.X(),
                o.Y() + u0 * xd.Y() + v0 * yd.Y(),
                o.Z() + u0 * xd.Z() + v0 * yd.Z(),
            )
            p1 = gp_Pnt(
                o.X() + u1 * xd.X() + v1 * yd.X(),
                o.Y() + u1 * xd.Y() + v1 * yd.Y(),
                o.Z() + u1 * xd.Z() + v1 * yd.Z(),
            )
            edge = BRepBuilderAPI_MakeEdge(p0, p1).Edge()
            builder.Add(compound, edge)
        except (RuntimeError, TypeError, AttributeError):
            pass

    def _build_hatch_overlay_ais(
        self,
        cap_compound: Any,
        pln: gp_Pln,
        palette_index: int,
        n: tuple[float, float, float],
        cap_offset_eps: float,
        scene_diag: float,
        other_clips: list[Graphic3d_ClipPlane],
    ) -> AIS_Shape | None:
        """Build a thin-black hatch wireframe overlay for one cap.

        Generates parallel hatch lines at one of two 45°-offset
        directions selected by *palette_index*:

        * ``palette_index % 2 == 0`` → 45°  (forward diagonal)
        * ``palette_index % 2 == 1`` → 135° (back diagonal)

        Both directions are 45° offset from the cap plane's
        cardinal X/Y axes — the standard engineering-drawing
        section convention — so the hatch never coincides with
        axis-aligned model edges (which read as construction
        lines, not section hatch). Two directions × N colours
        gives plenty of visual disambiguation in practice; the
        colour palette already cycles independently per
        TShape, so identical instances still share both colour
        AND hatch direction.

        Each parallel line is clipped to the cap's face interior
        using ``IntCurvesFace_Intersector`` (line-vs-face) — for
        every face in *cap_compound* we walk the line-to-face
        intersections, sort by parameter, and emit the even/odd
        pairs as edges (the segments where the line lies inside
        the face's material). The result is a compound of those
        edges wrapped in a wireframe ``AIS_Shape`` with a
        1-pixel black line aspect.

        The overlay is nudged slightly further into the kept
        half-space than the cap underneath it so it doesn't
        Z-fight against the solid fill. It also inherits every
        other section's clip plane, like the cap itself, so
        multi-section scenes stay consistent.

        Returns ``None`` if hatching is disabled, the palette
        index is negative (no TShape match), the cap geometry
        is degenerate, or display fails.
        """
        if not _CAP_HATCH_ENABLED or palette_index < 0:
            return None
        try:
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.BRepBndLib import brepbndlib
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
            from OCC.Core.BRepClass import BRepClass_FaceClassifier
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.gp import gp_Pnt, gp_Pnt2d
            from OCC.Core.TopAbs import (
                TopAbs_FACE, TopAbs_IN, TopAbs_ON,
            )
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopoDS import TopoDS_Compound, topods
        except ImportError:
            log.debug(
                "cap: hatch-overlay imports failed", exc_info=True,
            )
            return None
        import math as _math

        # Hatch direction expressed in the cap plane's UV axes.
        # Because the cap face's underlying surface IS *pln*
        # (we built it that way in ``_cap_via_common``), its 2D
        # parameter space coincides with ``pln`` ``(X, Y)`` —
        # so we can classify hatch points with
        # ``BRepClass_FaceClassifier`` directly in plane UV
        # without having to project from 3D each call.
        #
        # Identical TShape instances share *palette_index*, so
        # they share an angle here too — what the user asked
        # for: "same instance → same colour" applies to hatch
        # direction as well.
        #
        # Restrict to the two oblique directions (45° / 135°)
        # that are themselves offset 45° from the plane's
        # cardinal X/Y axes — never axis-aligned, matching
        # standard engineering-section drawing convention.
        angle_rad = _math.radians(45.0 + 90.0 * (palette_index % 2))
        ca = _math.cos(angle_rad)
        sa = _math.sin(angle_rad)
        # 2D unit vectors (in plane UV) for the hatch direction
        # and its perpendicular: lines run along ``(ca, sa)``,
        # spacing accumulates along ``(-sa, ca)``.
        hu, hv = ca, sa
        pu, pv = -sa, ca

        ax3 = pln.Position()
        o = ax3.Location()
        xd = ax3.XDirection()
        yd = ax3.YDirection()

        # Bounding box of the cap → projected onto (perp, hatch)
        # gives a tight strip to fill with parallel lines.
        bb = Bnd_Box()
        try:
            brepbndlib.Add(cap_compound, bb, True)
            if bb.IsVoid():
                return None
            xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
        except (RuntimeError, TypeError, AttributeError):
            return None
        perp_vals: list[float] = []
        hatch_vals: list[float] = []
        for cx in (xmin, xmax):
            for cy in (ymin, ymax):
                for cz in (zmin, zmax):
                    dx = cx - o.X()
                    dy = cy - o.Y()
                    dz = cz - o.Z()
                    # Project each corner into plane UV first
                    # (same axes the classifier uses) then
                    # rotate into (perp, hatch).
                    u = dx * xd.X() + dy * xd.Y() + dz * xd.Z()
                    v = dx * yd.X() + dy * yd.Y() + dz * yd.Z()
                    perp_vals.append(u * pu + v * pv)
                    hatch_vals.append(u * hu + v * hv)
        perp_min, perp_max = min(perp_vals), max(perp_vals)
        hatch_min, hatch_max = min(hatch_vals), max(hatch_vals)
        perp_span = perp_max - perp_min
        hatch_span = hatch_max - hatch_min
        if perp_span <= 1e-9 or hatch_span <= 1e-9:
            return None

        # Hatch line spacing — proportional to scene size with
        # a per-cap floor so a tiny bolt cap still gets a couple
        # of visible lines instead of going unhatched at typical
        # zoom levels.
        spacing = max(scene_diag * 0.008, perp_span / 60.0)
        if spacing <= 0:
            return None
        n_lines = int(_math.ceil(perp_span / spacing)) + 1

        # Sample density along each line. Each sample is one
        # ``BRepClass_FaceClassifier.Perform`` call, so this is
        # the dominant cost. ``hatch_span / spacing`` is the
        # number of hatch-spacings the line spans, and we want
        # roughly 4 samples per spacing → resolution comfortably
        # finer than the hatch grid.
        n_samples = max(40, int(_math.ceil(hatch_span / spacing) * 4))
        sample_step = hatch_span / float(n_samples)

        builder = BRep_Builder()
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)
        seg_count = 0

        # Slightly slacker classifier tolerance than machine
        # epsilon so points that fall *on* the boundary are
        # still considered inside — otherwise a hatch line
        # that grazes a hole boundary breaks into two adjacent
        # tiny segments separated by an OUT pixel.
        classify_tol = max(1e-7, scene_diag * 1e-9)

        # ``sample_step``-quantized line endpoints look ragged
        # (each line stops at a different fraction of the cap
        # cell because IN→OUT transitions snap to whichever
        # sample lands inside the face). We bisect every
        # transition between the last IN and first OUT samples
        # down to ~0.1·sample_step precision so endpoints align
        # with the actual face boundary instead of the sample
        # grid. ``BISECT_ITERS=8`` halves the gap eight times
        # → ≤ sample_step / 256 residual error, well below
        # what's visible at any zoom while still cheap (a
        # bounded constant per transition, not per sample).
        BISECT_ITERS = 8

        def _classify_at(face_obj, t_val: float, perp_off_v: float) -> bool:
            u = perp_off_v * pu + t_val * hu
            v = perp_off_v * pv + t_val * hv
            try:
                classifier.Perform(
                    face_obj, gp_Pnt2d(u, v), classify_tol,
                )
                state_v = classifier.State()
            except (RuntimeError, TypeError, AttributeError):
                return False
            return state_v in (TopAbs_IN, TopAbs_ON)

        def _refine_boundary(
            face_obj, t_in: float, t_out: float, perp_off_v: float,
        ) -> float:
            """Bisect the IN/OUT boundary between *t_in* and *t_out*.

            Caller guarantees ``_classify_at(t_in) is True`` and
            ``_classify_at(t_out) is False``. Returns the t value
            of the last sample classified IN, accurate to
            ``|t_out - t_in| / 2**BISECT_ITERS``.
            """
            lo, hi = t_in, t_out
            for _ in range(BISECT_ITERS):
                mid = 0.5 * (lo + hi)
                if _classify_at(face_obj, mid, perp_off_v):
                    lo = mid
                else:
                    hi = mid
            return lo

        try:
            classifier = BRepClass_FaceClassifier()
            exp = TopExp_Explorer(cap_compound, TopAbs_FACE)
            while exp.More():
                try:
                    face = topods.Face(exp.Current())
                except (RuntimeError, TypeError, AttributeError):
                    exp.Next()
                    continue
                for k in range(n_lines):
                    perp_off = perp_min + k * spacing
                    # Walk the line by 2D classification of
                    # samples in plane UV. Track IN/OUT
                    # transitions and emit a 3D edge for each
                    # IN run, refining each transition by
                    # bisection so endpoints aren't quantized
                    # to sample_step.
                    in_run = False
                    run_start_t: float | None = None
                    prev_t = hatch_min
                    for s in range(n_samples + 1):
                        t = hatch_min + s * sample_step
                        cur_in = _classify_at(face, t, perp_off)
                        if cur_in and not in_run:
                            # OUT → IN: refine entry point by
                            # bisecting between the last OUT
                            # sample (prev_t) and this IN
                            # sample (t). At s == 0 we have no
                            # outside sample to bisect against,
                            # so emit at the line start.
                            if s == 0:
                                run_start_t = t
                            else:
                                # ``_refine_boundary`` returns
                                # the IN-most ``t`` value; for
                                # the *entry* of a run we want
                                # the OUT-most-still-OUT, so
                                # invert by swapping arguments
                                # — bisecting (t_in=t,
                                # t_out=prev_t) returns the IN
                                # endpoint nearest the OUT side,
                                # giving us the entry boundary.
                                run_start_t = _refine_boundary(
                                    face, t, prev_t, perp_off,
                                )
                            in_run = True
                        elif (not cur_in) and in_run:
                            run_end_t = _refine_boundary(
                                face, prev_t, t, perp_off,
                            )
                            if run_start_t is not None:
                                self._emit_hatch_edge(
                                    builder, compound,
                                    o, xd, yd,
                                    perp_off, run_start_t, run_end_t,
                                    pu, pv, hu, hv,
                                )
                                seg_count += 1
                            in_run = False
                            run_start_t = None
                        prev_t = t
                    if in_run and run_start_t is not None:
                        # Run extends to the line end (no OUT
                        # sample to bisect against — emit at
                        # last sample t).
                        self._emit_hatch_edge(
                            builder, compound,
                            o, xd, yd,
                            perp_off, run_start_t, prev_t,
                            pu, pv, hu, hv,
                        )
                        seg_count += 1
                exp.Next()
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: hatch sweep raised", exc_info=True)
            return None

        log.debug(
            "cap: hatch built %d edges (n_lines=%d, n_samples/line=%d)",
            seg_count, n_lines, n_samples + 1,
        )
        if seg_count == 0:
            return None

        ctx = self._viewport.context
        hatch_ais = AIS_Shape(compound)
        black = Quantity_Color(0.0, 0.0, 0.0, Quantity_TOC_RGB)
        try:
            hatch_ais.SetColor(black)
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            hatch_ais.SetWidth(1.0)
        except (AttributeError, TypeError, RuntimeError):
            pass
        # The shape we built is a compound of free edges (no
        # parent face), so the renderer routes them through the
        # drawer's *free-boundary* aspect rather than the wire
        # aspect. We override every line aspect on the drawer
        # so it doesn't matter which one OCCT chooses for these
        # edges.
        try:
            drawer = hatch_ais.Attributes()
            for asp_name in (
                "WireAspect",
                "FreeBoundaryAspect",
                "UnFreeBoundaryAspect",
                "SeenLineAspect",
            ):
                try:
                    aspect = getattr(drawer, asp_name)()
                    aspect.SetColor(black)
                    aspect.SetWidth(1.0)
                    aspect.SetTypeOfLine(Aspect_TOL_SOLID)
                except (AttributeError, TypeError, RuntimeError):
                    continue
            try:
                drawer.SetFreeBoundaryDraw(True)
                drawer.SetWireDraw(True)
            except (AttributeError, TypeError, RuntimeError):
                pass
        except (AttributeError, TypeError, RuntimeError):
            pass
        # Force wireframe display mode at AIS level so the
        # subsequent ``Display`` call honours it regardless of
        # the global default.
        try:
            hatch_ais.SetDisplayMode(AIS_WireFrame)
        except (AttributeError, TypeError, RuntimeError):
            pass

        # Apply the *same* +n nudge the cap got — must match
        # exactly so cap and hatch are coplanar in 3D world
        # space. Using a smaller nudge (e.g. plain
        # ``cap_offset_eps``) puts the hatch *behind* the cap
        # for small parts (where the cap's part-size scaling
        # blows up to 50×), which lets the cap polygon visually
        # obscure fragments of each hatch line and produces a
        # broken-dash pattern. With identical 3D Z, depth-test
        # ordering between the two is handled deterministically
        # by the Z-layer override below, not by 3D displacement.
        try:
            from OCC.Core.TopLoc import TopLoc_Location as _TL
            hatch_nudge = cap_offset_eps
            try:
                part_bb = Bnd_Box()
                brepbndlib.Add(cap_compound, part_bb, True)
                if not part_bb.IsVoid():
                    pxmn, pymn, pzmn, pxmx, pymx, pzmx = part_bb.Get()
                    part_diag = (
                        (pxmx - pxmn) ** 2
                        + (pymx - pymn) ** 2
                        + (pzmx - pzmn) ** 2
                    ) ** 0.5
                    if part_diag > 1e-9:
                        scale = min(50.0, max(1.0, scene_diag / part_diag))
                        hatch_nudge = cap_offset_eps * scale
            except (AttributeError, RuntimeError, TypeError):
                pass
            nudge = gp_Trsf()
            nudge.SetTranslation(gp_Vec(
                n[0] * hatch_nudge,
                n[1] * hatch_nudge,
                n[2] * hatch_nudge,
            ))
            ctx.SetLocation(hatch_ais, _TL(nudge))
        except (AttributeError, TypeError, RuntimeError, ImportError):
            log.debug("cap: hatch nudge failed", exc_info=True)

        for clip in other_clips:
            try:
                hatch_ais.AddClipPlane(clip)
            except (AttributeError, TypeError, RuntimeError):
                pass

        try:
            # Use the (ais, update_viewer) overload — the
            # 4-arg variant with a ``-1`` selection mode is
            # rejected by some pythonocc-core builds and
            # silently fails to render. The display mode was
            # already set on the AIS itself above.
            ctx.Display(hatch_ais, False)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("cap: hatch Display failed", exc_info=True)
            return None

        # Push the hatch onto a higher Z-layer than the cap
        # fill so it draws *after* the cap regardless of depth-
        # buffer values — the deterministic fix for the
        # Z-fighting that turned long hatch lines into broken
        # dashes under perspective zoom. The hatch geometry is
        # already bounded to the cap's interior (computed in
        # plane-UV via ``BRepClass_FaceClassifier``), so layer-
        # ordering doesn't cause it to bleed beyond the cap.
        try:
            from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Top
            ctx.SetZLayer(hatch_ais, Graphic3d_ZLayerId_Top)
        except (AttributeError, TypeError, RuntimeError, ImportError):
            log.debug("cap: hatch SetZLayer(Top) failed", exc_info=True)
        try:
            # Disable all selection on the hatch overlay so
            # picks pass through to the cap face underneath.
            ctx.Deactivate(hatch_ais)
        except (AttributeError, TypeError, RuntimeError):
            pass
        return hatch_ais

    def _cap_via_common(
        self, world_shape: Any, pln: gp_Pln,
    ) -> Any | None:
        """Cap geometry via ``BRepAlgoAPI_Common(big_face, solid)``.

        Build a square planar face on *pln* large enough to cover
        *world_shape*'s bounding box (plus generous margin), then
        intersect it with *world_shape*. The result of Common
        between a 2D face and a 3D solid is, by OCCT's set-
        intersection definition, the part of the face that lies
        inside the solid — which is exactly the planar cross
        section we want for the cap.

        Returns a ``TopoDS_Compound`` containing every planar face
        in the result whose surface is parallel to *pln*. We
        filter on coplanarity because Common can occasionally
        emit zero-area edges or vertex degeneracies as separate
        sub-shapes; filtering keeps only the actual cap faces.

        Returns ``None`` if any step fails (bad bbox, degenerate
        face, boolean op refused) so the caller can fall back to
        the wire-stitching pipeline.
        """
        try:
            from OCC.Core.BRep import BRep_Builder, BRep_Tool
            from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
            from OCC.Core.BRepBuilderAPI import (
                BRepBuilderAPI_MakeEdge,
                BRepBuilderAPI_MakeFace,
                BRepBuilderAPI_MakeWire,
            )
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
            from OCC.Core.gp import gp_Pnt
            from OCC.Core.Geom import Geom_Plane
            from OCC.Core.TopAbs import TopAbs_FACE
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopoDS import TopoDS_Compound, topods
        except ImportError:
            log.debug("cap: Common pipeline imports failed", exc_info=True)
            return None

        # Bbox of the world-transformed shape — used for sizing
        # the big planar face large enough that the cross section
        # is fully contained in it.
        bb = Bnd_Box()
        try:
            brepbndlib.Add(world_shape, bb, True)
            if bb.IsVoid():
                return None
            xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
        except (RuntimeError, TypeError, AttributeError):
            return None
        diag = (
            (xmax - xmin) ** 2
            + (ymax - ymin) ** 2
            + (zmax - zmin) ** 2
        ) ** 0.5
        if diag <= 0.0:
            return None
        half_size = diag * 1.5

        ax3 = pln.Position()
        o = ax3.Location()
        xd = ax3.XDirection()
        yd = ax3.YDirection()
        ox, oy, oz = o.X(), o.Y(), o.Z()
        xx, xy, xz = xd.X(), xd.Y(), xd.Z()
        yx, yy, yz = yd.X(), yd.Y(), yd.Z()

        # Project the bbox center onto the plane so the big face
        # is centred on the cross section regardless of where the
        # plane's origin is in world space.
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        cz = 0.5 * (zmin + zmax)
        dcx = cx - ox
        dcy = cy - oy
        dcz = cz - oz
        nu = dcx * xx + dcy * xy + dcz * xz
        nv = dcx * yx + dcy * yy + dcz * yz
        fcx = ox + nu * xx + nv * yx
        fcy = oy + nu * xy + nv * yy
        fcz = oz + nu * xz + nv * yz

        def corner(s_u: float, s_v: float) -> Any:
            return gp_Pnt(
                fcx + s_u * half_size * xx + s_v * half_size * yx,
                fcy + s_u * half_size * xy + s_v * half_size * yy,
                fcz + s_u * half_size * xz + s_v * half_size * yz,
            )

        try:
            p1 = corner(-1.0, -1.0)
            p2 = corner(+1.0, -1.0)
            p3 = corner(+1.0, +1.0)
            p4 = corner(-1.0, +1.0)
            e1 = BRepBuilderAPI_MakeEdge(p1, p2).Edge()
            e2 = BRepBuilderAPI_MakeEdge(p2, p3).Edge()
            e3 = BRepBuilderAPI_MakeEdge(p3, p4).Edge()
            e4 = BRepBuilderAPI_MakeEdge(p4, p1).Edge()
            mw = BRepBuilderAPI_MakeWire(e1, e2, e3, e4)
            if not mw.IsDone():
                return None
            big_wire = mw.Wire()
            mf = BRepBuilderAPI_MakeFace(pln, big_wire, True)
            if not mf.IsDone():
                return None
            big_face = mf.Face()
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: big-face build failed", exc_info=True)
            return None

        try:
            cmn = BRepAlgoAPI_Common(big_face, world_shape)
            try:
                fuzzy = self._section_fuzzy_value(world_shape)
                if fuzzy > 0.0:
                    cmn.SetFuzzyValue(fuzzy)
            except (AttributeError, TypeError, RuntimeError):
                pass
            cmn.Build()
            if not cmn.IsDone():
                return None
            common_shape = cmn.Shape()
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: BRepAlgoAPI_Common raised", exc_info=True)
            return None

        # Collect every face of the result whose underlying
        # surface is the cut plane (parallel direction, matching
        # location to within tolerance). The Common can also emit
        # 1D / 0D residue (free edges, vertices) on degenerate
        # input — the explorer with TopAbs_FACE filters those
        # out without us having to inspect them.
        builder = BRep_Builder()
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)
        n_target = pln.Axis().Direction()
        cap_count = 0
        try:
            exp = TopExp_Explorer(common_shape, TopAbs_FACE)
            while exp.More():
                try:
                    f = topods.Face(exp.Current())
                    surf = BRep_Tool.Surface(f)
                    geom_pln = Geom_Plane.DownCast(surf)
                    if geom_pln is not None:
                        face_pln = geom_pln.Pln()
                        if face_pln.Axis().Direction().IsParallel(
                            n_target, 1e-4,
                        ):
                            builder.Add(compound, f)
                            cap_count += 1
                except (RuntimeError, TypeError, AttributeError):
                    pass
                exp.Next()
        except (RuntimeError, TypeError, AttributeError):
            return None
        if cap_count == 0:
            return None
        log.debug(
            "cap: Common pipeline produced %d planar face(s)",
            cap_count,
        )
        return compound

    def _plane_crosses_shape_bbox(
        self, shape: Any, pln: gp_Pln,
    ) -> bool:
        """Cheap reject: does *pln* actually cut into *shape*'s bbox?

        ``BRepAlgoAPI_Section`` is expensive enough that calling it on
        every part for every offset tick of a 1000-part assembly
        dominates the frame time even when most parts sit completely
        on one side of the plane. The bbox half-space test costs eight
        dot products and rejects 80–95% of parts on a typical cut.
        """
        try:
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
        except ImportError:
            return True
        bb = Bnd_Box()
        try:
            brepbndlib.Add(shape, bb, True)
        except (TypeError, RuntimeError, AttributeError):
            return True
        try:
            if bb.IsVoid():
                return False
            xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
        except (RuntimeError, AttributeError):
            return True
        diag = (
            (xmax - xmin) ** 2
            + (ymax - ymin) ** 2
            + (zmax - zmin) ** 2
        ) ** 0.5
        if diag <= 0.0:
            return False
        n = pln.Axis().Direction()
        o = pln.Location()
        nx, ny, nz = n.X(), n.Y(), n.Z()
        ox, oy, oz = o.X(), o.Y(), o.Z()
        signed = [
            (cx - ox) * nx + (cy - oy) * ny + (cz - oz) * nz
            for cx in (xmin, xmax)
            for cy in (ymin, ymax)
            for cz in (zmin, zmax)
        ]
        cross_tol = max(1e-3, diag * 1e-5)
        return (min(signed) - cross_tol) * (max(signed) + cross_tol) <= 0.0

    def _section_edges_compound(
        self, shape: Any, pln: gp_Pln,
    ) -> Any | None:
        """Raw intersection edges between *shape* and *pln*.

        Wraps ``BRepAlgoAPI_Section`` with the settings that give the
        cleanest curve output for capping: PCurve-on-input-1 enabled
        (so wire stitching has 2D pcurves to work with) and
        approximation enabled (boundary-representation curves get
        approximated to BSplines — matters for analytical surfaces
        that the section produces as Geom_Line / Geom_Circle on
        input but Geom_BSpline on output).

        Returns a ``TopoDS_Compound`` of all the section edges, or
        ``None`` if the algorithm fails or produces no edges.
        """
        try:
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Section
            from OCC.Core.TopAbs import TopAbs_EDGE
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopoDS import TopoDS_Compound
        except ImportError:
            log.debug("cap: section imports failed", exc_info=True)
            return None
        try:
            sec = BRepAlgoAPI_Section(shape, pln, False)
            try:
                sec.ComputePCurveOn1(True)
            except (AttributeError, TypeError, RuntimeError):
                pass
            try:
                sec.Approximation(True)
            except (AttributeError, TypeError, RuntimeError):
                pass
            # Fuzzy value: scaled to the input shape's bbox diag.
            # OCCT's section algorithm has knife-edge behaviour
            # right at tangent grazing of analytical surfaces (cut
            # plane just brushing the lateral surface of a
            # cylindrical bolt-hole boss): the result is neither a
            # clean miss nor a clean cut, but a single tangent
            # line that stitches into the main outer perimeter as
            # a figure-8 pinch. Setting a fuzzy value of ~1e-6 of
            # the bbox diagonal nudges the algorithm to make a
            # decision either way and avoids the pathological
            # half-resolved curve.
            try:
                fuzzy = self._section_fuzzy_value(shape)
                if fuzzy > 0.0:
                    sec.SetFuzzyValue(fuzzy)
            except (AttributeError, TypeError, RuntimeError):
                pass
            sec.Build()
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: BRepAlgoAPI_Section raised", exc_info=True)
            return None
        try:
            if not sec.IsDone():
                return None
            sec_shape = sec.Shape()
        except (AttributeError, RuntimeError, TypeError):
            return None

        builder = BRep_Builder()
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)
        exp = TopExp_Explorer(sec_shape, TopAbs_EDGE)
        n_edges = 0
        while exp.More():
            try:
                builder.Add(compound, exp.Current())
                n_edges += 1
            except (RuntimeError, TypeError, AttributeError):
                pass
            exp.Next()
        if n_edges == 0:
            return None
        return compound

    def _section_fuzzy_value(self, shape: Any) -> float:
        """Scene-scaled fuzzy value for ``BRepAlgoAPI_Section``.

        Returns ~ ``bbox_diag * 1e-6``, clamped to a sane minimum.
        Small enough that real intersection geometry is unaffected,
        large enough to absorb the tangent-grazing pathology that
        creates figure-8 pinch wires.
        """
        try:
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
        except ImportError:
            return 1e-6
        bb = Bnd_Box()
        try:
            brepbndlib.Add(shape, bb, True)
            if bb.IsVoid():
                return 1e-6
            xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
        except (RuntimeError, TypeError, AttributeError):
            return 1e-6
        diag = (
            (xmax - xmin) ** 2
            + (ymax - ymin) ** 2
            + (zmax - zmin) ** 2
        ) ** 0.5
        return max(1e-6, diag * 1e-6)

    def _split_pinch_wire(self, wire: Any) -> list[Any]:
        """Split a self-touching (figure-8) wire at pinch vertices.

        Tangent grazing of an analytical surface (very common when
        a cut plane just brushes the lateral wall of a cylindrical
        bolt-hole boss or a fillet's tangent plane) produces section
        curves that connect to the surrounding outer-perimeter
        edges through a *single shared vertex* — not via a small
        edge of their own, so the length-filter step can't catch
        them. After ``ConnectEdgesToWires`` stitches everything,
        the result is a closed wire that visits the tangency
        vertex twice: a figure-8 pinch, topologically two
        separate loops glued at one point.

        ``BRepBuilderAPI_MakeFace`` either fails outright or builds
        a malformed face when handed a figure-8, dropping that
        whole region from the cap (the user's symptom: frame
        perimeter missing while X-strut cross-sections render
        fine).

        We walk the wire with ``BRepTools_WireExplorer``, snap each
        edge's start vertex to a tolerance grid, and look for
        repeated positions. Edges between two visits to the same
        position form a closed lobe; the rest of the walk forms
        another wire that we recurse into so even multi-pinch
        wires (more than one tangent) split correctly. Each lobe
        is rebuilt as its own ``TopoDS_Wire`` via
        ``BRepBuilderAPI_MakeWire``.

        Returns the original wire wrapped in a single-element list
        when no pinch is detected.
        """
        try:
            from OCC.Core.BRep import BRep_Tool
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeWire
            from OCC.Core.BRepTools import BRepTools_WireExplorer
            from OCC.Core.TopoDS import topods
        except ImportError:
            return [wire]

        edges: list[Any] = []
        starts: list[tuple[float, float, float]] = []
        try:
            wexp = BRepTools_WireExplorer(wire)
            count = 0
            while wexp.More() and count < 4096:
                try:
                    e = topods.Edge(wexp.Current())
                    v = wexp.CurrentVertex()
                    p = BRep_Tool.Pnt(v)
                    edges.append(e)
                    starts.append((p.X(), p.Y(), p.Z()))
                except (RuntimeError, TypeError, AttributeError):
                    pass
                wexp.Next()
                count += 1
        except (RuntimeError, TypeError, AttributeError):
            return [wire]

        if len(edges) < 2:
            return [wire]

        # Snap to a 1e-5 grid for tolerant vertex-position match.
        # ``ConnectEdgesToWires`` typically produces shared
        # ``TopoDS_Vertex`` instances at common points so the snap
        # is mostly a no-op, but the position-based fallback
        # catches the case where stitching tolerance let
        # geometrically coincident vertices remain distinct.
        snap_grid = 1e-5

        def snap(p: tuple[float, float, float]) -> tuple[int, int, int]:
            return (
                int(round(p[0] / snap_grid)),
                int(round(p[1] / snap_grid)),
                int(round(p[2] / snap_grid)),
            )

        def split_recursive(
            edge_list: list[Any],
            start_list: list[tuple[float, float, float]],
        ) -> list[list[Any]]:
            if len(edge_list) < 2:
                return [edge_list] if edge_list else []
            seen: dict[tuple[int, int, int], int] = {}
            for i, p in enumerate(start_list):
                sp = snap(p)
                if sp in seen:
                    j = seen[sp]
                    lobe = edge_list[j:i]
                    rest_edges = edge_list[:j] + edge_list[i:]
                    rest_starts = start_list[:j] + start_list[i:]
                    return [lobe] + split_recursive(
                        rest_edges, rest_starts,
                    )
                seen[sp] = i
            return [edge_list]

        lobes = split_recursive(edges, starts)

        if len(lobes) <= 1:
            return [wire]

        result: list[Any] = []
        for lobe_edges in lobes:
            if not lobe_edges:
                continue
            try:
                mk = BRepBuilderAPI_MakeWire()
                for e in lobe_edges:
                    mk.Add(e)
                if mk.IsDone():
                    result.append(topods.Wire(mk.Wire()))
            except (RuntimeError, TypeError, AttributeError):
                log.debug("cap: pinch-split MakeWire failed", exc_info=True)

        if not result:
            return [wire]
        log.info(
            "cap: split self-touching wire into %d lobe(s) (was %d edges)",
            len(result), len(edges),
        )
        return result

    def _connect_edges_to_closed_wires(
        self, edges_compound: Any, pln: gp_Pln,
    ) -> list[Any]:
        """Stitch a compound of edges into a list of closed, healed wires.

        Uses ``ShapeAnalysis_FreeBounds.ConnectEdgesToWires`` (the
        same algorithm OCCT's STEP / IGES importers use to turn loose
        edges into wires). We pass *non-shared* mode (False) so a
        topology with multiple disconnected loops on the cut plane
        comes out as multiple wires — exactly what we need to
        classify outer-vs-hole.

        Each candidate wire is then *healed* on *pln* via
        :meth:`_heal_wire_on_plane` (BRepLib.BuildCurves3d +
        ShapeFix_Wire) so small tolerance-induced gaps don't cause
        ``Closed()`` to lie or ``BRepBuilderAPI_MakeFace`` to fail
        silently down the line. Wires that still come back open after
        healing are dropped — a non-closed boundary on the cut plane
        indicates either a sliver from analytical-surface
        intersection noise or a non-manifold input shape, neither of
        which can be turned into a meaningful cap face anyway.
        """
        try:
            from OCC.Core.ShapeAnalysis import ShapeAnalysis_FreeBounds
            from OCC.Core.TopAbs import TopAbs_EDGE
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopoDS import topods
            from OCC.Core.TopTools import TopTools_HSequenceOfShape
        except ImportError:
            log.debug("cap: wire-stitch imports failed", exc_info=True)
            return []

        edges_seq = TopTools_HSequenceOfShape()
        exp = TopExp_Explorer(edges_compound, TopAbs_EDGE)
        while exp.More():
            try:
                edges_seq.Append(exp.Current())
            except (RuntimeError, TypeError):
                pass
            exp.Next()
        wires_seq = TopTools_HSequenceOfShape()
        try:
            ShapeAnalysis_FreeBounds.ConnectEdgesToWires(
                edges_seq, 1e-6, False, wires_seq,
            )
        except (RuntimeError, TypeError, AttributeError):
            try:
                wires_seq = ShapeAnalysis_FreeBounds.ConnectEdgesToWires(
                    edges_seq, 1e-6, False,
                )
            except (RuntimeError, TypeError, AttributeError):
                log.debug("cap: ConnectEdgesToWires failed", exc_info=True)
                return []
        try:
            wires_len = wires_seq.Length()
        except (AttributeError, RuntimeError, TypeError):
            return []
        wires: list[Any] = []
        for i in range(1, wires_len + 1):
            try:
                w = topods.Wire(wires_seq.Value(i))
            except (RuntimeError, TypeError, AttributeError):
                continue
            # Split before healing: a figure-8 wire has its
            # tangent-grazing pinch already in place from the
            # stitch step, and ``ShapeFix_Wire`` will happily
            # "heal" the figure-8 by force-closing it as a single
            # malformed loop. Splitting first gives healing two
            # clean lobes to operate on.
            for sub in self._split_pinch_wire(w):
                healed = self._heal_wire_on_plane(sub, pln)
                if healed is None:
                    continue
                try:
                    is_closed = bool(healed.Closed())
                except (AttributeError, TypeError, RuntimeError):
                    is_closed = True
                if not is_closed:
                    continue
                wires.append(healed)
        return wires

    def _heal_wire_on_plane(
        self, wire: Any, pln: gp_Pln,
    ) -> Any | None:
        """Heal *wire* on *pln*: rebuild 3D curves + close tolerance gaps.

        OCCT section + connect-edges-to-wires can leave wires that
        *look* closed but have:

        * missing 3D curves on edges that only carry pcurves (the
          section algorithm sometimes produces these);
        * vertex pairs that share a point in space but are different
          ``TopoDS_Vertex`` instances (so ``Closed()`` returns False);
        * edges in the wrong order around the loop (leftover from
          stitching disconnected fragments).

        ``BRepLib.BuildCurves3d`` regenerates any missing 3D curves
        from pcurves, and ``ShapeFix_Wire`` (with the cut plane as
        the reference face) re-orders, re-connects, and force-closes
        the wire. After healing, ``BRepBuilderAPI_MakeFace`` succeeds
        on wires that previously returned ``IsDone() == False``,
        which was the symptom of "section produced edges, no cap
        face appears" the user was seeing.

        Returns the healed ``TopoDS_Wire`` or ``None`` on hard
        failure (the original wire is returned if healing partially
        fails, which is usually still good enough to face).
        """
        try:
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
            from OCC.Core.BRepLib import breplib
            from OCC.Core.ShapeFix import ShapeFix_Wire
            from OCC.Core.TopoDS import topods
        except ImportError:
            return wire
        try:
            breplib.BuildCurves3d(wire)
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: BuildCurves3d failed", exc_info=True)
        ref_face = None
        try:
            mk = BRepBuilderAPI_MakeFace(pln)
            if mk.IsDone():
                ref_face = mk.Face()
        except (RuntimeError, TypeError, AttributeError):
            ref_face = None
        try:
            fixer = ShapeFix_Wire()
            fixer.Load(wire)
            if ref_face is not None:
                fixer.SetFace(ref_face)
            try:
                fixer.SetPrecision(1e-6)
                fixer.SetMaxTolerance(1e-3)
            except (AttributeError, TypeError, RuntimeError):
                pass
            try:
                fixer.FixReorder()
                fixer.FixConnected()
                fixer.FixClosed()
            except (AttributeError, TypeError, RuntimeError):
                fixer.Perform()
            healed = fixer.Wire()
            if healed is None:
                return wire
            return topods.Wire(healed)
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: ShapeFix_Wire failed", exc_info=True)
            return wire

    def _build_cap_faces_with_holes(
        self, wires: list[Any], pln: gp_Pln,
    ) -> Any | None:
        """Build a compound of cap faces with proper hole topology.

        Pipeline (after upstream healing in
        :meth:`_connect_edges_to_closed_wires`):

        1. For each wire build a *helper* planar face on *pln*
           (``BRepBuilderAPI_MakeFace``). Wires whose helper face
           fails or whose area is sub-pixel are dropped.
        2. For each helper face find a *guaranteed-interior* 2D
           sample point via :meth:`_safe_uv_sample_inside_face` —
           area centroid first, with a multi-sample fallback that
           shifts edge mid-points towards the centroid and validates
           with ``BRepClass_FaceClassifier``. This is the bit that
           was fragile before: a midpoint lying *on* the wire
           classifies as ON for some other helpers and IN for
           others, randomly, depending on tolerance.
        3. Sort helpers by area DESC. The natural rule
           "largest = outer, smaller inside = holes" then becomes a
           simple sweep: for each wire i, its parent is the *latest*
           predecessor (smallest still-larger wire) whose helper
           face contains i's sample point.
        4. Containment-tree depth: even = outer, odd = hole, etc.
        5. For each outer wire build the final face with that wire
           as boundary and every direct child wire reversed and
           added as a hole — the standard OCCT idiom for faces with
           holes.
        """
        try:
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.BRepClass import BRepClass_FaceClassifier
            from OCC.Core.BRepGProp import brepgprop
            from OCC.Core.gp import gp_Pnt2d
            from OCC.Core.GProp import GProp_GProps
            from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_OUT
            from OCC.Core.TopoDS import TopoDS_Compound, topods
        except ImportError:
            log.debug("cap: face-build imports failed", exc_info=True)
            return None

        # 1+2. Per-wire helper info: (wire, helper_face, sample_uv, area).
        # Each wire is first re-oriented to CCW in plane UV before
        # we build the helper face. Without this step, OCCT's
        # section + ``ConnectEdgesToWires`` returns wires with an
        # arbitrary winding direction (driven by edge stitching
        # order, not topology), and ``BRepBuilderAPI_MakeFace``
        # *honors* that orientation: a CW outer wire produces a
        # face whose ``TopAbs_IN`` region is the *exterior* of the
        # wire. Every subsequent classifier check against that
        # broken helper returns the wrong answer, which is what
        # caused the center-hole-filled / inverted-fill / missing-
        # wedge symptoms — the containment graph itself was wrong.
        #
        # Even with the shoelace-orientation logic, pathological
        # wires (degenerate slivers, tangent-only intersections,
        # self-touching loops on numerical noise) can leak through
        # with an inverted helper face. We validate each helper by
        # classifying its own centroid against itself: a correctly
        # oriented planar face must contain its own centroid (or
        # at least classify it ON, never OUT). If the centroid
        # falls OUT, the wire orientation is wrong; we flip and
        # rebuild. This is the per-wire safety net for the
        # "majority of slices look good but one is reversed" case.
        helpers: list[tuple[Any, Any, tuple[float, float], float]] = []
        for raw_w in wires:
            w = self._orient_wire_ccw_on_plane(raw_w, pln)
            helper_face: Any | None = None
            for attempt in range(2):
                try:
                    mk = BRepBuilderAPI_MakeFace(pln, w, True)
                    if not mk.IsDone():
                        break
                    helper_face = mk.Face()
                except (RuntimeError, TypeError, AttributeError):
                    helper_face = None
                    break
                try:
                    props = GProp_GProps()
                    brepgprop.SurfaceProperties(helper_face, props)
                    c3d = props.CentreOfMass()
                except (RuntimeError, TypeError, AttributeError):
                    break
                ax3 = pln.Position()
                origin = ax3.Location()
                xdir = ax3.XDirection()
                ydir = ax3.YDirection()
                dx = c3d.X() - origin.X()
                dy = c3d.Y() - origin.Y()
                dz = c3d.Z() - origin.Z()
                cu = (
                    dx * xdir.X() + dy * xdir.Y() + dz * xdir.Z()
                )
                cv = (
                    dx * ydir.X() + dy * ydir.Y() + dz * ydir.Z()
                )
                try:
                    cls = BRepClass_FaceClassifier()
                    cls.Perform(helper_face, gp_Pnt2d(cu, cv), 1e-6)
                    state = cls.State()
                except (RuntimeError, TypeError, AttributeError):
                    state = None
                if state != TopAbs_OUT:
                    break
                if attempt == 0:
                    try:
                        w = topods.Wire(w.Reversed())
                    except (RuntimeError, TypeError, AttributeError):
                        helper_face = None
                        break
                    helper_face = None
                    continue
                helper_face = None
                log.debug(
                    "cap: helper face centroid OUT after "
                    "orientation flip — wire dropped",
                )
            if helper_face is None:
                continue
            try:
                props = GProp_GProps()
                brepgprop.SurfaceProperties(helper_face, props)
                area = abs(float(props.Mass()))
            except (RuntimeError, TypeError, AttributeError):
                area = 0.0
            if area < 1e-12:
                continue
            uv = self._safe_uv_sample_inside_face(helper_face, w, pln)
            if uv is None:
                continue
            helpers.append((w, helper_face, uv, area))

        if not helpers:
            return None

        # 3. Sort by area DESC; in this order, parent indices are
        # always strictly less than child indices, so the
        # "smallest-enclosing" search becomes a single pass over
        # earlier (larger) wires. By construction this also
        # *guarantees* the largest-area wire is treated as outer
        # (depth 0): index 0 has no predecessors to scan, so
        # ``parents[0]`` stays at -1 — even if a borderline ``ON``
        # classification would otherwise have made the largest cap
        # face vanish as a (non-existent) hole.
        helpers.sort(key=lambda h: h[3], reverse=True)
        n = len(helpers)

        # Classifier tolerance scaled to the model's UV span. OCCT's
        # ``BRepClass_FaceClassifier`` treats *tol* as a 2D distance
        # in plane parameters; for a planar face that's identical
        # to world units. A fixed 1e-7 was way too tight for
        # millimetre-scale CAD with typical sealing tolerances of
        # 1e-4 mm — concentric circles (center hole inside outer
        # ring) classified as ``ON`` instead of ``IN``, leaving
        # the inner wire orphaned and erroneously promoted to outer.
        us = [h[2][0] for h in helpers]
        vs = [h[2][1] for h in helpers]
        span = max(
            max(us) - min(us) if us else 0.0,
            max(vs) - min(vs) if vs else 0.0,
            1.0,
        )
        classify_tol = max(1e-6, span * 1e-6)

        # Pairwise containment with explicit IN/ON priority.
        #
        # ``IN`` wins outright — when both an IN match and an ON
        # match are found in the predecessor list, the IN one is
        # the real (non-degenerate) parent. ``ON`` is taken as a
        # *fallback*: a sample point sitting on the tolerance band
        # of a larger wire's edge (very common with concentric or
        # tangent loops) needs to be treated as enclosed, otherwise
        # the inner wire becomes orphaned (= filled outer face
        # where it should be a hole). We also gate parent area to
        # be strictly larger than child area by a tiny relative
        # margin so two near-coincident wires can't accidentally
        # claim each other as parent.
        parents: list[int] = [-1] * n
        for i in range(n):
            ui, vi = helpers[i][2]
            pnt = gp_Pnt2d(ui, vi)
            parent_in = -1
            parent_on = -1
            for j in range(i - 1, -1, -1):
                if helpers[j][3] <= helpers[i][3] * (1.0 + 1e-9):
                    continue
                try:
                    classifier = BRepClass_FaceClassifier()
                    classifier.Perform(helpers[j][1], pnt, classify_tol)
                    state = classifier.State()
                except (RuntimeError, TypeError, AttributeError):
                    continue
                if state == TopAbs_IN:
                    parent_in = j
                    break
                if state == TopAbs_ON and parent_on < 0:
                    parent_on = j
            parents[i] = parent_in if parent_in >= 0 else parent_on

        # 4. Depth in the containment tree.
        depth: list[int] = [0] * n
        for i in range(n):
            d = 0
            p = parents[i]
            visited = 0
            while p >= 0 and visited < n:
                d += 1
                p = parents[p]
                visited += 1
            depth[i] = d

        # 5. Build final faces.
        #
        # Pre-conditioning per wire:
        #   * heal on *pln* (BRepLib.BuildCurves3d + ShapeFix_Wire)
        #     to recover from any closure damage inflicted by
        #     upstream stitching;
        #   * re-orient to CCW in plane UV — healing can re-order
        #     edges and flip the winding, and we must restore the
        #     CCW invariant the helpers were built with so the
        #     final face's interior is on the correct side.
        #
        # Outer boundary: the (CCW) wire is passed straight to
        # ``BRepBuilderAPI_MakeFace``. Holes: we ``.Reversed()``
        # the (CCW) hole wire to CW — the standard OCCT idiom for
        # "this wire encloses an inner air pocket".
        builder = BRep_Builder()
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)
        built = 0
        for i in range(n):
            if depth[i] % 2 != 0:
                continue
            outer_wire = self._heal_wire_on_plane(helpers[i][0], pln)
            if outer_wire is None:
                outer_wire = helpers[i][0]
            outer_wire = self._orient_wire_ccw_on_plane(outer_wire, pln)
            try:
                mk = BRepBuilderAPI_MakeFace(pln, outer_wire, True)
            except (RuntimeError, TypeError, AttributeError):
                continue
            if not mk.IsDone():
                continue
            for j in range(n):
                if parents[j] != i:
                    continue
                hole_wire = self._heal_wire_on_plane(helpers[j][0], pln)
                if hole_wire is None:
                    hole_wire = helpers[j][0]
                hole_wire = self._orient_wire_ccw_on_plane(hole_wire, pln)
                # Hole wires must be CW (opposite orientation to
                # the outer boundary). After CCW-normalisation
                # ``Reversed()`` lands us at exactly that.
                try:
                    rev = topods.Wire(hole_wire.Reversed())
                    mk.Add(rev)
                except (RuntimeError, TypeError, AttributeError):
                    log.debug("cap: hole wire add failed", exc_info=True)
                    continue
            try:
                if not mk.IsDone():
                    continue
                builder.Add(compound, mk.Face())
                built += 1
            except (RuntimeError, TypeError, AttributeError):
                continue

        if built == 0:
            return None
        log.debug(
            "cap: built %d face(s) from %d wire(s) (%d hole(s))",
            built, n,
            sum(1 for d in depth if d % 2 != 0),
        )
        return compound

    def _orient_wire_ccw_on_plane(
        self, wire: Any, pln: gp_Pln,
    ) -> Any:
        """Return *wire* re-oriented so its UV-plane winding is CCW.

        OCCT's section + connect-edges-to-wires hands back wires
        with arbitrary winding (CW or CCW) determined by the edge
        stitching order, not by topology. ``BRepBuilderAPI_MakeFace``
        treats the wire orientation as authoritative: a CW outer
        wire builds a face whose ``TopAbs_IN`` region is the
        *exterior* of the wire. That single subtlety silently
        broke all the classifier-driven hole logic — the
        containment graph was being built from helper faces with
        their interior on the wrong side, causing inverted fills
        (cap covers air gaps instead of metal) and orphaned inner
        loops (center hole gets filled because outer wire's
        helper says "you're outside me").

        Implementation: walk the wire with
        ``BRepTools_WireExplorer``, sample 8 points per edge in the
        wire's *walking direction* (param order flipped on
        ``TopAbs_REVERSED`` edges so successive samples trace the
        boundary continuously — without this, reversed edges land
        the polyline on top of itself and the shoelace sum's sign
        flips for one slice in N), project each sample to the
        plane's 2D frame, and apply the shoelace formula. Positive
        signed area = CCW (left as-is); negative = CW (returned as
        ``wire.Reversed()``).
        """
        try:
            from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
            from OCC.Core.BRepTools import BRepTools_WireExplorer
            from OCC.Core.TopAbs import TopAbs_REVERSED
            from OCC.Core.TopoDS import topods
        except ImportError:
            return wire

        ax3 = pln.Position()
        o = ax3.Location()
        xd = ax3.XDirection()
        yd = ax3.YDirection()
        ox, oy, oz = o.X(), o.Y(), o.Z()
        xx, xy, xz = xd.X(), xd.Y(), xd.Z()
        yx, yy, yz = yd.X(), yd.Y(), yd.Z()

        pts: list[tuple[float, float]] = []
        try:
            wexp = BRepTools_WireExplorer(wire)
            edge_count = 0
            while wexp.More() and edge_count < 256:
                try:
                    edge = topods.Edge(wexp.Current())
                    curve = BRepAdaptor_Curve(edge)
                    t0 = curve.FirstParameter()
                    t1 = curve.LastParameter()
                    try:
                        ori = wexp.Orientation()
                    except (AttributeError, TypeError, RuntimeError):
                        ori = None
                    if ori == TopAbs_REVERSED:
                        # Walk this edge backwards so successive
                        # polyline points stay continuous. Without
                        # this, an edge that the wire traverses
                        # tail-to-head still gets sampled head-to-
                        # tail by ``BRepAdaptor_Curve.Value(t)``,
                        # injecting a fold in the polyline that
                        # randomly inverts the shoelace area sign.
                        t_lo, t_hi = t1, t0
                    else:
                        t_lo, t_hi = t0, t1
                    for k in range(8):
                        t = t_lo + (t_hi - t_lo) * (k / 8.0)
                        p3d = curve.Value(t)
                        dx = p3d.X() - ox
                        dy = p3d.Y() - oy
                        dz = p3d.Z() - oz
                        u = dx * xx + dy * xy + dz * xz
                        v = dx * yx + dy * yy + dz * yz
                        pts.append((u, v))
                except (RuntimeError, TypeError, AttributeError):
                    pass
                wexp.Next()
                edge_count += 1
        except (RuntimeError, TypeError, AttributeError):
            return wire

        if len(pts) < 3:
            return wire

        signed_area = 0.0
        m = len(pts)
        for i in range(m):
            u0, v0 = pts[i]
            u1, v1 = pts[(i + 1) % m]
            signed_area += u0 * v1 - u1 * v0
        if signed_area >= 0.0:
            return wire
        try:
            return topods.Wire(wire.Reversed())
        except (RuntimeError, TypeError, AttributeError):
            return wire

    def _safe_uv_sample_inside_face(
        self, helper_face: Any, wire: Any, pln: gp_Pln,
    ) -> tuple[float, float] | None:
        """Return a 2D sample point *strictly inside* *helper_face*.

        Robust hole classification needs a sample point that is
        unambiguously *inside* the wire's region — not on the wire,
        and not in a concave bay outside it. We try, in order:

        1. **Area centroid** of the helper face (``GProp_GProps``).
           For convex and mildly concave shapes the centroid lies
           inside the region; this is the cheap path.
        2. If the centroid classifies ON or OUT of its own helper
           face (the wire is concave enough that the centroid sits
           in a bay or notch, e.g. a "C" shape), walk the boundary
           and pick **multiple** points on the wire, each shifted
           toward the centroid by a small fraction of the local
           bbox diagonal. Return the first that classifies IN.

        Without this multi-sample fallback, hole-classification on
        non-convex cuts (sweeps through fillets, slot ends, tangent
        cylinders, etc.) randomly assigned holes to wrong parents
        depending on which edge happened to be enumerated first.

        Returns ``None`` if all attempts fail (degenerate wire).
        """
        try:
            from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
            from OCC.Core.BRepClass import BRepClass_FaceClassifier
            from OCC.Core.BRepGProp import brepgprop
            from OCC.Core.BRepTools import BRepTools_WireExplorer
            from OCC.Core.gp import gp_Pnt2d
            from OCC.Core.GProp import GProp_GProps
            from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON
            from OCC.Core.TopoDS import topods
        except ImportError:
            return None

        ax3 = pln.Position()
        o = ax3.Location()
        xd = ax3.XDirection()
        yd = ax3.YDirection()
        ox, oy, oz = o.X(), o.Y(), o.Z()
        xx, xy, xz = xd.X(), xd.Y(), xd.Z()
        yx, yy, yz = yd.X(), yd.Y(), yd.Z()

        def project_uv(p3d: Any) -> tuple[float, float]:
            dx = p3d.X() - ox
            dy = p3d.Y() - oy
            dz = p3d.Z() - oz
            return (
                dx * xx + dy * xy + dz * xz,
                dx * yx + dy * yy + dz * yz,
            )

        # Scale-aware tolerance: the helper face's bbox diagonal
        # gives a sane upper bound for what counts as "boundary
        # noise" in classifier checks (a fixed 1e-7 is too tight
        # for mm-scale CAD).
        try:
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
            bb = Bnd_Box()
            brepbndlib.Add(helper_face, bb, True)
            xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
            face_diag = (
                (xmax - xmin) ** 2
                + (ymax - ymin) ** 2
                + (zmax - zmin) ** 2
            ) ** 0.5
        except (RuntimeError, TypeError, AttributeError, ImportError):
            face_diag = 1.0
        classify_tol = max(1e-6, face_diag * 1e-6)

        def state_at(u: float, v: float) -> int | None:
            try:
                cls = BRepClass_FaceClassifier()
                cls.Perform(helper_face, gp_Pnt2d(u, v), classify_tol)
                return cls.State()
            except (RuntimeError, TypeError, AttributeError):
                return None

        # 1. Area centroid — prefer strictly IN.
        cu = cv = 0.0
        have_centroid = False
        try:
            props = GProp_GProps()
            brepgprop.SurfaceProperties(helper_face, props)
            c3d = props.CentreOfMass()
            cu, cv = project_uv(c3d)
            have_centroid = True
            if state_at(cu, cv) == TopAbs_IN:
                return (cu, cv)
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: centroid sample failed", exc_info=True)

        # 2. Multi-sample fallback: walk edges, sample at three
        # parameters per edge, and shift each sample toward the
        # centroid by a small offset (so the candidate ends up
        # inside the wire even when the wire itself is concave).
        # Without the centroid (step 1 failed entirely) we just
        # return the on-boundary midpoint of the first valid edge —
        # not ideal, but better than failing the whole cap.
        candidates: list[tuple[float, float]] = []
        try:
            wexp = BRepTools_WireExplorer(wire)
            edge_count = 0
            while wexp.More() and edge_count < 64:
                try:
                    edge = topods.Edge(wexp.Current())
                    curve = BRepAdaptor_Curve(edge)
                    t0 = curve.FirstParameter()
                    t1 = curve.LastParameter()
                    for frac in (0.25, 0.5, 0.75):
                        t = t0 + (t1 - t0) * frac
                        p3d = curve.Value(t)
                        eu, ev = project_uv(p3d)
                        if have_centroid:
                            for shrink in (0.001, 0.01, 0.05, 0.2):
                                su = eu + (cu - eu) * shrink
                                sv = ev + (cv - ev) * shrink
                                candidates.append((su, sv))
                        else:
                            candidates.append((eu, ev))
                except (RuntimeError, TypeError, AttributeError):
                    pass
                wexp.Next()
                edge_count += 1
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: edge sample walk failed", exc_info=True)

        # Two-pass: prefer strictly-IN, fall back to ON. ON
        # candidates do still classify reliably against *other*
        # wires' helper faces (because the classifier-tolerance
        # tested there is the same), so accepting an ON sample is
        # better than dropping the wire entirely.
        on_candidate: tuple[float, float] | None = None
        for u, v in candidates:
            s = state_at(u, v)
            if s == TopAbs_IN:
                return (u, v)
            if s == TopAbs_ON and on_candidate is None:
                on_candidate = (u, v)
        if on_candidate is not None:
            return on_candidate

        # Hard fallback: return centroid even if it tested OUT
        # (likely a concave shape where the centroid sits outside
        # all our edge samples too) — better a borderline point
        # than dropping the wire entirely and missing a hole.
        if have_centroid:
            return (cu, cv)
        if candidates:
            return candidates[0]
        return None

    def _remove_cap_ais(self, entry: _SectionEntry) -> None:
        if not entry.cap_ais:
            return
        ctx = self._viewport.context
        for cap in entry.cap_ais:
            try:
                ctx.Remove(cap, False)
            except (TypeError, RuntimeError, AttributeError):
                pass
        entry.cap_ais.clear()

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
