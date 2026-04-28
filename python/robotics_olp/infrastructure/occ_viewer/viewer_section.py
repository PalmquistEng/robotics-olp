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
from dataclasses import dataclass, field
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
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.part import PartDefinition, PartMetadata
from robotics_olp.domain.model.section import SectionPlaneState, SectionSource

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerSectionConfig

log = logging.getLogger(__name__)


# Diagnostic: set ``ROBOTICS_OLP_NO_PREVIEW=1`` to skip creating the
# translucent plane gizmo. Useful when investigating cap rendering
# in isolation from the preview-pose / preview-material code paths.
_SKIP_PREVIEW = os.environ.get("ROBOTICS_OLP_NO_PREVIEW", "").lower() in {"1", "true", "yes"}


# Cap rendering: pure-geometry. We compute real cap faces via
# ``BRepAlgoAPI_Common(big_planar_face, world_shape)`` and
# display the result as ``AIS_Shape``. That gives correct
# geometry that works with picking and measurement, and is
# stable across OpenGL backends — OCCT's stencil-based cap
# (``Graphic3d_ClipPlane.SetCapping(True)``) is silently broken
# on macOS Core-profile GL and we don't use it. A wire-stitch
# pipeline (``BRepAlgoAPI_Section`` → connect-edges → classify)
# is kept as a fallback for the rare case where Common refuses
# the operation, e.g. degenerate solids or non-manifold shells.

# Diagnostic: visualise the raw section edges (the curves
# ``BRepAlgoAPI_Section`` produces) as a red ``AIS_Shape``.
# Helps diagnose cap-fill failures by showing whether the
# intersection step found anything — if red edges are present
# but the cap face isn't, the cap pipeline is at fault.
#
# Default off because computing edges runs a second boolean op
# (``BRepAlgoAPI_Section``) on top of the ``BRepAlgoAPI_Common``
# we already do for the cap, roughly doubling rebuild cost on
# large assemblies. Set ``ROBOTICS_OLP_SECTION_DEBUG=1`` to
# enable when investigating cap issues.
_DEBUG_SECTION_EDGES = os.environ.get(
    "ROBOTICS_OLP_SECTION_DEBUG", "0",
).lower() in {"1", "true", "yes"}

# Cross-hatching of cap faces in the engineering-drawing
# convention (45° / 135° per part instance). The hatch is
# rendered as real line geometry — parallel hatch lines
# intersected analytically with each cap edge's 2D pcurve in
# plane UV, then emitted as 3D edges (see
# :meth:`_build_hatch_compound`). The result is shown as a
# thin black wireframe ``AIS_Shape`` on a higher Z-layer than
# the cap fill so it always wins draw order without relying on
# depth-test fudging.
#
# We don't use OCCT's ``Aspect_IS_HATCH`` interior style
# because it leaves the inter-line gaps transparent (so you
# can see straight through the cap), and on macOS Core-profile
# GL the stipple rendering is unreliable anyway. Set
# ``ROBOTICS_OLP_CAP_HATCH=0`` to skip the overlay entirely.
_CAP_HATCH_ENABLED = os.environ.get(
    "ROBOTICS_OLP_CAP_HATCH", "1",
).lower() in {"1", "true", "yes"}


@dataclass
class _GizmoHandles:
    """AIS shapes for one section's translation manipulator.

    Single handle: ``translate_ais`` is a straight shaft along ±N
    through the plane centre. Drag slides the plane along its
    normal — the spinner in the side panel and this handle drive
    exactly the same parameter (``state.offset_mm``).

    Pose fields (``center_world``, ``n_axis_world`` etc.) cache the
    world-space basis used to size and place the handle. They are
    written by :meth:`_rebuild_section_gizmo` and read by the
    screen-space hit-test in :meth:`section_gizmo_press`. The U/V
    axes are kept around because the wire-tipped arrow uses them
    for cosmetic crosshair "wings" at each tip.
    """

    translate_ais: AIS_Shape | None = None
    center_world: tuple[float, float, float] = (0.0, 0.0, 0.0)
    u_axis_world: tuple[float, float, float] = (1.0, 0.0, 0.0)
    v_axis_world: tuple[float, float, float] = (0.0, 1.0, 0.0)
    n_axis_world: tuple[float, float, float] = (0.0, 0.0, 1.0)
    arrow_len: float = 100.0


@dataclass
class _SectionEntry:
    """Live viewer state for one section plane."""

    state: SectionPlaneState
    clip: Graphic3d_ClipPlane
    preview_ais: AIS_Shape | None = None
    # Computed cross-section cap AIS — one cap face plus one
    # hatch-overlay AIS per clipped part. We draw these ourselves
    # (OCCT's stencil capping is unreliable on macOS Core GL) —
    # see :meth:`_rebuild_cap_ais_for_section`.
    cap_ais: list[AIS_Shape] = None  # type: ignore[assignment]
    # Diagnostic AIS showing the raw section edges (red wireframe).
    # One per part that produced edges. Toggled on by
    # ``_DEBUG_SECTION_EDGES``.
    debug_edges_ais: list[AIS_Shape] = None  # type: ignore[assignment]
    # Cached scene bbox corners (world-space, 8 floats×3) so pose-only
    # updates (offset / flip) don't walk the scene again. Set to an
    # empty tuple when no bbox is available.
    scene_bbox_corners: tuple[tuple[float, float, float], ...] = ()
    # Interactive translation manipulator. Lazily populated by
    # :meth:`_rebuild_section_gizmo` whenever the section is
    # preview-visible.
    gizmo: _GizmoHandles = field(default_factory=_GizmoHandles)
    # Synthetic ComponentInstance UUIDs registered against the
    # cap-instance pool — one per cap AIS that exposes pickable
    # topology (faces / edges / vertices) to Measure mode. Not
    # the same length as ``cap_ais`` because hatch-overlay AIS
    # objects are also stored there but don't get registered.
    cap_pickable_uids: list[UUID] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.cap_ais is None:
            self.cap_ais = []
        if self.debug_edges_ais is None:
            self.debug_edges_ais = []


@dataclass
class _SectionDrag:
    """Live state of an in-progress translation gizmo drag.

    Captured at ``mousePressEvent`` time so subsequent moves can
    compute deltas against a frozen reference frame even though the
    plane state itself is being mutated each frame. The drag axis
    is the *reference* normal (``n_world``) so positive deltas grow
    ``offset_mm`` exactly the same way the spinner does — no
    reanchoring, the offset always reads "how far the plane sits
    from the originally-picked reference surface".
    """

    sid: UUID
    pivot_world: tuple[float, float, float]
    n_world: tuple[float, float, float]
    press_t: float
    press_offset_mm: float


@dataclass
class _CapJob:
    """Per-part input to the parallel cap/hatch geometry phase.

    Captures the bits the worker needs: which TShape to cut
    (``shape_iden`` — the AIS's ``Shape()`` with its intrinsic
    location stripped), the cut plane in that part's identity
    frame (``pln_local`` — already transformed by the inverse of
    ``world_loc``), the *other* active sections' planes expressed
    in the same identity frame (``other_pln_locals`` — used to
    trim the cap topology so it matches the visible volume kept
    by **all** sections), and the per-instance cosmetic data the
    display phase consumes. Workers read these fields only; they
    do not mutate the job.

    Each ``gp_Pln`` in ``other_pln_locals`` carries its kept-side
    direction as the plane's axis: ``pln.Axis().Direction()`` is
    the normal of the half-space we keep — same convention as
    :meth:`OccViewerSectionMixin._effective_pln` so the clip-plane
    feeding GPU and the geometry feeding the BRep both agree.
    """

    ais: Any
    world_loc: Any | None
    shape_iden: Any
    pln_local: gp_Pln
    palette_index: int
    cap_color_q: Quantity_Color
    other_pln_locals: tuple[gp_Pln, ...] = ()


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


def _v3_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v3_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v3_scale(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v3_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v3_cross(
    a: tuple[float, float, float], b: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v3_norm(a: tuple[float, float, float]) -> float:
    return (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) ** 0.5


def _v3_unit(a: tuple[float, float, float]) -> tuple[float, float, float]:
    n = _v3_norm(a)
    if n < 1e-12:
        return (1.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def _closest_param_on_axis_to_ray(
    axis_origin: tuple[float, float, float],
    axis_dir: tuple[float, float, float],
    ray_origin: tuple[float, float, float],
    ray_dir: tuple[float, float, float],
) -> float | None:
    """Closest-point parameter ``t`` along ``axis_origin + t * axis_dir``.

    Returns the ``t`` value of the point on the axis nearest to the
    parametric ray ``ray_origin + s * ray_dir`` (closest two-line
    skew-segments formula). Returns ``None`` when the axis and ray
    are nearly parallel — the cursor doesn't constrain ``t`` in
    that case and the caller should keep the previous value.
    """
    a = _v3_dot(axis_dir, axis_dir)
    b = _v3_dot(axis_dir, ray_dir)
    c = _v3_dot(ray_dir, ray_dir)
    w = _v3_sub(axis_origin, ray_origin)
    d = _v3_dot(axis_dir, w)
    e = _v3_dot(ray_dir, w)
    denom = a * c - b * b
    # Squared sine between axis and ray, normalised: 1 - cos²θ.
    # Below this threshold the two are within ~3° of parallel and
    # the closest-point becomes ill-conditioned.
    if a < 1e-18 or c < 1e-18 or denom < 1e-9 * a * c:
        return None
    return (b * e - c * d) / denom


def _segment_distance_px(
    px: float, py: float,
    sx: float, sy: float,
    ex: float, ey: float,
) -> float:
    """Distance in screen pixels from ``(px, py)`` to segment ``(sx,sy)-(ex,ey)``."""
    dx = ex - sx
    dy = ey - sy
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-12:
        return ((px - sx) ** 2 + (py - sy) ** 2) ** 0.5
    t = ((px - sx) * dx + (py - sy) * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    cx = sx + t * dx
    cy = sy + t * dy
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


# Gizmo cosmetics — wireframe arrow along the plane normal. Blue
# matches the OCCT trihedron / Blender convention for "Z" so users
# associate the colour with "axis of the plane".
_GIZMO_TRANSLATE_RGBA = (0.10, 0.40, 0.95, 1.0)
# Pixel tolerance for the screen-space hit-test against the handle
# segment. Generous enough to grab the thin wireframe at typical
# zoom levels without snagging unrelated geometry.
_GIZMO_HIT_TOLERANCE_PX = 8.0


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

    def _schedule_cap_rebuild_for_other_sections(
        self, exclude_sid: UUID | None,
    ) -> None:
        """Schedule cap-rebuild for every enabled cap-on section other than *exclude_sid*.

        Each cap is now cut against every *other* active section's
        kept half-space (so the cap's BRep topology matches what the
        user can actually see), which means any add / move / flip /
        enable-toggle / remove of one section invalidates the others'
        cap geometry — they need to be re-cut. Reuses the same
        debounced rebuild path as the primary section so back-to-back
        slider changes coalesce into a single rebuild per affected
        section.
        """
        for sid, entry in self._ensure_section_planes().items():
            if sid == exclude_sid:
                continue
            if not (entry.state.enabled and entry.state.cap_on):
                continue
            self._schedule_cap_rebuild(entry)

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
        # Pre-existing caps were cut against the previous (smaller) set
        # of sections; the new plane now also clips them, so their BRep
        # topologies need rebuilding to reflect the multi-section cut.
        self._schedule_cap_rebuild_for_other_sections(state.id)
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
        # Remaining caps were cut against this (now-deleted) section's
        # half-space; without rebuilding their BRep topology would stay
        # over-trimmed — visible artefact: a stray inner edge along the
        # removed section's old position.
        self._schedule_cap_rebuild_for_other_sections(None)
        if not planes:
            self._exit_section_render_mode()
        self._redraw_view()

    def clear_sections(self) -> None:
        planes = self._ensure_section_planes()
        # Cache references concrete TopoDS_TShape handles from the
        # outgoing scene; flushing them now releases their C++
        # memory and prevents next-rebuild lookups from matching
        # stale shapes against fresh ones.
        self.invalidate_section_geom_cache()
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
        # Multi-section topology dependency: any change to this
        # section's plane (pose) or whether it actually clips
        # geometry (enabled toggle) invalidates the cap topology of
        # every *other* enabled section, since each of them was cut
        # against this section's previous half-space.
        if pose_changed or (old.enabled != new.enabled):
            self._schedule_cap_rebuild_for_other_sections(new.id)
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
        # Build (or rebuild) the manipulator on top of the ghost
        # plane so the user can grab a handle without first picking
        # a face / spinner. Hidden when ``preview_visible`` is off
        # via the panel's "OK" toggle.
        self._rebuild_section_gizmo(entry)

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
        # Keep the manipulator handles aligned with the ghost plane
        # whenever the spinner / Flip button moves the cut, so the
        # user can keep dragging from the panel and the gizmo
        # interchangeably.
        if entry.gizmo.translate_ais is not None:
            self._rebuild_section_gizmo(entry)

    def _remove_preview_ais(self, entry: _SectionEntry) -> None:
        # Manipulator handles share the same lifetime as the ghost
        # plane — drop them whenever the preview is being torn down
        # so we don't leak AIS objects on each rebuild.
        self._remove_section_gizmo(entry)
        if entry.preview_ais is None:
            return
        try:
            self._viewport.context.Remove(entry.preview_ais, False)
        except (TypeError, RuntimeError, AttributeError):
            pass
        entry.preview_ais = None

    # ------------------------------------------------------------------
    # Interactive translation gizmo
    # ------------------------------------------------------------------
    #
    # A single wireframe arrow along ±N through the plane centre.
    # Dragging slides the plane along its own normal, mutating
    # ``state.offset_mm`` exactly like the side-panel spinner does
    # — both readouts always agree mid-drag.
    #
    # We don't use OCCT's built-in ``AIS_Manipulator`` because it
    # translates an attached AIS via ``ctx.SetLocation`` (fine for
    # moving a part), whereas we need to mutate the *clip-plane
    # equation* every frame and keep the cut live without rebuilding
    # cap geometry. Cap fill is recomputed only on mouse release.
    #
    # Hit-testing is done in screen space (project the arrow segment
    # to pixels and compare cursor distance) so the gizmo's picking
    # is independent of the AIS selector pipeline used by the
    # measurement / selection mixins — a section drag must not
    # collide with whichever AIS mode is currently armed.

    def _plane_basis_world(
        self, state: SectionPlaneState,
    ) -> tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]:
        """Return the world-space gizmo frame ``(C, U, V, N)``.

        ``C`` is the effective plane origin (already includes
        ``offset_mm``); ``N`` is the post-flip unit normal; ``U`` and
        ``V`` are unit in-plane axes chosen deterministically so the
        gizmo doesn't spin under tiny pose changes. ``U`` is taken as
        ``N × ref`` where ``ref`` is whichever world axis is most
        perpendicular to ``N``, which keeps the frame stable across
        the singular zone (``N`` near ``±Z``).
        """
        c = self._effective_origin(state)
        n = self._effective_normal(state)
        # Pick the world reference axis least aligned with N — keeps
        # U well-defined when N is close to one of the world axes.
        ax, ay, az = abs(n[0]), abs(n[1]), abs(n[2])
        if az <= ax and az <= ay:
            ref = (0.0, 0.0, 1.0)
        elif ay <= ax:
            ref = (0.0, 1.0, 0.0)
        else:
            ref = (1.0, 0.0, 0.0)
        u = _v3_unit(_v3_cross(n, ref))
        v = _v3_unit(_v3_cross(n, u))
        return (
            (float(c[0]), float(c[1]), float(c[2])),
            u,
            v,
            (float(n[0]), float(n[1]), float(n[2])),
        )

    def _gizmo_size(self, entry: _SectionEntry) -> float:
        """Return arrow length sized to the scene bbox.

        Scales with the cached scene-bbox diagonal so the gizmo
        stays visible across two orders of magnitude of part sizes
        (small bracket → big assembly). Floor keeps the handle
        clickable on degenerate / empty scenes.
        """
        corners = entry.scene_bbox_corners
        if not corners:
            corners = self._scene_bbox_corners()
            entry.scene_bbox_corners = corners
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
            diag = 200.0
        # The arrow pokes ~6 % of the diagonal out each side of the
        # plane — enough to fall outside most cap profiles so it
        # remains pickable without obscuring the section.
        return max(20.0, diag * 0.12)

    def _build_translate_handle_shape(
        self,
        center: tuple[float, float, float],
        n_axis: tuple[float, float, float],
        u_axis: tuple[float, float, float],
        v_axis: tuple[float, float, float],
        length: float,
    ) -> Any | None:
        """Build a wire compound: single arrow along **-N** with V-shaped tip.

        ``+N`` is the kept-half-space direction (per OCCT's clip
        convention), so material is removed along ``-N`` — the
        direction the arrow points. For a face-derived section we set
        ``state.normal`` to the picked face's *inward* direction at
        commit time, which makes ``-N`` come out as the face's outward
        normal (the "surface normal direction" the user reads off the
        picked surface) *and* matches the clipping side that gets
        removed. Flip toggles both together so the invariant
        "arrow == removed-material direction == outward face normal
        when not flipped" holds for any pose.

        Wireframe-only edges keep the manipulator visually consistent
        with the ghost-plane preview; solid cones would force shaded
        display.
        """
        try:
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
            from OCC.Core.TopoDS import TopoDS_Compound
        except ImportError:
            return None
        # Shaft from the plane (``center``) to ``p_tip`` along ``-N``.
        p_tail = center
        p_tip = _v3_sub(center, _v3_scale(n_axis, length))
        tip_back = 0.30 * length
        tip_side_u = 0.10 * length
        tip_side_v = 0.07 * length
        # Tip wings sit a bit *back from* the tip (toward ``+N``, i.e.
        # back toward the plane) and are offset along U / V so the
        # head reads from any viewpoint.
        p_back_u_p = _v3_add(
            _v3_add(p_tip, _v3_scale(u_axis, tip_side_u)),
            _v3_scale(n_axis, tip_back),
        )
        p_back_u_m = _v3_add(
            _v3_sub(p_tip, _v3_scale(u_axis, tip_side_u)),
            _v3_scale(n_axis, tip_back),
        )
        p_back_v_p = _v3_add(
            _v3_add(p_tip, _v3_scale(v_axis, tip_side_v)),
            _v3_scale(n_axis, tip_back),
        )
        p_back_v_m = _v3_add(
            _v3_sub(p_tip, _v3_scale(v_axis, tip_side_v)),
            _v3_scale(n_axis, tip_back),
        )

        comp = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(comp)

        def _add_segment(a: tuple[float, float, float], b: tuple[float, float, float]) -> None:
            try:
                edge = BRepBuilderAPI_MakeEdge(
                    gp_Pnt(*a), gp_Pnt(*b),
                ).Edge()
                builder.Add(comp, edge)
            except (RuntimeError, TypeError):
                log.debug("translate handle edge build failed", exc_info=True)

        _add_segment(p_tail, p_tip)
        _add_segment(p_tip, p_back_u_p)
        _add_segment(p_tip, p_back_u_m)
        _add_segment(p_tip, p_back_v_p)
        _add_segment(p_tip, p_back_v_m)
        return comp

    def _display_handle_ais(
        self,
        shape: Any,
        rgba: tuple[float, float, float, float],
        line_px: float = 3.0,
    ) -> AIS_Shape | None:
        """Wrap *shape* in an AIS_Shape and display it as thick wireframe.

        Handles are wireframe-only and explicitly deactivated for
        AIS picking — the gizmo runs its own screen-space hit-test
        so the shapes must not steal hover / selection.
        """
        if shape is None:
            return None
        ctx = self._viewport.context
        ais = AIS_Shape(shape)
        try:
            ais.SetDisplayMode(AIS_WireFrame)
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            ais.SetColor(_rgba_to_quantity(rgba))
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            ais.SetWidth(float(line_px))
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            ctx.Display(ais, AIS_WireFrame, 0, False)
        except (TypeError, RuntimeError, AttributeError):
            log.debug("gizmo handle Display failed", exc_info=True)
            return None
        try:
            ctx.Deactivate(ais)
        except (TypeError, RuntimeError, AttributeError):
            pass
        # ``ZLayerId_Topmost`` renders on top *and* skips view-level
        # clip planes — without that, half of each handle (the part
        # on the discarded side of the cut) would itself be clipped
        # away by the very section it controls. Falls back to the
        # plain "top" layer on OCCT builds that don't expose Topmost.
        try:
            from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Topmost
            ctx.SetZLayer(ais, Graphic3d_ZLayerId_Topmost)
        except (ImportError, TypeError, RuntimeError, AttributeError):
            try:
                from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Top
                ctx.SetZLayer(ais, Graphic3d_ZLayerId_Top)
            except (ImportError, TypeError, RuntimeError, AttributeError):
                pass
        return ais

    def _rebuild_section_gizmo(self, entry: _SectionEntry) -> None:
        """Rebuild the translation handle for *entry*.

        Called from :meth:`_rebuild_preview_ais` so the gizmo only
        exists when the user has the ghost-plane visible. Hidden
        sections (``preview_visible=False``, the panel's "OK"
        button) keep clipping + cap but no manipulator.
        """
        self._remove_section_gizmo(entry)
        state = entry.state
        if not (state.enabled and state.preview_visible):
            return
        if _SKIP_PREVIEW:
            return
        center, u, v, n = self._plane_basis_world(state)
        arrow_len = self._gizmo_size(entry)
        gz = entry.gizmo
        gz.center_world = center
        gz.u_axis_world = u
        gz.v_axis_world = v
        gz.n_axis_world = n
        gz.arrow_len = arrow_len

        translate_shape = self._build_translate_handle_shape(
            center, n, u, v, arrow_len,
        )
        gz.translate_ais = self._display_handle_ais(
            translate_shape, _GIZMO_TRANSLATE_RGBA, line_px=3.0,
        )

    def _remove_section_gizmo(self, entry: _SectionEntry) -> None:
        ctx = self._viewport.context
        gz = entry.gizmo
        ais = gz.translate_ais
        if ais is not None:
            try:
                ctx.Remove(ais, False)
            except (TypeError, RuntimeError, AttributeError):
                pass
            gz.translate_ais = None

    def _set_section_gizmo_visible(
        self, entry: _SectionEntry, visible: bool,
    ) -> None:
        ais = entry.gizmo.translate_ais
        if ais is None:
            return
        try:
            ais.SetVisible(bool(visible))
        except (AttributeError, TypeError, RuntimeError):
            pass

    # ------------------------------------------------------------------
    # Hit-test + drag (called from OccViewport mouse handlers)
    # ------------------------------------------------------------------

    def section_gizmo_hit_test(
        self, px: int, py: int,
    ) -> UUID | None:
        """Return the section id of the translation handle under the cursor.

        Returns ``None`` when no handle is within
        :data:`_GIZMO_HIT_TOLERANCE_PX` of the cursor; the viewport
        can then fall back to its normal orbit / pick behaviour.

        Only sections that are *both* enabled and preview-visible
        participate — a hidden gizmo must not steal mouse events.
        """
        planes = self._ensure_section_planes()
        if not planes:
            return None
        view = self._viewport.view
        best: tuple[float, UUID] | None = None
        fpx, fpy = float(px), float(py)
        for sid, entry in planes.items():
            state = entry.state
            if not (state.enabled and state.preview_visible):
                continue
            gz = entry.gizmo
            if gz.translate_ais is None:
                continue

            center = gz.center_world
            n = gz.n_axis_world
            length = gz.arrow_len
            try:
                # Single arrow shaft from ``center`` along ``-N`` —
                # mirrors the geometry built in
                # :meth:`_build_translate_handle_shape`.
                p_tip = _v3_sub(center, _v3_scale(n, length))
                sx, sy = view.Convert(float(center[0]), float(center[1]), float(center[2]))
                ex, ey = view.Convert(float(p_tip[0]), float(p_tip[1]), float(p_tip[2]))
                d_translate = _segment_distance_px(
                    fpx, fpy, float(sx), float(sy), float(ex), float(ey),
                )
            except (AttributeError, TypeError, RuntimeError, ValueError):
                continue
            if d_translate < _GIZMO_HIT_TOLERANCE_PX:
                if best is None or d_translate < best[0]:
                    best = (d_translate, sid)
        if best is None:
            return None
        return best[1]

    def section_gizmo_active(self) -> bool:
        """True while a gizmo drag is in progress.

        ``OccViewport`` queries this to know whether a
        ``mouseMoveEvent`` should be routed to the gizmo or fall
        through to camera orbit.
        """
        return getattr(self, "_section_drag", None) is not None

    def section_gizmo_press(self, px: int, py: int) -> bool:
        """Begin a translation drag if the cursor is on the handle.

        We do *not* re-anchor: the drag mutates ``state.offset_mm``
        only, leaving ``state.origin`` and ``state.normal`` fixed at
        whatever reference surface produced the section. That way
        the offset spinner in the side panel always reads "signed
        perpendicular distance from the reference plane" — both
        when typed and when dragged with the gizmo.
        """
        sid = self.section_gizmo_hit_test(px, py)
        if sid is None:
            return False
        entry = self._ensure_section_planes().get(sid)
        if entry is None:
            return False
        ray = self.screen_ray_world(int(px), int(py))
        if ray is None:
            return False
        ray_o, ray_d = ray
        # Drag axis = reference normal (unflipped). offset_mm
        # already slides along the reference normal in
        # :meth:`_effective_origin`, so deltas in ``t`` map directly
        # to deltas in ``offset_mm``.
        n_ref = _normalize_vec3(entry.state.normal)
        pivot = self._effective_origin(entry.state)
        t = _closest_param_on_axis_to_ray(pivot, n_ref, ray_o, ray_d)
        if t is None:
            return False
        self._section_drag = _SectionDrag(
            sid=sid,
            pivot_world=pivot,
            n_world=n_ref,
            press_t=float(t),
            press_offset_mm=float(entry.state.offset_mm),
        )
        # The cap reflects the *previous* plane position; leaving it
        # on screen during the drag makes the user think the section
        # hasn't moved. Drop the cap (and any debug edges) right away
        # — :meth:`section_gizmo_release` rebuilds them at the new
        # plane on mouse-up.
        self._remove_cap_ais(entry)
        self._remove_debug_edges_ais(entry)
        # Cancel any debounced rebuild that might fire mid-drag; the
        # release handler will issue a fresh one.
        pending = getattr(self, "_cap_rebuild_pending", None)
        if pending is not None:
            pending.discard(sid)
        self._redraw_view()
        return True

    def section_gizmo_drag(self, px: int, py: int) -> None:
        """Update ``state.offset_mm`` from the cursor position.

        Only the fast pose pipeline runs here: clip-plane equation,
        ghost-plane refresh, and gizmo handle reposition. The
        expensive cap-fill rebuild is deferred to
        :meth:`section_gizmo_release` so dragging stays smooth even
        on big assemblies.
        """
        drag = getattr(self, "_section_drag", None)
        if drag is None:
            return
        entry = self._ensure_section_planes().get(drag.sid)
        if entry is None:
            self._section_drag = None
            return
        ray = self.screen_ray_world(int(px), int(py))
        if ray is None:
            return
        ray_o, ray_d = ray
        t = _closest_param_on_axis_to_ray(
            drag.pivot_world, drag.n_world, ray_o, ray_d,
        )
        if t is None:
            return
        new_offset = drag.press_offset_mm + (float(t) - drag.press_t)
        entry.state = entry.state.model_copy(
            update={"offset_mm": float(new_offset)},
        )
        self._apply_state_to_clip(entry)
        self._refresh_preview_pose(entry)
        # Reposition the handle so the gizmo follows the cut in
        # real time. Re-derive U/V from the (unchanged) normal so
        # the visual stays canonical on Flip toggles.
        self._rebuild_section_gizmo(entry)
        self._redraw_view()

    def section_gizmo_release(self, px: int, py: int) -> None:
        """End drag: recompute cap fill against the final plane.

        We trigger an *immediate* rebuild (skipping the offset-
        spinner debounce) because the user just let go: there's no
        further input expected and they'd notice a 150 ms cap-fill
        lag more than they noticed the smooth-drag savings while
        moving the mouse.
        """
        drag = getattr(self, "_section_drag", None)
        if drag is None:
            return
        self._section_drag = None
        # Run a final pose update so the release click position is
        # reflected even if the move events stopped a frame early.
        entry = self._ensure_section_planes().get(drag.sid)
        if entry is None:
            return
        if entry.state.cap_on and entry.state.enabled:
            # Cancel any pending debounced rebuild for this section
            # so we don't end up rebuilding twice.
            pending = getattr(self, "_cap_rebuild_pending", None)
            if pending is not None:
                pending.discard(drag.sid)
            self._rebuild_cap_ais_for_section(entry)
        # Other sections' caps were trimmed against this section's
        # *previous* plane while the gizmo was being dragged; without
        # rebuilding them their BRep topology stays stale (a cap edge
        # along the old cut position lingers on screen).
        self._schedule_cap_rebuild_for_other_sections(drag.sid)
        self._redraw_view()

    def section_gizmo_cancel(self) -> None:
        """Abort an in-flight drag without rebuilding the cap.

        Called by ``OccViewport`` if the widget loses focus or the
        Escape key is pressed mid-drag — the partial state mutations
        already happened so there's nothing to undo, but we don't
        want to charge the user a full cap rebuild for a discarded
        edit. They can move the gizmo again to commit.
        """
        self._section_drag = None

    # ------------------------------------------------------------------
    # Cross-section cap AIS (user-drawn fill for the cut surface)
    # ------------------------------------------------------------------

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

    def _compute_part_nudge(
        self,
        cap_compound: Any,
        cap_offset_eps: float,
        scene_diag: float,
    ) -> float:
        """Per-part anti-clipping nudge magnitude (in cap_compound's frame).

        Returns a *very small* perpendicular offset (clamped at
        ``part_diag * 1e-5`` — 0.001 % of the part). Z-fight
        prevention against coplanar body geometry is now handled by
        GPU polygon offset on the cap AIS itself (see
        :meth:`_display_cap_local`), so the only remaining job of
        this nudge is to keep the cap a hair off the GPU clip plane:
        the per-object clip cuts at ``n · (p - origin) = 0`` and a
        cap whose vertices sit *exactly* on that boundary is in a
        floating-point coin-flip about whether each fragment lives
        on the kept side or gets eaten.

        Earlier iterations of this method scaled the nudge by
        ``scene_diag / part_diag`` (capped at 50×) so concentric
        coplanar caps (a bolt cap inside a plate cap) got a
        deterministic depth ordering. With polygon offset doing
        that job at the GPU level we can drop the boost entirely —
        and indeed *must* drop it, because the resulting half-mm
        offset on a 20 mm bushing in a 1 m assembly was clearly
        visible at typical zoom (the "caps end up in slightly wrong
        place" symptom). The remaining ``part_diag * 1e-5`` clamp
        keeps the nudge at sub-pixel scale on every reasonable zoom
        level.

        Cap is in identity-frame here, so bbox is taken in identity-
        frame — magnitude is invariant of instance placement.
        """
        try:
            from OCC.Core.Bnd import Bnd_Box as _BB
            from OCC.Core.BRepBndLib import brepbndlib as _bblib
        except ImportError:
            return cap_offset_eps
        try:
            part_bb = _BB()
            _bblib.Add(cap_compound, part_bb, True)
            if part_bb.IsVoid():
                return cap_offset_eps
            pxmn, pymn, pzmn, pxmx, pymx, pzmx = part_bb.Get()
            part_diag = (
                (pxmx - pxmn) ** 2
                + (pymx - pymn) ** 2
                + (pzmx - pzmn) ** 2
            ) ** 0.5
            if part_diag <= 1e-9:
                return cap_offset_eps
            max_visible = part_diag * 1e-5
            return max(cap_offset_eps, min(cap_offset_eps, max_visible))
        except (AttributeError, RuntimeError, TypeError):
            return cap_offset_eps

    @staticmethod
    def _combine_world_loc_with_nudge(
        world_loc: Any | None,
        n: tuple[float, float, float],
        nudge_mag: float,
    ) -> Any | None:
        """Combine ``world_loc`` (T → world) with a nudge along world *n*.

        Returns the ``TopLoc_Location`` to feed to ``ctx.SetLocation``
        on a cap/hatch ``AIS_Shape`` whose underlying compound lives
        in T-frame. The nudge is applied *in world space* (after
        ``world_loc`` has already brought the geometry into the world
        frame) so the cap clears the GPU clip plane regardless of how
        the part is rotated.
        """
        try:
            from OCC.Core.TopLoc import TopLoc_Location
        except ImportError:
            return world_loc
        try:
            nudge_trsf = gp_Trsf()
            nudge_trsf.SetTranslation(gp_Vec(
                n[0] * nudge_mag, n[1] * nudge_mag, n[2] * nudge_mag,
            ))
        except (AttributeError, TypeError, RuntimeError):
            return world_loc
        if world_loc is None:
            return TopLoc_Location(nudge_trsf)
        try:
            combined = nudge_trsf.Multiplied(world_loc.Transformation())
            return TopLoc_Location(combined)
        except (AttributeError, TypeError, RuntimeError):
            return world_loc

    def _display_cap_local(
        self,
        cap_local: Any,
        world_loc: Any | None,
        cap_color_q: Quantity_Color,
        n: tuple[float, float, float],
        cap_offset_eps: float,
        scene_diag: float,
        other_clips: list[Graphic3d_ClipPlane],
    ) -> AIS_Shape | None:
        """Wrap a T-frame cap compound in an ``AIS_Shape`` and display.

        The compound lives in the part's identity (T) frame so it
        can be cached and reused across instances; we set the AIS
        location to ``world_loc * nudge`` which both places the
        cap in world coords and pushes it ε into the kept half-
        space (so the GPU clip plane doesn't eat its fragments).
        """
        ctx = self._viewport.context
        cap_ais = AIS_Shape(cap_local)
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
        nudge_mag = self._compute_part_nudge(
            cap_local, cap_offset_eps, scene_diag,
        )
        combined = self._combine_world_loc_with_nudge(
            world_loc, n, nudge_mag,
        )
        if combined is not None:
            try:
                ctx.SetLocation(cap_ais, combined)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("cap: SetLocation(combined) failed", exc_info=True)
        try:
            drawer = cap_ais.Attributes()
            drawer.SetFaceBoundaryDraw(False)
        except (AttributeError, TypeError, RuntimeError):
            pass
        # No GPU polygon offset on the cap. We tried ``Aspect_POM_Fill
        # -1/-1`` to win against coplanar body geometry but it had a
        # nasty side-effect: the cap then sat *in front* of the hatch
        # on the same plane (Aspect_POM_Line is broken for AIS_Shape
        # wireframes in this OCCT build, so the hatch can't match the
        # offset on the line side). We rely instead on the tiny per-
        # part 3D nudge applied via ``world_loc * nudge`` — at
        # ``part_diag * 1e-5`` (0.001 % of the part) it's well below
        # any visible scale, but enough to keep the cap a hair off
        # the GPU clip plane and to give it deterministic ordering
        # against body fragments at the boundary. Hatch uses the
        # *same* nudge so it stays exactly coplanar with the cap;
        # OCCT's default ``GL_LEQUAL`` depth test then lets the
        # later-drawn hatch (on the ``Top`` Z-layer) win the
        # coplanar overdraw, while bodies in front of the cut plane
        # still correctly occlude both.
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

    def _display_debug_edges_local(
        self,
        edges_local: Any,
        world_loc: Any | None,
        edge_color_q: Quantity_Color,
        n: tuple[float, float, float],
        cap_offset_eps: float,
        other_clips: list[Graphic3d_ClipPlane],
    ) -> AIS_Shape | None:
        """Display the raw T-frame section edges (red wireframe).

        Diagnostic overlay: the edges produced by
        ``BRepAlgoAPI_Section`` *before* the cap-build step. Toggled
        on by ``ROBOTICS_OLP_SECTION_DEBUG=1``. The edges live in
        the part's identity frame (cached alongside the cap), so
        we set the AIS location to ``world_loc * nudge`` to bring
        them into world coords.
        """
        ctx = self._viewport.context
        ais = AIS_Shape(edges_local)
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
        combined = self._combine_world_loc_with_nudge(
            world_loc, n, cap_offset_eps,
        )
        if combined is not None:
            try:
                ctx.SetLocation(ais, combined)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("debug edges: SetLocation failed", exc_info=True)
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
        # Frame-independent: caller is expected to feed *shape* and
        # *pln_world* in the same coordinate system. The new pipeline
        # (see :meth:`_rebuild_cap_ais_for_section`) calls this with
        # the part's identity-frame shape and the section plane
        # transformed into that frame so identical TShapes can share
        # cached cap geometry. The previous in-function ``Moved(loc)``
        # step has been hoisted to the caller.
        if loc is not None:
            try:
                if not loc.IsIdentity():
                    shape = shape.Moved(loc)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("cap: shape.Moved(loc) failed", exc_info=True)

        if not self._plane_crosses_shape_bbox(shape, pln_world):
            if stats is not None:
                stats["skipped"] = stats.get("skipped", 0) + 1
            return None, None

        if _DEBUG_SECTION_EDGES:
            edges_compound = self._section_edges_compound(shape, pln_world)
        else:
            edges_compound = None

        cap_compound = self._cap_via_common(shape, pln_world)
        if cap_compound is not None:
            return cap_compound, edges_compound

        if stats is not None:
            stats["common_failed"] = stats.get("common_failed", 0) + 1

        if edges_compound is None:
            edges_compound = self._section_edges_compound(shape, pln_world)
        if edges_compound is None:
            if stats is not None:
                stats["no_edges"] = stats.get("no_edges", 0) + 1
            return None, None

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

    # ------------------------------------------------------------------
    # Local-frame helpers + per-TShape cap/hatch cache
    # ------------------------------------------------------------------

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

    def _clip_cap_by_other_planes_local(
        self, cap_local: Any, others_local: tuple[gp_Pln, ...],
    ) -> Any | None:
        """Trim *cap_local* topology against every other section's kept half-space.

        Each ``gp_Pln`` in *others_local* defines a half-space we keep
        on the *axis-direction* side (matching the convention of
        :meth:`_effective_pln`). For each plane we

        1. build a finite tool face on the plane, sized to span the
           current cap's bounding box so the splitter actually cuts
           across,
        2. run ``BRepAlgoAPI_Splitter(cap, [tool_face])`` to split
           the cap along the line where this plane intersects the
           cap plane (real BRep edges that picks and measurements
           can then snap to),
        3. keep only fragments whose face centroid lies on the
           kept side of the plane (signed distance ≥ -ε along the
           plane's axis direction).

        Splitter + centroid classify is preferred to
        ``Common(cap, MakeHalfSpace(...).Solid())`` because the
        face-vs-solid Boolean is dimension-mixed and silently
        fails on some OCCT builds — the resulting cap simply
        comes back empty even when the planes clearly cross.

        Returns ``None`` if every fragment is on a removed side
        (cap entirely outside the kept volume) and the original
        ``cap_local`` if there's nothing to clip against.
        """
        if cap_local is None or not others_local:
            return cap_local
        try:
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Splitter
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
            from OCC.Core.BRepBndLib import brepbndlib
            from OCC.Core.BRepGProp import brepgprop
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.GProp import GProp_GProps
            from OCC.Core.TopAbs import TopAbs_FACE
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopoDS import TopoDS_Compound, topods
            from OCC.Core.TopTools import TopTools_ListOfShape
        except ImportError:
            log.debug(
                "cap: multi-section split imports unavailable",
                exc_info=True,
            )
            return cap_local
        try:
            from OCC.Core.gp import gp_Pln as _GpPln, gp_Pnt as _GpPnt
        except ImportError:
            _GpPln = None
            _GpPnt = None
        current = cap_local
        for pln in others_local:
            try:
                axis = pln.Axis()
                kept_dir = axis.Direction()
                origin = axis.Location()
                nx, ny, nz = kept_dir.X(), kept_dir.Y(), kept_dir.Z()
                ox, oy, oz = origin.X(), origin.Y(), origin.Z()
                bb = Bnd_Box()
                try:
                    brepbndlib.Add(current, bb, True)
                except (RuntimeError, TypeError, AttributeError):
                    pass
                if bb.IsVoid():
                    continue
                xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
                bb_diag = (
                    (xmax - xmin) ** 2
                    + (ymax - ymin) ** 2
                    + (zmax - zmin) ** 2
                ) ** 0.5
                # The plane's origin (in T-frame) can sit far from the
                # cap — for an instance placed metres away from the
                # assembly origin, ``world_loc.Inverted()`` puts the
                # plane origin metres from the cap's local frame. A
                # tool face sized only by ``bb_diag`` would never reach
                # the cap and the Splitter would silently no-op. We
                # build the tool *centred on the cap's bbox centre,
                # projected onto the plane*, so ``±bb_diag * 1.5`` in
                # UV is always enough to span the whole cap.
                cx0 = (xmin + xmax) * 0.5
                cy0 = (ymin + ymax) * 0.5
                cz0 = (zmin + zmax) * 0.5
                signed_center = (
                    (cx0 - ox) * nx + (cy0 - oy) * ny + (cz0 - oz) * nz
                )
                px = cx0 - signed_center * nx
                py = cy0 - signed_center * ny
                pz = cz0 - signed_center * nz
                if _GpPln is not None and _GpPnt is not None:
                    try:
                        tool_pln = _GpPln(_GpPnt(px, py, pz), kept_dir)
                    except (RuntimeError, TypeError, AttributeError):
                        tool_pln = pln
                else:
                    tool_pln = pln
                half = max(1.0, bb_diag * 1.5)
                tool_face = BRepBuilderAPI_MakeFace(
                    tool_pln, -half, +half, -half, +half,
                ).Face()
                sp = BRepAlgoAPI_Splitter()
                args = TopTools_ListOfShape()
                args.Append(current)
                sp.SetArguments(args)
                tools = TopTools_ListOfShape()
                tools.Append(tool_face)
                sp.SetTools(tools)
                sp.Build()
                if not sp.IsDone():
                    log.debug("cap: Splitter IsDone=False")
                    continue
                split_shape = sp.Shape()
                if split_shape is None:
                    continue
                # Centroid-classify each face fragment. Tolerance
                # scales with cap size: at large extents float precision
                # drift is on the order of ``bb_diag * 1e-7`` and tiny
                # graze fragments can land on the wrong side by tens of
                # microns; ``bb_diag * 1e-5`` (≈ 1 µm on a 100 mm cap,
                # 10 µm on a 1 m cap) is comfortably below any visible
                # error yet wide enough to keep grazing fragments.
                cls_tol = max(1e-6, bb_diag * 1e-5)
                builder = BRep_Builder()
                kept_compound = TopoDS_Compound()
                builder.MakeCompound(kept_compound)
                kept_count = 0
                exp = TopExp_Explorer(split_shape, TopAbs_FACE)
                while exp.More():
                    try:
                        f = topods.Face(exp.Current())
                        props = GProp_GProps()
                        brepgprop.SurfaceProperties(f, props)
                        c = props.CentreOfMass()
                        signed = (
                            (c.X() - ox) * nx
                            + (c.Y() - oy) * ny
                            + (c.Z() - oz) * nz
                        )
                        if signed >= -cls_tol:
                            builder.Add(kept_compound, f)
                            kept_count += 1
                    except (RuntimeError, TypeError, AttributeError):
                        log.debug(
                            "cap: split-fragment classify failed",
                            exc_info=True,
                        )
                    exp.Next()
                if kept_count == 0:
                    # Either the cap is genuinely entirely on the cut
                    # side of this plane, or classification failed for
                    # every fragment. We can't tell the two apart from
                    # here, so we keep the un-trimmed cap and let the
                    # AIS-level GPU clip plane (attached in
                    # :meth:`_display_cap_local`) take care of the
                    # visual trim. Worst case: a cap that should be
                    # entirely invisible stays measurable but is
                    # visually clipped — strictly better than a
                    # missing cap face on the kept side.
                    log.debug(
                        "cap: split rejected all fragments — falling "
                        "back to GPU-clipped cap",
                    )
                    continue
                current = kept_compound
            except (TypeError, RuntimeError, AttributeError) as exc:
                log.debug("cap: split-by-other-plane failed", exc_info=exc)
                continue
        return current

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
        rest sit idle. We dedupe via the per-TShape cache before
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
        max_workers = max(1, min(8, cpu, len(misses)))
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

    def _build_hatch_compound(
        self,
        cap_local: Any,
        pln: gp_Pln,
        palette_index: int,
        scene_diag: float,
    ) -> Any | None:
        """Hatch geometry as a compound of 3D edges (no display).

        Replaces the previous sample-grid + bisection sweep with an
        analytic line-vs-edge intersection in 2D plane-UV. For each
        face of *cap_local* we walk every edge of every wire (outer
        + holes), discretize each edge's 2D pcurve into a polyline
        in plane UV, then for each parallel hatch line *L_k*
        intersect each polyline segment with *L_k*. The intersections
        for one line, sorted along the line, alternate IN/OUT — emit
        the segments between consecutive (even, odd) crossings.

        Cost is ``O(n_lines × Σ_edges polyline_segs)`` instead of the
        old ``O(n_lines × n_samples × n_faces)``. For a typical
        bracket cap (~30 edges, 50 lines, ~4 polyline segs / arc) the
        new path runs 5–10× faster than the sample sweep, with no
        quantization noise — every endpoint sits exactly on the
        analytic edge intersection.

        Returns the compound of hatch edges, or ``None`` when
        hatching is disabled / palette index is missing / the cap
        has no usable faces.

        The result is a *T-frame* compound: same coordinate system
        as *cap_local*, so it gets the same ``world_loc`` applied at
        display time and the same per-TShape cache slot.
        """
        if not _CAP_HATCH_ENABLED or palette_index < 0:
            return None
        try:
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
            from OCC.Core.BRepBndLib import brepbndlib
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.gp import gp_Pnt
            from OCC.Core.GCPnts import GCPnts_QuasiUniformDeflection
            from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopoDS import TopoDS_Compound, topods
        except ImportError:
            log.debug("cap: hatch imports failed", exc_info=True)
            return None
        import math as _math

        # Hatch direction: 45°/135° (palette_index % 2) — see the
        # detailed angle rationale on the previous sweep version.
        angle_rad = _math.radians(45.0 + 90.0 * (palette_index % 2))
        ca = _math.cos(angle_rad)
        sa = _math.sin(angle_rad)
        # In plane UV: lines run along (hu, hv); spacing along (pu, pv).
        hu, hv = ca, sa
        pu, pv = -sa, ca

        ax3 = pln.Position()
        o = ax3.Location()
        xd = ax3.XDirection()
        yd = ax3.YDirection()
        ox, oy, oz = o.X(), o.Y(), o.Z()
        xdx, xdy, xdz = xd.X(), xd.Y(), xd.Z()
        ydx, ydy, ydz = yd.X(), yd.Y(), yd.Z()

        # Cap bbox → tight (perp, hatch) extent for this overlay.
        bb = Bnd_Box()
        try:
            brepbndlib.Add(cap_local, bb, True)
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
                    dx = cx - ox
                    dy = cy - oy
                    dz = cz - oz
                    u = dx * xdx + dy * xdy + dz * xdz
                    v = dx * ydx + dy * ydy + dz * ydz
                    perp_vals.append(u * pu + v * pv)
                    hatch_vals.append(u * hu + v * hv)
        perp_min, perp_max = min(perp_vals), max(perp_vals)
        hatch_min, hatch_max = min(hatch_vals), max(hatch_vals)
        perp_span = perp_max - perp_min
        hatch_span = hatch_max - hatch_min
        if perp_span <= 1e-9 or hatch_span <= 1e-9:
            return None

        spacing = max(scene_diag * 0.008, perp_span / 60.0)
        if spacing <= 0:
            return None
        n_lines = int(_math.ceil(perp_span / spacing)) + 1

        # Polyline deflection for curved pcurves — fraction of the
        # hatch spacing so curve sampling is finer than what's
        # visible between adjacent hatch lines. Straight pcurves
        # produce a 2-point polyline regardless.
        deflection = max(spacing * 0.05, scene_diag * 1e-5)

        builder = BRep_Builder()
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)
        seg_count = 0

        # Walk every (face, wire, edge) and collect 2D polylines.
        # We bin each polyline segment's perp range into hatch-line
        # indices, then per (line, face) compute the analytic
        # intersection with each binned segment. Per-face binning
        # keeps the inner loop tight even for caps with many
        # hole-edges (bolt patterns produce dozens of small
        # circular holes per face).
        try:
            face_exp = TopExp_Explorer(cap_local, TopAbs_FACE)
            while face_exp.More():
                try:
                    face = topods.Face(face_exp.Current())
                except (RuntimeError, TypeError, AttributeError):
                    face_exp.Next()
                    continue
                # Per-face: list of (k_lo, k_hi, [(u0, v0, u1, v1), ...])
                # where the segment list is binned by hatch-line
                # index later.
                # We just collect raw segments here.
                segs: list[tuple[float, float, float, float]] = []
                edge_exp = TopExp_Explorer(face, TopAbs_EDGE)
                while edge_exp.More():
                    try:
                        edge = topods.Edge(edge_exp.Current())
                    except (RuntimeError, TypeError, AttributeError):
                        edge_exp.Next()
                        continue
                    # Sample the edge's 3D curve and project each
                    # point to plane UV. Cap-face edges lie *on*
                    # the cut plane (the cap face's underlying
                    # surface IS *pln*) so the projection is
                    # exact for analytic edges and accurate to
                    # ``deflection`` for sampled bsplines.
                    try:
                        adaptor = BRepAdaptor_Curve(edge)
                    except (RuntimeError, TypeError, AttributeError):
                        edge_exp.Next()
                        continue
                    try:
                        sampler = GCPnts_QuasiUniformDeflection(
                            adaptor, deflection,
                        )
                        if not sampler.IsDone():
                            edge_exp.Next()
                            continue
                        n_pts = sampler.NbPoints()
                    except (RuntimeError, TypeError, AttributeError):
                        edge_exp.Next()
                        continue
                    if n_pts < 2:
                        edge_exp.Next()
                        continue
                    prev_u = prev_v = 0.0
                    have_prev = False
                    for i in range(1, n_pts + 1):
                        try:
                            pt = sampler.Value(i)
                            dx = pt.X() - ox
                            dy = pt.Y() - oy
                            dz = pt.Z() - oz
                            u = dx * xdx + dy * xdy + dz * xdz
                            v = dx * ydx + dy * ydy + dz * ydz
                        except (RuntimeError, TypeError, AttributeError):
                            have_prev = False
                            continue
                        if have_prev:
                            segs.append((prev_u, prev_v, u, v))
                        prev_u, prev_v = u, v
                        have_prev = True
                    edge_exp.Next()

                if not segs:
                    face_exp.Next()
                    continue

                # Bin each segment by hatch-line index range.
                # Segment perp range → indices [k_lo, k_hi].
                # ``bins[k]`` lists segments to test against line k.
                bins: dict[int, list[tuple[float, float, float, float]]] = {}
                for (u0, v0, u1, v1) in segs:
                    p0 = u0 * pu + v0 * pv
                    p1 = u1 * pu + v1 * pv
                    seg_perp_min, seg_perp_max = (
                        (p0, p1) if p0 <= p1 else (p1, p0)
                    )
                    k_lo = max(
                        0, int(_math.floor(
                            (seg_perp_min - perp_min) / spacing,
                        )),
                    )
                    k_hi = min(
                        n_lines - 1, int(_math.ceil(
                            (seg_perp_max - perp_min) / spacing,
                        )),
                    )
                    seg_tuple = (u0, v0, u1, v1)
                    for k in range(k_lo, k_hi + 1):
                        bins.setdefault(k, []).append(seg_tuple)

                # Analytic intersection per (line, segment).
                # For each hatch line k, accumulate hatch parameters
                # of crossings, sort, and emit even/odd pairs.
                crossing_eps = max(1e-9, scene_diag * 1e-12)
                for k, seg_list in bins.items():
                    perp_off = perp_min + k * spacing
                    crossings: list[float] = []
                    for (u0, v0, u1, v1) in seg_list:
                        # Project segment endpoints to (perp, hatch).
                        a_p = u0 * pu + v0 * pv
                        a_h = u0 * hu + v0 * hv
                        b_p = u1 * pu + v1 * pv
                        b_h = u1 * hu + v1 * hv
                        dp = b_p - a_p
                        # Skip segments with no perp variation
                        # (parallel to hatch line) — they
                        # contribute either 0 or "infinite"
                        # crossings; fortunately the boundary
                        # walk picks them up via the adjoining
                        # segments either side.
                        if abs(dp) < crossing_eps:
                            continue
                        # Linear interpolation: at what α ∈ [0,1]
                        # does perp(α) = perp_off?
                        alpha = (perp_off - a_p) / dp
                        # Strict-open test on one side, closed on
                        # the other so a crossing landing exactly
                        # on a vertex doesn't double-count when
                        # the same vertex is shared by two
                        # adjoining segments.
                        if alpha < 0.0 or alpha >= 1.0:
                            continue
                        crossings.append(a_h + alpha * (b_h - a_h))
                    if len(crossings) < 2:
                        continue
                    crossings.sort()
                    # Emit even-odd pairs as IN segments.
                    i = 0
                    while i + 1 < len(crossings):
                        t0 = crossings[i]
                        t1 = crossings[i + 1]
                        if t1 - t0 > crossing_eps:
                            try:
                                u0p = perp_off * pu + t0 * hu
                                v0p = perp_off * pv + t0 * hv
                                u1p = perp_off * pu + t1 * hu
                                v1p = perp_off * pv + t1 * hv
                                p_a = gp_Pnt(
                                    ox + u0p * xdx + v0p * ydx,
                                    oy + u0p * xdy + v0p * ydy,
                                    oz + u0p * xdz + v0p * ydz,
                                )
                                p_b = gp_Pnt(
                                    ox + u1p * xdx + v1p * ydx,
                                    oy + u1p * xdy + v1p * ydy,
                                    oz + u1p * xdz + v1p * ydz,
                                )
                                edge3d = BRepBuilderAPI_MakeEdge(
                                    p_a, p_b,
                                ).Edge()
                                builder.Add(compound, edge3d)
                                seg_count += 1
                            except (RuntimeError, TypeError, AttributeError):
                                pass
                        i += 2
                face_exp.Next()
        except (RuntimeError, TypeError, AttributeError):
            log.debug("cap: hatch edge-walk raised", exc_info=True)
            return None

        log.debug(
            "cap: hatch (edge-based) built %d edges, n_lines=%d",
            seg_count, n_lines,
        )
        if seg_count == 0:
            return None
        return compound

    def _display_hatch_local(
        self,
        hatch_local: Any,
        world_loc: Any | None,
        cap_local: Any,
        n: tuple[float, float, float],
        cap_offset_eps: float,
        scene_diag: float,
        other_clips: list[Graphic3d_ClipPlane],
    ) -> AIS_Shape | None:
        """Display a T-frame hatch compound as a wireframe overlay.

        The compound holds free 3D edges in the part's identity
        frame (computed by :meth:`_build_hatch_compound`). We wrap
        it in an ``AIS_Shape``, set a thin black line aspect, send
        it to ``Graphic3d_ZLayerId_Top`` so it always wins draw
        order against the coplanar cap fill, and place it via
        ``ctx.SetLocation(world_loc * nudge)``. Same nudge magnitude
        as the cap so the two stay coplanar in 3D — the deterministic
        depth ordering comes from the Z-layer override, not from
        geometric displacement (a smaller nudge would put the hatch
        *behind* the cap on small parts and produce a broken-dash
        artefact).
        """
        ctx = self._viewport.context
        hatch_ais = AIS_Shape(hatch_local)
        black = Quantity_Color(0.0, 0.0, 0.0, Quantity_TOC_RGB)
        try:
            hatch_ais.SetColor(black)
        except (AttributeError, TypeError, RuntimeError):
            pass
        try:
            hatch_ais.SetWidth(1.0)
        except (AttributeError, TypeError, RuntimeError):
            pass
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
        try:
            hatch_ais.SetDisplayMode(AIS_WireFrame)
        except (AttributeError, TypeError, RuntimeError):
            pass
        nudge_mag = self._compute_part_nudge(
            cap_local, cap_offset_eps, scene_diag,
        )
        combined = self._combine_world_loc_with_nudge(
            world_loc, n, nudge_mag,
        )
        if combined is not None:
            try:
                ctx.SetLocation(hatch_ais, combined)
            except (AttributeError, TypeError, RuntimeError):
                log.debug("hatch: SetLocation failed", exc_info=True)
        for clip in other_clips:
            try:
                hatch_ais.AddClipPlane(clip)
            except (AttributeError, TypeError, RuntimeError):
                pass
        try:
            ctx.Display(hatch_ais, False)
        except (AttributeError, TypeError, RuntimeError):
            log.debug("cap: hatch Display failed", exc_info=True)
            return None
        # ``Top`` (not Topmost): respects depth test against bodies
        # in front of the cut plane — they correctly occlude the
        # hatch — but draws *after* the cap (which is on Default).
        # Hatch and cap share the same per-part 3D nudge so they sit
        # at the same screen depth on the cut plane; OCCT's
        # ``GL_LEQUAL`` then lets the later-drawn hatch win the
        # coplanar overdraw against the cap fill.
        try:
            from OCC.Core.Graphic3d import Graphic3d_ZLayerId_Top
            ctx.SetZLayer(hatch_ais, Graphic3d_ZLayerId_Top)
        except (AttributeError, TypeError, RuntimeError, ImportError):
            log.debug("cap: hatch SetZLayer(Top) failed", exc_info=True)
        try:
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
            from OCC.Core.BRep import BRep_Builder
            from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
            from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
            from OCC.Core.BRepBuilderAPI import (
                BRepBuilderAPI_MakeEdge,
                BRepBuilderAPI_MakeFace,
                BRepBuilderAPI_MakeWire,
            )
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
            from OCC.Core.GeomAbs import GeomAbs_Plane
            from OCC.Core.gp import gp_Pnt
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

        # Collect every face emitted by Common. By construction —
        # ``Common(planar_face, solid)`` — the result can only
        # contain faces whose carrier is the cut plane (or a planar
        # fragment of it after fuzzification): there's no way Common
        # can synthesise an out-of-plane surface from inputs that
        # don't share one. So we deliberately drop the previous
        # ``GeomAbs_Plane`` / ``IsParallel`` gate, which was
        # silently rejecting fragments whose surface representation
        # came back as something other than a bare ``Geom_Plane``
        # (observed on complex helical worm gears: a handful of
        # tooth cross-sections were emitted with a B-spline-shaped
        # planar carrier and got filtered out, leaving just those
        # teeth un-filled).
        #
        # As a defensive sanity check we still sample a point on
        # each face and verify it sits within ``cap_plane_tol`` of
        # the cut plane — this picks off any pathological non-planar
        # residue without depending on the underlying surface kind.
        builder = BRep_Builder()
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)
        n_target = pln.Axis().Direction()
        nx, ny, nz = n_target.X(), n_target.Y(), n_target.Z()
        # Tolerance for the "is this face on the cut plane?" sample
        # check. Scaled to scene size so micro-features still pass
        # while a stray out-of-plane fragment would reject.
        cap_plane_tol = max(1e-4, diag * 1e-3)
        cap_count = 0
        try:
            exp = TopExp_Explorer(common_shape, TopAbs_FACE)
            while exp.More():
                try:
                    f = topods.Face(exp.Current())
                    on_plane = True
                    try:
                        adaptor = BRepAdaptor_Surface(f)
                        if adaptor.GetType() == GeomAbs_Plane:
                            face_pln = adaptor.Plane()
                            if not face_pln.Axis().Direction().IsParallel(
                                n_target, 1e-2,
                            ):
                                on_plane = False
                        else:
                            # Non-plane surface: fall back to a sample
                            # check on the parametric centre.
                            u_min, u_max, v_min, v_max = (
                                adaptor.FirstUParameter(),
                                adaptor.LastUParameter(),
                                adaptor.FirstVParameter(),
                                adaptor.LastVParameter(),
                            )
                            uc = 0.5 * (u_min + u_max)
                            vc = 0.5 * (v_min + v_max)
                            p = adaptor.Value(uc, vc)
                            signed = (
                                (p.X() - ox) * nx
                                + (p.Y() - oy) * ny
                                + (p.Z() - oz) * nz
                            )
                            if abs(signed) > cap_plane_tol:
                                on_plane = False
                    except (RuntimeError, TypeError, AttributeError):
                        # Surface kind couldn't be determined — keep
                        # the face anyway (Common's output is on the
                        # cut plane by construction; better to over-
                        # include than to silently drop a tooth).
                        on_plane = True
                    if on_plane:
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
        """Scene-scaled fuzzy value for ``BRepAlgoAPI_Section`` / ``Common``.

        Returns ~ ``bbox_diag * 1e-4``, clamped to ``[1e-4, 0.1]``.
        Tight enough that real intersection geometry is unaffected
        (≈0.01 mm on a 100 mm part), large enough to absorb the
        tangent-grazing pathology that causes the boolean kernel to
        silently drop fragments which just barely intersect the
        cut plane:

        - worm-thread tooth tips at the entry / exit of the cut,
        - gear outer-edge slivers when the cut plane sits close to
          the rim,
        - any thin sliver of a helical / curved surface that meets
          the cut plane along a near-tangent.

        Iterated upward through ``1e-6`` → ``1e-5`` → ``1e-4`` as
        successively-smaller fragments emerged on user-supplied
        models. The upper clamp at ``0.1`` keeps fuzzy from running
        away on extremely large assemblies (>1 km bbox) where it
        would start merging real features.
        """
        try:
            from OCC.Core.Bnd import Bnd_Box
            from OCC.Core.BRepBndLib import brepbndlib
        except ImportError:
            return 1e-4
        bb = Bnd_Box()
        try:
            brepbndlib.Add(shape, bb, True)
            if bb.IsVoid():
                return 1e-4
            xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
        except (RuntimeError, TypeError, AttributeError):
            return 1e-4
        diag = (
            (xmax - xmin) ** 2
            + (ymax - ymin) ** 2
            + (zmax - zmin) ** 2
        ) ** 0.5
        return max(1e-4, min(0.1, diag * 1e-4))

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
