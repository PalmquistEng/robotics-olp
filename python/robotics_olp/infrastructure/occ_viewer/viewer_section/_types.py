"""Dataclasses describing live section-rendering state: gizmo handles, per-section entry, in-progress drag, per-part cap job, saved rendering params. Originally inlined at the top of viewer_section.py."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from OCC.Core.AIS import AIS_Shape
from OCC.Core.Graphic3d import Graphic3d_ClipPlane
from OCC.Core.Quantity import Quantity_Color
from OCC.Core.gp import gp_Pln

from robotics_olp.domain.model.section import SectionPlaneState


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
