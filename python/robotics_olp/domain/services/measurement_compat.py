"""Compatibility classifier for two-anchor measurement commits (Approach A).

The measurement pick flow lets the user select *any* two geometries
(vertex / edge / face of any kind) but not every combination has a
well-defined dimension. Committing a silent, misleading number for
unsupported pairs erodes user trust; this module centralises the
"is this pair well-defined?" decision so the commit path can reject
unsupported combinations and surface a human-readable reason.

Supported pairs (V1):

* point — point          → distance
* point — edge           → distance (shortest / farthest on curve)
* point — planar face    → perpendicular distance to the plane
* edge — edge            → distance or line-line angle
* planar — planar face   → dihedral angle (or parallel-plane distance)
* cyl/cone — cyl/cone    → axis-to-axis (bore-to-bore) distance

Anything else (point ↔ cylinder, edge ↔ planar face, sphere/torus
pairs, …) is rejected. The commit path uses :func:`classify_pair`;
the toast string travels back to the caller via :attr:`ComboDecision.reason`.

The classifier is deliberately *pure* — it depends only on the
:class:`PickMode` of each pick plus, for FACE picks, the analytic
:class:`SurfaceType`. The controller resolves the surface type
beforehand (via ``FaceSurfaceInfo``) and passes it in.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from robotics_olp.domain.model.brep_model import SurfaceType
from robotics_olp.domain.model.selection import PickMode, PickResult


class PickKind(str, Enum):
    """Coarse classification of a single :class:`PickResult`.

    Finer than :class:`PickMode` because FACE picks split by the
    analytic surface type: planar faces are dimensional planes,
    cylinders / cones expose an axis, everything else is "curved"
    with no supported semantics yet.
    """

    POINT = "point"                # VERTEX, POI
    EDGE = "edge"                  # any edge (line / arc / circle / freeform)
    PLANAR_FACE = "planar_face"    # FACE on a planar surface
    AXIS_FACE = "axis_face"        # FACE on a cylinder or cone
    CURVED_FACE = "curved_face"    # FACE on sphere, torus, spline, …
    UNKNOWN = "unknown"            # INSTANCE or unresolved


class MeasurementCombo(str, Enum):
    """Result of classifying a pair. Supported entries map to commit paths."""

    POINT_POINT = "point_point"
    POINT_EDGE = "point_edge"
    POINT_PLANAR_FACE = "point_planar_face"
    EDGE_EDGE = "edge_edge"
    PLANAR_PLANAR = "planar_planar"
    AXIS_AXIS = "axis_axis"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class ComboDecision:
    """Classification outcome for a (ref1, ref2) pair.

    * ``combo`` — which branch the commit path should take (or
      :attr:`MeasurementCombo.UNSUPPORTED`).
    * ``pick_kind1`` / ``pick_kind2`` — the classified kinds in the
      original ``ref1`` / ``ref2`` order, handy for diagnostics and
      targeted error messages.
    * ``supported`` — shortcut for ``combo != UNSUPPORTED``.
    * ``reason`` — empty for supported pairs; human-readable string
      (status-bar friendly) for rejected pairs.
    """

    combo: MeasurementCombo
    pick_kind1: PickKind
    pick_kind2: PickKind
    supported: bool
    reason: str


_POINT_MODES = frozenset({PickMode.VERTEX, PickMode.POI})


def _face_pick_kind(surface_type: SurfaceType | None) -> PickKind:
    """Classify a FACE pick by its analytic surface type."""
    if surface_type == SurfaceType.PLANE:
        return PickKind.PLANAR_FACE
    if surface_type in (SurfaceType.CYLINDER, SurfaceType.CONE):
        return PickKind.AXIS_FACE
    return PickKind.CURVED_FACE


def classify_pick(
    pick: PickResult,
    face_surface_type: SurfaceType | None = None,
) -> PickKind:
    """Return the :class:`PickKind` for *pick*.

    *face_surface_type* is only consulted for FACE picks; callers
    should pre-resolve the analytic type (e.g. via ``FaceSurfaceInfo``)
    and pass it here. Non-FACE picks ignore the argument.
    """
    if pick.mode in _POINT_MODES:
        return PickKind.POINT
    if pick.mode == PickMode.EDGE:
        return PickKind.EDGE
    if pick.mode == PickMode.FACE:
        return _face_pick_kind(face_surface_type)
    return PickKind.UNKNOWN


# Key is a frozenset so {POINT, EDGE} and {EDGE, POINT} collapse to
# one entry; matching kinds (e.g. two EDGE picks) map via the
# single-element frozenset {EDGE}.
_SUPPORTED_COMBOS: dict[frozenset[PickKind], MeasurementCombo] = {
    frozenset({PickKind.POINT}): MeasurementCombo.POINT_POINT,
    frozenset({PickKind.POINT, PickKind.EDGE}): MeasurementCombo.POINT_EDGE,
    frozenset({PickKind.POINT, PickKind.PLANAR_FACE}):
        MeasurementCombo.POINT_PLANAR_FACE,
    frozenset({PickKind.EDGE}): MeasurementCombo.EDGE_EDGE,
    frozenset({PickKind.PLANAR_FACE}): MeasurementCombo.PLANAR_PLANAR,
    frozenset({PickKind.AXIS_FACE}): MeasurementCombo.AXIS_AXIS,
}


_KIND_LABEL: dict[PickKind, str] = {
    PickKind.POINT: "point",
    PickKind.EDGE: "edge",
    PickKind.PLANAR_FACE: "planar face",
    PickKind.AXIS_FACE: "cylindrical face",
    PickKind.CURVED_FACE: "curved face",
    PickKind.UNKNOWN: "unknown",
}


def _rejection_reason(k1: PickKind, k2: PickKind) -> str:
    """Short, status-bar-friendly rejection message for an unsupported pair."""
    label1 = _KIND_LABEL[k1]
    label2 = _KIND_LABEL[k2]
    # Stable alphabetical order so "point + cylindrical face" and
    # "cylindrical face + point" read identically.
    pair_desc = (
        f"{label1} and {label2}"
        if label1 == label2
        else " and ".join(sorted((label1, label2)))
    )
    return f"Measurement between {pair_desc} is not supported."


def _pick_face_index(pick: PickResult) -> int | None:
    """Face index owning the pick, or ``None`` if the pick is not face-bound.

    Covers both arbitrary surface clicks (``FACE`` with ``face_index``)
    and face surface-centre POIs (``POI`` with ``source_face_index``).
    Edge / vertex picks are never considered face-bound here even if
    they happen to lie on a face's boundary — their owning topology is
    the edge / vertex, not the face.
    """
    if pick.mode == PickMode.FACE:
        return pick.face_index
    if pick.mode == PickMode.POI and pick.source_face_index is not None:
        return pick.source_face_index
    return None


def _same_face_pair(ref1: PickResult, ref2: PickResult) -> bool:
    """True when both picks resolve to a location on the *same* face.

    Two arbitrary clicks on one surface (or POI surface-centre + an
    arbitrary click on the same face) have no well-defined inter-pick
    dimension — point-to-plane collapses to zero, axis-axis collapses
    to the same axis. Calling those out explicitly avoids a silent
    "commit does nothing" path.
    """
    f1 = _pick_face_index(ref1)
    f2 = _pick_face_index(ref2)
    if f1 is None or f2 is None:
        return False
    return ref1.instance_id == ref2.instance_id and f1 == f2


def classify_pair(
    ref1: PickResult,
    ref2: PickResult,
    face_surface_type1: SurfaceType | None = None,
    face_surface_type2: SurfaceType | None = None,
) -> ComboDecision:
    """Classify a (ref1, ref2) pair for the measurement commit path.

    Returns a :class:`ComboDecision`. When ``decision.supported`` is
    ``False`` the commit should be skipped and ``decision.reason``
    shown to the user (status-bar toast). FACE picks require the
    corresponding ``face_surface_typeN`` argument; for other pick
    modes the arguments are ignored.
    """
    k1 = classify_pick(ref1, face_surface_type1)
    k2 = classify_pick(ref2, face_surface_type2)
    if _same_face_pair(ref1, ref2):
        return ComboDecision(
            combo=MeasurementCombo.UNSUPPORTED,
            pick_kind1=k1,
            pick_kind2=k2,
            supported=False,
            reason="Measurement between two points on the same face is not supported.",
        )
    combo = _SUPPORTED_COMBOS.get(frozenset({k1, k2}))
    if combo is not None:
        return ComboDecision(
            combo=combo,
            pick_kind1=k1,
            pick_kind2=k2,
            supported=True,
            reason="",
        )
    return ComboDecision(
        combo=MeasurementCombo.UNSUPPORTED,
        pick_kind1=k1,
        pick_kind2=k2,
        supported=False,
        reason=_rejection_reason(k1, k2),
    )
