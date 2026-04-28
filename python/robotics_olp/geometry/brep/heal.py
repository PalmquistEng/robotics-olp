"""
Shared geometry healing pipeline for imported B-Rep shapes.

This module owns the canonical "shell → solid" upgrade path used by every
loader that produces ``TopoDS_Shape`` data (STEP, IGES, native BRep, …).
Centralising it here means:

* one place to tune tolerances / fuzzy values,
* every downstream consumer (section caps, mass properties,
  half-space booleans, BVH classifiers, picking) gets the same
  closed-volume topology regardless of source format,
* the ``HealingStats`` summary is comparable across loaders.

The pipeline is configurable per-call:

1. ``ShapeFix_Shape`` — fixes face / wire orientation, edge tolerances
   and other "small" topology slips that survived the import. Cheap on
   small shapes; can be disabled when the caller already healed.
2. ``BRepBuilderAPI_Sewing`` — stitches faces with sub-tolerance gaps
   into closed shells. STEP imports often have closed-but-just-barely-
   open shells where the boundary edges have ε-sized gaps.
3. ``BRepBuilderAPI_MakeSolid`` — wraps a closed shell as a true
   ``TopoDS_Solid``. Volume sign is checked and the solid reversed
   if needed so all face normals point outward.

The recursive walker handles arbitrary input topology:

* ``TopAbs_SOLID``     → kept as-is, counted as a solid.
* ``TopAbs_SHELL``     → run pipeline; counted as solid or open shell.
* ``TopAbs_FACE``      → kept as-is, counted as loose face.
* ``TopAbs_COMPOUND``  → recurse into children, rebuild a compound.

For other topology types (wire / edge / vertex) we pass through
unchanged — they're not legal "body" inputs but the code path stays
robust if a caller hands us a stray sub-shape.
"""

from __future__ import annotations

import logging
from typing import Final

from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepCheck import BRepCheck_NoError, BRepCheck_Shell
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.ShapeFix import ShapeFix_Shape
from OCC.Core.TopAbs import (
    TopAbs_COMPOUND,
    TopAbs_FACE,
    TopAbs_SHELL,
    TopAbs_SOLID,
)
from OCC.Core.TopoDS import (
    TopoDS_Compound,
    TopoDS_Iterator,
    TopoDS_Shape,
    topods,
)

from robotics_olp.domain.model.base import StrictBaseModel

_log = logging.getLogger(__name__)

# Default sewing tolerance — same value the IGES pipeline has been
# using in production (0.01 mm). Roughly the bottom of "human-visible"
# at engineering scales; tight enough that real ε-gaps close while
# distinct features stay distinct.
DEFAULT_SEWING_TOLERANCE: Final[float] = 0.01

# Volume floor for accepting a built solid: anything smaller than this
# is almost certainly a degenerate shell that ``MakeSolid`` happened
# to bless. Identical to the IGES floor.
_MIN_SOLID_VOLUME: Final[float] = 1e-10


class HealingStats(StrictBaseModel):
    """Topology counts after running :func:`heal_shape_to_solid`.

    The labels mirror what users see in the topology badge in the
    parts panel — ``solid`` is watertight, anything else flags
    incomplete geometry that some downstream features (volume,
    section caps via ``Common``, half-space booleans) can't handle
    without a runtime rescue.
    """

    n_solids: int = 0
    n_open_shells: int = 0
    n_loose_faces: int = 0

    @property
    def is_watertight(self) -> bool:
        return (
            self.n_solids > 0
            and self.n_open_shells == 0
            and self.n_loose_faces == 0
        )

    @property
    def topology_label(self) -> str:
        if self.is_watertight:
            return "solid"
        if self.n_solids > 0:
            return "mixed (solid + open shell)"
        return "open shell"

    def add(self, other: "HealingStats") -> "HealingStats":
        """Combine two stats objects (used to aggregate per-part counts)."""
        return HealingStats(
            n_solids=self.n_solids + other.n_solids,
            n_open_shells=self.n_open_shells + other.n_open_shells,
            n_loose_faces=self.n_loose_faces + other.n_loose_faces,
        )


# ---------------------------------------------------------------------------
# Low-level helpers (also used by the legacy IGES pipeline)
# ---------------------------------------------------------------------------

def is_shell_closed(shell: TopoDS_Shape) -> bool:
    """``True`` if every edge of *shell* is shared by exactly two faces.

    ``BRepBuilderAPI_MakeSolid`` only produces a meaningful solid from
    closed shells, and silently builds a degenerate solid from open
    ones — so we always gate ``MakeSolid`` behind this check.
    """
    try:
        checker = BRepCheck_Shell(topods.Shell(shell))
        return checker.Closed() == BRepCheck_NoError
    except RuntimeError:
        return False


def try_make_solid_from_shell(shell: TopoDS_Shape) -> TopoDS_Shape | None:
    """Build an outward-oriented ``TopoDS_Solid`` from *shell*, or ``None``.

    Three guards before we accept the result:

    1. ``is_shell_closed`` — open shells can't form a valid solid.
    2. ``BRepBuilderAPI_MakeSolid.IsDone()`` — the build can still
       fail on closed-but-pathological topology (self-intersection,
       too-tight tolerance, etc.).
    3. Volume above ``_MIN_SOLID_VOLUME`` — rejects degenerate solids
       that ``MakeSolid`` blessed despite zero enclosed volume.

    Negative-volume solids (inward-facing normals) get a ``Reverse()``
    so callers can rely on outward orientation downstream.
    """
    try:
        if not is_shell_closed(shell):
            return None
        maker = BRepBuilderAPI_MakeSolid(topods.Shell(shell))
        if not maker.IsDone():
            return None
        solid = maker.Solid()
        gp = GProp_GProps()
        brepgprop.VolumeProperties(solid, gp)
        vol = gp.Mass()
        if abs(vol) < _MIN_SOLID_VOLUME:
            return None
        if vol < 0:
            solid.Reverse()
        return solid
    except RuntimeError:
        return None


# ---------------------------------------------------------------------------
# High-level API
# ---------------------------------------------------------------------------


def _sew_shape(
    shape: TopoDS_Shape, sewing_tolerance: float,
) -> TopoDS_Shape:
    """Run ``BRepBuilderAPI_Sewing`` and return the sewn output.

    Falls back to the original shape if sewing throws — sewing is
    additive, never destructive of correct topology, so a failure
    here is non-fatal.
    """
    try:
        sewing = BRepBuilderAPI_Sewing(sewing_tolerance)
        sewing.Add(shape)
        sewing.Perform()
        return sewing.SewedShape()
    except (RuntimeError, TypeError, AttributeError):
        _log.debug("heal: sewing failed", exc_info=True)
        return shape


def _shape_fix(shape: TopoDS_Shape) -> TopoDS_Shape:
    """Run ``ShapeFix_Shape`` and return the fixed shape (or original on error)."""
    try:
        fixer = ShapeFix_Shape(shape)
        fixer.Perform()
        return fixer.Shape()
    except (RuntimeError, TypeError, AttributeError):
        _log.debug("heal: ShapeFix_Shape failed", exc_info=True)
        return shape


def _heal_one_body(
    shape: TopoDS_Shape,
    *,
    apply_shape_fix: bool,
    apply_sewing: bool,
    sewing_tolerance: float,
    stats: HealingStats,
) -> TopoDS_Shape:
    """Heal a single non-compound body. Recursive caller does the dispatch."""
    st = shape.ShapeType()
    if st == TopAbs_SOLID:
        # Already a solid — pipeline is a no-op. Count and return.
        stats.n_solids += 1
        return shape
    if st == TopAbs_FACE:
        stats.n_loose_faces += 1
        return shape
    if st != TopAbs_SHELL:
        # Unknown topology (wire / edge / vertex / etc.) — pass through
        # without counting. These shouldn't reach a body-level loader
        # but the code stays robust if they do.
        return shape

    # Shell input → run the configured pipeline.
    work = shape
    if apply_shape_fix:
        work = _shape_fix(work)
    if apply_sewing:
        work = _sew_shape(work, sewing_tolerance)
        # Sewing may produce a compound or a shell; if compound,
        # try MakeSolid on each contained shell instead of the
        # whole compound (MakeSolid only accepts a single shell).
        if work.ShapeType() != TopAbs_SHELL:
            return _heal_compound(
                work,
                apply_shape_fix=False,
                apply_sewing=False,
                sewing_tolerance=sewing_tolerance,
                stats=stats,
            )

    solid = try_make_solid_from_shell(work)
    if solid is not None:
        stats.n_solids += 1
        return solid
    stats.n_open_shells += 1
    return work


def _heal_compound(
    compound: TopoDS_Shape,
    *,
    apply_shape_fix: bool,
    apply_sewing: bool,
    sewing_tolerance: float,
    stats: HealingStats,
) -> TopoDS_Shape:
    """Walk a compound's children, heal each, and rebuild the compound.

    We rebuild rather than mutate because OCCT's ``TopoDS_Compound``
    doesn't expose a clean "swap child" API — and rebuilding lets a
    healed solid replace its source shell directly.
    """
    builder = BRep_Builder()
    out = TopoDS_Compound()
    builder.MakeCompound(out)
    it = TopoDS_Iterator(compound)
    healed_any = False
    while it.More():
        child = it.Value()
        st = child.ShapeType()
        if st == TopAbs_COMPOUND:
            healed = _heal_compound(
                child,
                apply_shape_fix=apply_shape_fix,
                apply_sewing=apply_sewing,
                sewing_tolerance=sewing_tolerance,
                stats=stats,
            )
        else:
            healed = _heal_one_body(
                child,
                apply_shape_fix=apply_shape_fix,
                apply_sewing=apply_sewing,
                sewing_tolerance=sewing_tolerance,
                stats=stats,
            )
        builder.Add(out, healed)
        if not healed.IsSame(child):
            healed_any = True
        it.Next()
    return out if healed_any else compound


def heal_shape_to_solid(
    shape: TopoDS_Shape,
    *,
    apply_shape_fix: bool = True,
    apply_sewing: bool = True,
    sewing_tolerance: float = DEFAULT_SEWING_TOLERANCE,
) -> tuple[TopoDS_Shape, HealingStats]:
    """Repair *shape* into a closed solid where possible.

    Recursively walks compounds. For every embedded shell, runs the
    pipeline configured by the keyword flags. Returns ``(out, stats)``
    where *out* is either the original shape (when no upgrade was
    possible) or a structurally-equivalent shape with shells replaced
    by solids in-place; *stats* counts what each child became.

    The function is **idempotent**: passing in a shape that's already
    all solids returns the same object plus a stats line that says so.
    Callers can therefore call it unconditionally without a
    ``ShapeType() == SHELL`` precheck.
    """
    stats = HealingStats()
    if shape.IsNull():
        return shape, stats
    st = shape.ShapeType()
    if st == TopAbs_COMPOUND:
        out = _heal_compound(
            shape,
            apply_shape_fix=apply_shape_fix,
            apply_sewing=apply_sewing,
            sewing_tolerance=sewing_tolerance,
            stats=stats,
        )
        return out, stats
    out = _heal_one_body(
        shape,
        apply_shape_fix=apply_shape_fix,
        apply_sewing=apply_sewing,
        sewing_tolerance=sewing_tolerance,
        stats=stats,
    )
    return out, stats
