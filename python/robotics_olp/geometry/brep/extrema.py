"""Exact nearest / farthest point queries on the underlying OCC curve
of a ``TopoDS_Edge`` — used by the measurement anchors mixin to polish
the chord-based polyline answer up to true analytic precision on
freeform (BSpline / ellipse / BSpline / etc.) edges.

The polyline approach in :mod:`robotics_olp.domain.services.edge_measurement`
is O(h²) on smooth curves — plenty for most UI feedback, but still an
approximation. This module uses OCC's ``Extrema_ExtPC`` to find every
stationary point of the distance function between a point and a curve,
so we can pick the true global min **or** max to floating-point
precision. Endpoints are checked separately because ``Extrema_ExtPC``
only reports interior extrema.

All queries are *shape-local*: the caller is responsible for mapping
between world space and the edge's owning-shape frame. Keep the OCC
layer local and let the controller apply / invert the instance world
matrix.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np

from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.Extrema import Extrema_ExtPC
from OCC.Core.gp import gp_Pnt, gp_Vec

from robotics_olp.core_types import Point3

log = logging.getLogger(__name__)

Extreme = Literal["MIN", "MAX"]

_TOL_PARAM = 1e-9


def _edge_endpoints_local(edge: Any) -> list[tuple[Point3, float]]:
    """Return ``[(endpoint_local, distance_ignored_placeholder), …]``.

    We evaluate the curve adaptor at ``FirstParameter`` and
    ``LastParameter`` because ``Extrema_ExtPC`` only reports *interior*
    stationary points. For open curves (arcs, finite splines) the
    global extremum can land on an endpoint; for closed curves (full
    circles, closed splines) first ≡ last, so the extra endpoints just
    get dominated by the interior result.
    """
    try:
        adaptor = BRepAdaptor_Curve(edge)
    except (RuntimeError, TypeError):
        return []
    try:
        first = adaptor.FirstParameter()
        last = adaptor.LastParameter()
        p0 = adaptor.Value(first)
        p1 = adaptor.Value(last)
    except (RuntimeError, TypeError, AttributeError):
        return []
    return [
        ((float(p0.X()), float(p0.Y()), float(p0.Z())), 0.0),
        ((float(p1.X()), float(p1.Y()), float(p1.Z())), 0.0),
    ]


def _extrema_point_local(
    edge: Any,
    target_local: Point3,
    extreme: Extreme,
) -> Point3 | None:
    """Exact MIN / MAX point on *edge* from *target_local* (shape-local)."""
    try:
        adaptor = BRepAdaptor_Curve(edge)
        first = adaptor.FirstParameter()
        last = adaptor.LastParameter()
    except (RuntimeError, TypeError, AttributeError):
        return None

    try:
        pnt = gp_Pnt(
            float(target_local[0]),
            float(target_local[1]),
            float(target_local[2]),
        )
    except (RuntimeError, TypeError, ValueError):
        return None

    candidates: list[tuple[Point3, float]] = []

    try:
        ext = Extrema_ExtPC(pnt, adaptor, first, last, _TOL_PARAM)
    except (RuntimeError, TypeError):
        ext = None

    if ext is not None and ext.IsDone():
        try:
            n = int(ext.NbExt())
        except (RuntimeError, TypeError, AttributeError):
            n = 0
        for i in range(1, n + 1):
            try:
                d2 = float(ext.SquareDistance(i))
                pon = ext.Point(i).Value()
                candidates.append(
                    (
                        (float(pon.X()), float(pon.Y()), float(pon.Z())),
                        d2,
                    ),
                )
            except (RuntimeError, TypeError, AttributeError):
                continue

    # Endpoints: Extrema_ExtPC reports only interior stationary points,
    # so we evaluate both parametric endpoints ourselves and include
    # them in the candidate set.
    for endpoint, _ in _edge_endpoints_local(edge):
        dx = endpoint[0] - float(target_local[0])
        dy = endpoint[1] - float(target_local[1])
        dz = endpoint[2] - float(target_local[2])
        candidates.append((endpoint, dx * dx + dy * dy + dz * dz))

    if not candidates:
        return None

    if extreme == "MIN":
        best = min(candidates, key=lambda c: c[1])
    else:
        best = max(candidates, key=lambda c: c[1])
    return best[0]


# ---------------------------------------------------------------------------
# Public API (world-space, matrix-aware)
# ---------------------------------------------------------------------------

def _apply_matrix(p: Point3, mat: np.ndarray) -> Point3:
    v = mat @ np.array([p[0], p[1], p[2], 1.0], dtype=np.float64)
    return (float(v[0]), float(v[1]), float(v[2]))


def _inverse_matrix(mat: np.ndarray | None) -> np.ndarray:
    if mat is None:
        return np.eye(4, dtype=np.float64)
    try:
        return np.linalg.inv(np.asarray(mat, dtype=np.float64))
    except np.linalg.LinAlgError:
        return np.eye(4, dtype=np.float64)


def extrema_point_on_topo_edge(
    edge: Any,
    target_world: Point3,
    world_matrix: np.ndarray | None,
    extreme: Extreme,
) -> Point3 | None:
    """World-space MIN or MAX point on *edge* from *target_world*.

    *world_matrix* is the 4×4 row-major transform that places the edge's
    owning shape into world space (same convention as everywhere else in
    the measurement pipeline). Target is inverted through it so OCC can
    work in shape-local coords; result is re-transformed back to world.

    Returns ``None`` if *edge* is not a valid ``TopoDS_Edge`` or if OCC
    can't evaluate the curve adaptor — the caller falls back to the
    polyline / analytic answer in that case.
    """
    if edge is None:
        return None
    mat = np.asarray(world_matrix, dtype=np.float64) if world_matrix is not None \
        else np.eye(4, dtype=np.float64)
    inv = _inverse_matrix(mat)
    target_local = _apply_matrix(target_world, inv)
    result_local = _extrema_point_local(edge, target_local, extreme)
    if result_local is None:
        return None
    return _apply_matrix(result_local, mat)


def extrema_pair_on_topo_edges(
    edge_a: Any,
    edge_b: Any,
    mat_a: np.ndarray | None,
    mat_b: np.ndarray | None,
    seed_a: Point3,
    seed_b: Point3,
    extreme: Extreme,
    max_iters: int = 8,
) -> tuple[Point3, Point3] | None:
    """Exact MIN or MAX pair between two ``TopoDS_Edge`` s, ping-pong driven.

    Starts from ``(seed_a, seed_b)`` (typically the polyline / analytic
    answer) and alternately projects each seed onto the *other* edge
    using :func:`extrema_point_on_topo_edge` until the pair stops
    moving. For smooth curves and non-degenerate starting seeds the
    iteration converges in 2–4 steps to machine precision.
    """
    if edge_a is None or edge_b is None:
        return None
    pa: Point3 = seed_a
    pb: Point3 = seed_b
    for _ in range(max_iters):
        new_pa = extrema_point_on_topo_edge(edge_a, pb, mat_a, extreme)
        if new_pa is None:
            return None
        new_pb = extrema_point_on_topo_edge(edge_b, new_pa, mat_b, extreme)
        if new_pb is None:
            return None
        moved = (
            (new_pa[0] - pa[0]) ** 2
            + (new_pa[1] - pa[1]) ** 2
            + (new_pa[2] - pa[2]) ** 2
            + (new_pb[0] - pb[0]) ** 2
            + (new_pb[1] - pb[1]) ** 2
            + (new_pb[2] - pb[2]) ** 2
        )
        pa, pb = new_pa, new_pb
        if moved < 1e-14:
            break
    return (pa, pb)


# ---------------------------------------------------------------------------
# Axial (world-X / Y / Z) extrema — Newton on parametric curve
# ---------------------------------------------------------------------------
#
# Extrema_ExtPC only handles 3D Euclidean distance extrema, so for axial
# projections we roll our own Newton iteration on the parametric curve.
# Let ``W(u) = mat · C(u_local) + bias`` be the world-space curve; then
# the axial delta ``f(u) = W(u)[axis] - target[axis]`` has derivative
# ``f'(u) = row · C'(u_local)`` where ``row = mat[axis, :3]``. Stationary
# points of ``|f|`` are endpoints, zeros of ``f`` (MIN only — absolute
# minimum is 0), and zeros of ``f'`` (local max/min). We enumerate sign
# changes of each on a fixed-resolution sampling of the parameter range
# and Newton-refine every candidate, then pick the global MIN / MAX over
# all candidates and the two endpoints.

_AXIAL_SAMPLES = 40  # interior sub-intervals used for sign-change seeds
_AXIAL_NEWTON_ITERS = 10
_AXIAL_NEWTON_TOL = 1e-12


def _axis_row_and_bias(
    world_matrix: np.ndarray | None, axis: int,
) -> tuple[np.ndarray, float]:
    mat = np.asarray(world_matrix, dtype=np.float64) if world_matrix is not None \
        else np.eye(4, dtype=np.float64)
    row = np.array(
        [float(mat[axis, 0]), float(mat[axis, 1]), float(mat[axis, 2])],
        dtype=np.float64,
    )
    bias = float(mat[axis, 3])
    return row, bias


def _eval_d2_local(
    adaptor: Any, u: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    try:
        pnt = gp_Pnt()
        v1 = gp_Vec()
        v2 = gp_Vec()
        adaptor.D2(float(u), pnt, v1, v2)
    except (RuntimeError, TypeError, AttributeError):
        return None
    p = np.array([float(pnt.X()), float(pnt.Y()), float(pnt.Z())], dtype=np.float64)
    v = np.array([float(v1.X()), float(v1.Y()), float(v1.Z())], dtype=np.float64)
    a = np.array([float(v2.X()), float(v2.Y()), float(v2.Z())], dtype=np.float64)
    return p, v, a


def _axial_f(
    adaptor: Any, u: float, row: np.ndarray, bias: float, target_axis: float,
) -> tuple[float, float, np.ndarray] | None:
    """Return ``(f, f', p_local)`` for the axial delta at parameter *u*."""
    triple = _eval_d2_local(adaptor, u)
    if triple is None:
        return None
    p, v, _ = triple
    f = float(row @ p) + bias - target_axis
    fp = float(row @ v)
    return f, fp, p


def _axial_f_all(
    adaptor: Any, u: float, row: np.ndarray, bias: float, target_axis: float,
) -> tuple[float, float, float, np.ndarray] | None:
    """Return ``(f, f', f'', p_local)`` — used for Newton on ``f' = 0``."""
    triple = _eval_d2_local(adaptor, u)
    if triple is None:
        return None
    p, v, a = triple
    f = float(row @ p) + bias - target_axis
    fp = float(row @ v)
    fpp = float(row @ a)
    return f, fp, fpp, p


def _newton_axial_root(
    adaptor: Any, u_lo: float, u_hi: float,
    row: np.ndarray, bias: float, target_axis: float,
) -> float | None:
    """Refine ``f(u) = 0`` between bracket ``[u_lo, u_hi]`` (MIN only)."""
    u = 0.5 * (u_lo + u_hi)
    lo, hi = (u_lo, u_hi) if u_lo <= u_hi else (u_hi, u_lo)
    for _ in range(_AXIAL_NEWTON_ITERS):
        s = _axial_f(adaptor, u, row, bias, target_axis)
        if s is None:
            return None
        f, fp, _ = s
        if abs(f) < _AXIAL_NEWTON_TOL:
            return u
        if abs(fp) < 1e-14:
            return u
        u_new = u - f / fp
        if u_new < lo or u_new > hi:
            u_new = 0.5 * (lo + hi)
        if abs(u_new - u) < _AXIAL_NEWTON_TOL:
            return u_new
        u = u_new
    return u


def _newton_axial_stationary(
    adaptor: Any, u_lo: float, u_hi: float,
    row: np.ndarray, bias: float, target_axis: float,
) -> float | None:
    """Refine ``f'(u) = 0`` between bracket ``[u_lo, u_hi]``."""
    u = 0.5 * (u_lo + u_hi)
    lo, hi = (u_lo, u_hi) if u_lo <= u_hi else (u_hi, u_lo)
    for _ in range(_AXIAL_NEWTON_ITERS):
        s = _axial_f_all(adaptor, u, row, bias, target_axis)
        if s is None:
            return None
        _, fp, fpp, _ = s
        if abs(fp) < _AXIAL_NEWTON_TOL:
            return u
        if abs(fpp) < 1e-14:
            return u
        u_new = u - fp / fpp
        if u_new < lo or u_new > hi:
            u_new = 0.5 * (lo + hi)
        if abs(u_new - u) < _AXIAL_NEWTON_TOL:
            return u_new
        u = u_new
    return u


def _extrema_axial_local(
    edge: Any,
    target_axis: float,
    axis: int,
    row: np.ndarray,
    bias: float,
    extreme: Extreme,
) -> Point3 | None:
    """Exact axial MIN / MAX point on *edge* (shape-local result)."""
    try:
        adaptor = BRepAdaptor_Curve(edge)
        first = float(adaptor.FirstParameter())
        last = float(adaptor.LastParameter())
    except (RuntimeError, TypeError, AttributeError):
        return None
    if not np.isfinite(first) or not np.isfinite(last) or last <= first:
        return None

    step = (last - first) / _AXIAL_SAMPLES
    samples: list[tuple[float, float, float]] = []  # (u, f, f')
    for i in range(_AXIAL_SAMPLES + 1):
        u = first + i * step
        s = _axial_f(adaptor, u, row, bias, target_axis)
        if s is None:
            continue
        f, fp, _ = s
        samples.append((u, f, fp))
    if len(samples) < 2:
        return None

    candidates: list[float] = [samples[0][0], samples[-1][0]]
    for (u_lo, f_lo, fp_lo), (u_hi, f_hi, fp_hi) in zip(samples[:-1], samples[1:]):
        if extreme == "MIN" and f_lo * f_hi < 0.0:
            root = _newton_axial_root(
                adaptor, u_lo, u_hi, row, bias, target_axis,
            )
            if root is not None:
                candidates.append(root)
        if fp_lo * fp_hi < 0.0:
            crit = _newton_axial_stationary(
                adaptor, u_lo, u_hi, row, bias, target_axis,
            )
            if crit is not None:
                candidates.append(crit)

    best_u: float | None = None
    best_val: float | None = None
    for u in candidates:
        s = _axial_f(adaptor, u, row, bias, target_axis)
        if s is None:
            continue
        f_abs = abs(s[0])
        if best_val is None:
            best_u, best_val = u, f_abs
            continue
        if extreme == "MIN" and f_abs < best_val:
            best_u, best_val = u, f_abs
        elif extreme == "MAX" and f_abs > best_val:
            best_u, best_val = u, f_abs
    if best_u is None:
        return None
    final = _axial_f(adaptor, best_u, row, bias, target_axis)
    if final is None:
        return None
    p_local = final[2]
    return (float(p_local[0]), float(p_local[1]), float(p_local[2]))


def extrema_point_on_topo_edge_by_axis(
    edge: Any,
    target_world: Point3,
    axis: int,
    world_matrix: np.ndarray | None,
    extreme: Extreme,
) -> Point3 | None:
    """World-space axial MIN / MAX point on *edge* along axis ``0|1|2``."""
    if edge is None or axis not in (0, 1, 2):
        return None
    row, bias = _axis_row_and_bias(world_matrix, axis)
    target_axis = float(target_world[axis])
    result_local = _extrema_axial_local(
        edge, target_axis, axis, row, bias, extreme,
    )
    if result_local is None:
        return None
    mat = np.asarray(world_matrix, dtype=np.float64) if world_matrix is not None \
        else np.eye(4, dtype=np.float64)
    return _apply_matrix(result_local, mat)


def extrema_pair_on_topo_edges_by_axis(
    edge_a: Any,
    edge_b: Any,
    axis: int,
    mat_a: np.ndarray | None,
    mat_b: np.ndarray | None,
    seed_a: Point3,
    seed_b: Point3,
    extreme: Extreme,
    max_iters: int = 8,
) -> tuple[Point3, Point3] | None:
    """Exact axial MIN / MAX pair between two edges via ping-pong polish."""
    if edge_a is None or edge_b is None or axis not in (0, 1, 2):
        return None
    pa: Point3 = seed_a
    pb: Point3 = seed_b
    for _ in range(max_iters):
        new_pa = extrema_point_on_topo_edge_by_axis(
            edge_a, pb, axis, mat_a, extreme,
        )
        if new_pa is None:
            return None
        new_pb = extrema_point_on_topo_edge_by_axis(
            edge_b, new_pa, axis, mat_b, extreme,
        )
        if new_pb is None:
            return None
        moved = (
            (new_pa[0] - pa[0]) ** 2
            + (new_pa[1] - pa[1]) ** 2
            + (new_pa[2] - pa[2]) ** 2
            + (new_pb[0] - pb[0]) ** 2
            + (new_pb[1] - pb[1]) ** 2
            + (new_pb[2] - pb[2]) ** 2
        )
        pa, pb = new_pa, new_pb
        if moved < 1e-14:
            break
    return (pa, pb)
