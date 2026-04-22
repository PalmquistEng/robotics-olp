"""OCC-backed polish helpers for freeform edge nearest / farthest queries.

The measurement anchors mixin uses these to upgrade the chord-based
polyline / analytic-circle answer coming out of the domain service to a
true continuous MIN or MAX on the underlying OCC curve.

Split out of :mod:`measurement_anchors_mixin` so that mixin stays under
its 500-line budget and so the OCC dependency can be monkey-patched /
omitted in unit tests that don't ship pythonocc.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import CurveType
from robotics_olp.domain.model.selection import PickResult

log = logging.getLogger(__name__)

Extreme = Literal["MIN", "MAX"]


def is_occ_freeform(edge: Any) -> bool:
    """True for BSpline / ellipse / offset / unknown — anything not LINE or analytic CIRCLE."""
    ct = getattr(edge, "curve_type", None)
    if ct == CurveType.LINE:
        return False
    if ct == CurveType.CIRCLE and getattr(edge, "radius", None) is not None:
        return False
    return True


def polish_point_on_topo(
    viewer: Any,
    edge_pick: PickResult,
    edge: Any,
    mat: np.ndarray,
    target_world: Point3,
    extreme: Extreme,
) -> Point3 | None:
    """Run :func:`extrema_point_on_topo_edge` on *edge_pick*, or ``None``.

    Returns ``None`` for LINE / analytic CIRCLE edges (already exact via
    polyline or analytic), for picks whose ``TopoDS_Edge`` can't be
    resolved, and for OCC failures — the caller keeps the domain answer
    in every such case so there's no regression on robustness.
    """
    if not is_occ_freeform(edge):
        return None
    getter = getattr(viewer, "topo_edge_for_pick", None)
    if getter is None:
        return None
    topo = getter(edge_pick.instance_id, edge_pick.edge_index)
    if topo is None:
        return None
    try:
        from robotics_olp.geometry.brep.extrema import (
            extrema_point_on_topo_edge,
        )
        return extrema_point_on_topo_edge(topo, target_world, mat, extreme)
    except (ImportError, RuntimeError, TypeError, AttributeError):
        log.debug("OCC extrema polish failed", exc_info=True)
        return None


def polish_pair_on_topo(
    viewer: Any,
    pick1: PickResult,
    pick2: PickResult,
    mat1: np.ndarray,
    mat2: np.ndarray,
    seed: tuple[Point3, Point3],
    extreme: Extreme,
) -> tuple[Point3, Point3] | None:
    """Ping-pong MIN / MAX between two ``TopoDS_Edge`` s seeded from *seed*."""
    getter = getattr(viewer, "topo_edge_for_pick", None)
    if getter is None:
        return None
    t1 = getter(pick1.instance_id, pick1.edge_index)
    t2 = getter(pick2.instance_id, pick2.edge_index)
    if t1 is None or t2 is None:
        return None
    try:
        from robotics_olp.geometry.brep.extrema import (
            extrema_pair_on_topo_edges,
        )
        return extrema_pair_on_topo_edges(
            t1, t2, mat1, mat2, seed[0], seed[1], extreme,
        )
    except (ImportError, RuntimeError, TypeError, AttributeError):
        log.debug("OCC pair polish failed", exc_info=True)
        return None


def polish_point_on_topo_by_axis(
    viewer: Any,
    edge_pick: PickResult,
    edge: Any,
    mat: np.ndarray,
    target_world: Point3,
    axis: int,
    extreme: Extreme,
) -> Point3 | None:
    """Axial MIN / MAX polish on freeform edges (Newton on the OCC curve).

    Returns ``None`` for LINE / analytic CIRCLE edges (domain already
    exact) and for every OCC / lookup failure so the caller keeps its
    polyline / analytic answer.
    """
    if not is_occ_freeform(edge):
        return None
    getter = getattr(viewer, "topo_edge_for_pick", None)
    if getter is None:
        return None
    topo = getter(edge_pick.instance_id, edge_pick.edge_index)
    if topo is None:
        return None
    try:
        from robotics_olp.geometry.brep.extrema import (
            extrema_point_on_topo_edge_by_axis,
        )
        return extrema_point_on_topo_edge_by_axis(
            topo, target_world, axis, mat, extreme,
        )
    except (ImportError, RuntimeError, TypeError, AttributeError):
        log.debug("OCC axial extrema polish failed", exc_info=True)
        return None


def polish_pair_on_topo_by_axis(
    viewer: Any,
    pick1: PickResult,
    pick2: PickResult,
    mat1: np.ndarray,
    mat2: np.ndarray,
    seed: tuple[Point3, Point3],
    axis: int,
    extreme: Extreme,
) -> tuple[Point3, Point3] | None:
    """Ping-pong axial MIN / MAX between two ``TopoDS_Edge`` s seeded from *seed*."""
    getter = getattr(viewer, "topo_edge_for_pick", None)
    if getter is None:
        return None
    t1 = getter(pick1.instance_id, pick1.edge_index)
    t2 = getter(pick2.instance_id, pick2.edge_index)
    if t1 is None or t2 is None:
        return None
    try:
        from robotics_olp.geometry.brep.extrema import (
            extrema_pair_on_topo_edges_by_axis,
        )
        return extrema_pair_on_topo_edges_by_axis(
            t1, t2, axis, mat1, mat2, seed[0], seed[1], extreme,
        )
    except (ImportError, RuntimeError, TypeError, AttributeError):
        log.debug("OCC axial pair polish failed", exc_info=True)
        return None
