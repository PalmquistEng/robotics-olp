"""Resolve analytic ``FaceSurfaceInfo`` for FACE / face-POI picks.

Split out of :mod:`measurement_panel_state_mixin` to keep that mixin
under the 500-line budget. The resolver is a plain function — no
controller state is needed, only the callables the mixin forwards
(``find_instance``, ``resolve_brep_face_index``, ``world_matrix``).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from uuid import UUID

import numpy as np

from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.brep_model import Face, SurfaceType
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.ui.controllers.measurement_geometry import (
    transform_direction,
    transform_point,
)
from robotics_olp.ui.widgets.measurement_panel_state import FaceSurfaceInfo

log = logging.getLogger(__name__)


def resolve_face_surface_info(
    pick: PickResult,
    find_instance: Callable[[UUID], ComponentInstance | None],
    resolve_brep_face_index: Callable[[object, int], int | None],
    world_matrix: Callable[[ComponentInstance], np.ndarray],
) -> FaceSurfaceInfo | None:
    """Return the analytic surface summary for *pick*, or ``None``.

    Supports both FACE picks (``pick.face_index``) and face-anchored POI
    picks (``pick.source_face_index``). Axis / plane-normal directions
    and centerline anchor points are transformed into world space so
    they read as the user sees them.
    """
    face_pick_idx: int | None = None
    if pick.mode == PickMode.FACE and pick.face_index is not None:
        face_pick_idx = pick.face_index
    elif pick.mode == PickMode.POI and pick.source_face_index is not None:
        face_pick_idx = pick.source_face_index
    else:
        return None

    inst = find_instance(pick.instance_id)
    if inst is None:
        return None
    fi = resolve_brep_face_index(inst.part, face_pick_idx)
    brep = getattr(inst.part, "brep", None)
    if fi is None or brep is None or fi < 0 or fi >= len(brep.faces):
        return None
    try:
        face: Face = brep.faces[fi]
        mat = world_matrix(inst)
    except (AttributeError, TypeError, RuntimeError):
        log.debug("face resolve failed", exc_info=True)
        return None

    plane_normal_w = None
    axis_dir_w = None
    axis_point_w = None
    try:
        if face.plane_normal is not None:
            plane_normal_w = transform_direction(face.plane_normal, mat)
        if face.axis is not None:
            axis_dir_w = transform_direction(face.axis, mat)
        if face.centerline is not None:
            axis_point_w = transform_point(face.centerline[0], mat)
    except (AttributeError, TypeError, RuntimeError):
        log.debug("face axis transform failed", exc_info=True)

    half_angle_deg = None
    if (
        face.surface_type == SurfaceType.CONE
        and face.cone_half_angle_rad is not None
    ):
        half_angle_deg = math.degrees(float(face.cone_half_angle_rad))

    return FaceSurfaceInfo(
        surface_type=face.surface_type,
        area_mm2=face.area,
        radius_mm=face.radius,
        minor_radius_mm=face.minor_radius,
        cone_half_angle_deg=half_angle_deg,
        plane_normal=plane_normal_w,
        axis_dir=axis_dir_w,
        axis_point=axis_point_w,
    )
