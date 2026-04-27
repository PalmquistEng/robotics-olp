"""Domain model for section-view (cutting-plane) state.

A :class:`SectionPlaneState` describes a single oriented plane used to
clip the scene: origin + unit normal + a scalar ``offset_mm`` along the
normal, plus presentation flags (cap fill, enabled, flipped). The
infrastructure layer (``OccViewerSectionMixin``) converts this into a
``Graphic3d_ClipPlane`` attached to the view.

The effective plane passed to OCCT is::

    origin_effective = origin + offset_mm * normal
    normal_effective = -normal if flipped else normal

so the panel can keep the *reference* origin/normal stable (e.g. the
face the user picked) while the offset spinner slides the cut along
the normal.
"""

from __future__ import annotations

from enum import Enum
from uuid import UUID, uuid4

from pydantic import Field

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.domain.model.selection import PickResult


class SectionSource(str, Enum):
    """Where the user defined the plane from — purely informational.

    Used by the panel to label the plane (e.g. "From face" vs
    "World X") and to decide how to rebuild the plane when the
    coordinate system or isolation changes.
    """

    FACE = "face"                # picked a planar face
    CIRCULAR_EDGE = "circle"     # picked a circular / elliptical edge
    TWO_EDGES = "two_edges"      # two non-parallel straight edges
    THREE_POINTS = "three_points"  # three non-collinear vertices / POIs
    WORLD_AXIS_X = "world_x"     # plane normal = world +X
    WORLD_AXIS_Y = "world_y"     # plane normal = world +Y
    WORLD_AXIS_Z = "world_z"     # plane normal = world +Z
    CUSTOM = "custom"            # programmatic / future part-axis


class SectionPlaneState(StrictBaseModel):
    """Serializable state of a single section plane.

    Only the controller/viewer touch the live ``Graphic3d_ClipPlane``;
    this model is what the UI reads and writes.
    """

    id: UUID = Field(default_factory=uuid4)
    name: str = "Section"
    source: SectionSource = SectionSource.WORLD_AXIS_Z
    origin: Point3 = (0.0, 0.0, 0.0)
    normal: Point3 = (0.0, 0.0, 1.0)
    offset_mm: float = 0.0
    flipped: bool = False
    enabled: bool = True
    cap_on: bool = True
    preview_visible: bool = True
    """Whether the translucent plane-rectangle gizmo is shown.

    Independent of :attr:`enabled` (which controls clipping itself).
    Toggled off via the panel's "OK" button so the user can hide the
    gizmo for a clean section view while clipping + cap fill remain
    active.
    """
    ref_pick: PickResult | None = None
