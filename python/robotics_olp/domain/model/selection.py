"""
Selection model: what entity was picked / hovered in the viewport,
and the hierarchical scope that governs allowed picks and ghosting.
"""

from __future__ import annotations

from enum import Enum
from uuid import UUID

from pydantic import ConfigDict, Field

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.base import StrictBaseModel


class SelectionScope(Enum):
    """Hierarchical selection scope: governs allowed picks and ghost mode."""

    GLOBAL = 0  # No active node; instance picks only; no ghosting
    SUBASSEMBLY = 1  # Sub-assembly active; instance picks within subtree; outside ghosted
    INSTANCE = 2  # Single instance active; topology picks allowed; others ghosted


class VisibilityMode(Enum):
    """How non-selected geometry is shown: normal, ghosted, or isolated (hidden)."""

    NORMAL = 0  # All visible; ghosting may dim some
    GHOST = 1   # Selected scope normal; others dimmed (transparent)
    ISOLATED = 2  # Only selected scope visible; others hidden


class InspectionMode(Enum):
    """Visualization aid: selected instance drawn transparent (x-ray) when ON."""

    OFF = 0
    ON = 1


class ViewMode(Enum):
    """Display mode: mesh vs edge visibility. Orthogonal to ghost, isolate, inspection."""

    SHADED = 0  # Mesh visible, edges hidden
    SHADED_WITH_EDGES = 1  # Mesh visible, edges visible (default)
    WIREFRAME = 2  # Mesh hidden, edges visible (see-through)


class ProjectionMode(str, Enum):
    """Camera projection: orthographic or perspective."""

    ORTHOGRAPHIC = "Orthographic"
    PERSPECTIVE = "Perspective"


class DragAction(str, Enum):
    """Viewport mouse-drag action: orbit or pan."""

    ORBIT = "orbit"
    PAN = "pan"


class ViewPreset(str, Enum):
    """Standard camera view presets (front, back, right, etc.)."""

    FRONT = "front"
    BACK = "back"
    RIGHT = "right"
    LEFT = "left"
    TOP = "top"
    BOTTOM = "bottom"
    ISOMETRIC = "isometric"


class PickMode(Enum):
    INSTANCE = 1
    FACE = 2
    EDGE = 3
    VERTEX = 4
    POI = 5


class PickResult(StrictBaseModel):
    """Immutable record of a selection / pick event."""

    model_config = ConfigDict(frozen=True)

    mode: PickMode
    instance_id: UUID
    face_index: int | None = None
    edge_index: int | None = None
    vertex_index: int | None = None
    # Filled for EDGE picks when B-Rep data is available (same index order as OCC MapShapes).
    edge_curve_type: str | None = None
    edge_length_mm: float | None = None
    # Derived edge POI (measurement); ``source_edge_index`` = viewport / boundary edge index.
    poi_kind: str | None = None
    source_edge_index: int | None = None
    # Planar face surface-center (UV midpoint) POI (measurement); viewport / boundary face index.
    source_face_index: int | None = None
    # When True, face hover is drawn as outer boundary wire only (measurement mode).
    measurement_face_boundary_only: bool = False
    # SHIFT + POI hover: draw owning edge / face boundary in a subtle wire (see viewer highlight).
    measurement_poi_owner_hint: bool = False
    # World-space picking-ray hit on the clicked geometry (set for FACE clicks
    # outside the POI snap radius, so measurement mode can anchor to the exact
    # point the user clicked on the surface rather than the face centroid).
    # Populated at click time from the OCC main selector; ``None`` for picks
    # that already have an analytic anchor (vertex, edge, POI) or when the
    # detection was not available.
    pick_world_point: Point3 | None = Field(default=None)
