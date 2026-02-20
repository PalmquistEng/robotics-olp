"""Pick registry: assigns unique integer IDs to selectable entities and maps
them back to domain objects after GPU ID-buffer readback."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from robotics_olp.core_types import ColorRGBA


class PickMode(Enum):
    INSTANCE = auto()
    FACE = auto()
    EDGE = auto()
    VERTEX = auto()


class PickResult(BaseModel):
    """Result of a GPU pick operation."""

    model_config = ConfigDict(frozen=True)

    mode: PickMode
    instance_id: UUID
    face_index: int | None = None
    edge_index: int | None = None
    vertex_index: int | None = None


@dataclass
class PickRegistry:
    """Maps 24-bit pick IDs to domain objects.

    ID 0 is reserved for "background / nothing hit".
    """

    _next_id: int = field(default=1, init=False)
    _entries: dict[int, PickResult] = field(default_factory=dict, init=False)

    # -- ID assignment -----------------------------------------------------

    def assign_instance(self, instance_id: UUID) -> int:
        """Reserve a pick ID for an instance and return it."""
        pid = self._next_id
        self._next_id += 1
        self._entries[pid] = PickResult(
            mode=PickMode.INSTANCE, instance_id=instance_id,
        )
        return pid

    def assign_faces(self, instance_id: UUID, n_faces: int) -> list[int]:
        """Reserve *n_faces* sequential pick IDs and return them."""
        start = self._next_id
        self._next_id += n_faces
        ids = list(range(start, start + n_faces))
        for i, pid in enumerate(ids):
            self._entries[pid] = PickResult(
                mode=PickMode.FACE,
                instance_id=instance_id,
                face_index=i,
            )
        return ids

    def assign_edges(self, instance_id: UUID, n_edges: int) -> list[int]:
        start = self._next_id
        self._next_id += n_edges
        ids = list(range(start, start + n_edges))
        for i, pid in enumerate(ids):
            self._entries[pid] = PickResult(
                mode=PickMode.EDGE,
                instance_id=instance_id,
                edge_index=i,
            )
        return ids

    def assign_vertices(self, instance_id: UUID, n_vertices: int) -> list[int]:
        start = self._next_id
        self._next_id += n_vertices
        ids = list(range(start, start + n_vertices))
        for i, pid in enumerate(ids):
            self._entries[pid] = PickResult(
                mode=PickMode.VERTEX,
                instance_id=instance_id,
                vertex_index=i,
            )
        return ids

    # -- Lookup ------------------------------------------------------------

    def lookup(self, pick_id: int) -> PickResult | None:
        return self._entries.get(pick_id)

    def clear(self) -> None:
        self._next_id = 1
        self._entries.clear()

    # -- Color encoding (24-bit RGB) ---------------------------------------

    @staticmethod
    def id_to_color(idx: int) -> ColorRGBA:
        """Encode a pick ID into an RGBA float tuple for use as a shader input."""
        r = (idx & 0xFF) / 255.0
        g = ((idx >> 8) & 0xFF) / 255.0
        b = ((idx >> 16) & 0xFF) / 255.0
        return (r, g, b, 1.0)

    @staticmethod
    def color_to_id(r: int, g: int, b: int) -> int:
        """Decode an RGB pixel (0-255 per channel) back to a pick ID."""
        return r | (g << 8) | (b << 16)
