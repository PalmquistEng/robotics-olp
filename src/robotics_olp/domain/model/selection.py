"""
Selection model: what entity was picked / hovered in the viewport.

These are domain concepts — they describe *what* was selected, not *how*
the selection was performed (GPU pick, ray cast, etc.).
"""

from __future__ import annotations

from enum import Enum, auto
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class PickMode(Enum):
    INSTANCE = auto()
    FACE = auto()
    EDGE = auto()
    VERTEX = auto()


class PickResult(BaseModel):
    """Immutable record of a selection / pick event."""

    model_config = ConfigDict(frozen=True)

    mode: PickMode
    instance_id: UUID
    face_index: int | None = None
    edge_index: int | None = None
    vertex_index: int | None = None
