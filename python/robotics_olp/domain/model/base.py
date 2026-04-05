"""
Base model for domain layer: strict validation and arbitrary types (e.g. np.ndarray) allowed.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class StrictBaseModel(BaseModel):
    """Pydantic BaseModel with strict=True and arbitrary_types_allowed=True."""

    model_config = ConfigDict(
        strict=True,
        arbitrary_types_allowed=True,
    )
