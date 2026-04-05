"""
File and model metadata for CAD imports.

Attached to root Assembly when loading STEP files. Used by the property panel
to show file information and model summary when the top assembly is selected.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import Field

from robotics_olp.domain.model.base import StrictBaseModel


class FileMetadata(StrictBaseModel):
    """Metadata parsed from a CAD file header (STEP FILE_NAME section)."""

    file_name: str = Field(description="Original file name from header")
    file_path: str | None = Field(default=None, description="Resolved path when loaded")
    file_size_bytes: int | None = Field(default=None, description="File size in bytes")
    step_schema: str | None = Field(default=None, description="STEP schema, e.g. AP242")
    authoring_system: str | None = Field(
        default=None,
        description="Originating CAD system, e.g. SolidWorks 2024",
    )
    preprocessor_version: str | None = Field(default=None, description="Preprocessor version string")
    export_date: datetime | None = Field(default=None, description="Export timestamp from header")
    author: str | None = Field(default=None, description="Author from header")
    organization: str | None = Field(default=None, description="Organization from header")
    units: str | None = Field(
        default=None,
        description="Length units from file (e.g. mm, m, inch); None when unknown",
    )

    def format_file_size(self) -> str:
        """Human-readable file size."""
        if self.file_size_bytes is None:
            return "—"
        n = self.file_size_bytes
        if n < 1024:
            return f"{n} B"
        if n < 1024 * 1024:
            return f"{n / 1024:.1f} KB"
        return f"{n / (1024 * 1024):.1f} MB"


class ModelSummary(StrictBaseModel):
    """Aggregate counts for the loaded model."""

    assemblies: int = Field(default=0, description="Number of assembly nodes")
    parts: int = Field(default=0, description="Number of unique part definitions")
    instances: int = Field(default=0, description="Number of component instances")
    faces: int = Field(default=0, description="Total face count")
    edges: int = Field(default=0, description="Total edge count")
    vertices: int = Field(default=0, description="Total vertex count")
