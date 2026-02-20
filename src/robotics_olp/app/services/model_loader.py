"""
Model loading: STEP file -> Assembly.

Uses assembly-aware XCAF loading: shared PartDefinitions, instance transforms from OCC Location.
"""

from __future__ import annotations

from pathlib import Path

from robotics_olp.app.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly
from robotics_olp.geometry.step import load_step_as_assembly


def load_model(
    file_path: str | Path,
    config: CadConfig | None = None,
) -> Assembly:
    """
    Load a STEP file and return an Assembly (single part or compound with instances).

    One PartDefinition per unique shape; ComponentInstance per occurrence with OCC Location
    as transform. Meshes stay part-local.
    """
    cfg = config or CadConfig()
    return load_step_as_assembly(file_path, linear_deflection=cfg.linear_deflection_step)
