"""
Model loading: CAD file -> Assembly.

Supported formats:
  - STEP (.step, .stp) — assembly-aware XCAF loading with per-face colors
  - IGES (.iges, .igs) — single-shape import with surface sewing
"""

from __future__ import annotations

import logging
from pathlib import Path

from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh

from robotics_olp.app.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.geometry.build_part import build_part_from_shape
from robotics_olp.geometry.iges import load_iges_shape
from robotics_olp.geometry.step import load_step_as_assembly

_log = logging.getLogger(__name__)

_STEP_EXTENSIONS = {".step", ".stp"}
_IGES_EXTENSIONS = {".iges", ".igs"}


def load_model(
    file_path: str | Path,
    config: CadConfig | None = None,
) -> Assembly:
    """Load a CAD file and return an Assembly.

    Dispatches to the appropriate reader based on the file extension.

    Raises ``ValueError`` for unsupported formats.
    """
    cfg = config or CadConfig()
    ext = Path(file_path).suffix.lower()

    if ext in _STEP_EXTENSIONS:
        return load_step_as_assembly(file_path, linear_deflection=cfg.linear_deflection_step)

    if ext in _IGES_EXTENSIONS:
        return _load_iges_as_assembly(file_path, cfg)

    raise ValueError(
        f"Unsupported file format '{ext}'. "
        f"Supported: {', '.join(sorted(_STEP_EXTENSIONS | _IGES_EXTENSIONS))}"
    )


def _load_iges_as_assembly(file_path: str | Path, config: CadConfig) -> Assembly:
    """Load an IGES file and wrap it in a synthetic single-instance Assembly."""
    shape = load_iges_shape(file_path)
    BRepMesh_IncrementalMesh(shape, config.linear_deflection_iges)

    file_name = Path(file_path).stem
    part = build_part_from_shape(shape, name=file_name)

    instance = ComponentInstance(
        name=file_name,
        part=part,
    )
    return Assembly(name=file_name, nodes=[instance])
