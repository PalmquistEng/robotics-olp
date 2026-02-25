"""
Model loading: CAD file -> Assembly.

Supported formats:
  - STEP (.step, .stp) — assembly-aware XCAF loading with per-face colors
  - IGES (.iges, .igs) — healed bodies with colors; 1 body → single Part,
    multiple bodies → artificial Assembly
"""

from __future__ import annotations

import logging
from pathlib import Path

from robotics_olp.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.file_metadata import FileMetadata
from robotics_olp.domain.services.model_summary import compute_model_summary
from robotics_olp.geometry.build_part import build_part_from_shape
from robotics_olp.geometry.iges import load_iges_healed_bodies
from robotics_olp.geometry.step import load_step_as_assembly
from robotics_olp.geometry.step_header import parse_step_header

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
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext in _STEP_EXTENSIONS:
        assembly = load_step_as_assembly(file_path)
        _attach_step_metadata(assembly, path)
        return assembly

    if ext in _IGES_EXTENSIONS:
        return _load_iges_as_assembly(file_path, cfg)

    raise ValueError(
        f"Unsupported file format '{ext}'. "
        f"Supported: {', '.join(sorted(_STEP_EXTENSIONS | _IGES_EXTENSIONS))}"
    )


def _attach_step_metadata(assembly: Assembly, path: Path) -> None:
    """Parse STEP header and attach file_metadata + model_summary.

    Attaches to root. If root has a single child that is an Assembly (the top
    assembly shown first in the tree), also attach metadata there so selecting
    it shows file information.
    """
    header = parse_step_header(path)
    file_size = path.stat().st_size if path.exists() else None

    file_metadata = FileMetadata(
        file_name=header.get("file_name") or path.name,
        file_path=str(path.resolve()) if path.exists() else None,
        file_size_bytes=file_size,
        step_schema=header.get("schema"),
        authoring_system=header.get("authoring_system"),
        preprocessor_version=header.get("preprocessor_version"),
        export_date=header.get("export_date"),
        author=header.get("author"),
        organization=header.get("organization"),
        units=header.get("units") or "mm",
    )
    assembly.file_metadata = file_metadata
    assembly.model_summary = compute_model_summary(assembly)

    # Propagate to first child when it's the top assembly (single top-level node)
    if len(assembly.nodes) == 1 and isinstance(assembly.nodes[0], Assembly):
        assembly.nodes[0].file_metadata = file_metadata
        assembly.nodes[0].model_summary = assembly.model_summary


def _load_iges_as_assembly(file_path: str | Path, config: CadConfig) -> Assembly:
    """Load an IGES file and build an Assembly.

    IGES has no real assembly structure.  The healing pipeline may produce one
    or more bodies (solids / open shells / loose faces):
      - 1 body  → single Part wrapped in an Assembly
      - N bodies → artificial Assembly with one Part per body
    """
    path = Path(file_path)

    bodies, body_face_colors, body_topologies, stats = load_iges_healed_bodies(file_path)

    if not bodies:
        raise ValueError(f"No geometry found in IGES file: {file_path}")

    if not stats.is_watertight:
        _log.warning("IGES model is not watertight: %s", stats.topology_label)

    _TOPOLOGY_LABELS = {"solid": "Solid", "open shell": "Open shell", "face": "Face"}
    nodes: list[ComponentInstance | Assembly] = []
    single_body = len(bodies) == 1
    counters: dict[str, int] = {}

    for body, colors, topology in zip(bodies, body_face_colors, body_topologies):
        counters[topology] = counters.get(topology, 0) + 1

    counters.clear()
    for body, colors, topology in zip(bodies, body_face_colors, body_topologies):
        counters[topology] = counters.get(topology, 0) + 1
        label = _TOPOLOGY_LABELS.get(topology, "Part")
        name = path.stem if single_body else f"{label} {counters[topology]}"
        part = build_part_from_shape(body, name=name, face_colors=colors)
        part.metadata["topology"] = topology
        part.metadata["watertight"] = "Yes" if topology == "solid" else "No"
        nodes.append(ComponentInstance(name=name, part=part))

    assembly = Assembly(name=path.stem, nodes=nodes)
    _attach_iges_metadata(assembly, path)
    return assembly


def _attach_iges_metadata(assembly: Assembly, path: Path) -> None:
    """Attach minimal file metadata and model summary for IGES (no header parsing)."""
    file_size = path.stat().st_size if path.exists() else None
    assembly.file_metadata = FileMetadata(
        file_name=path.name,
        file_path=str(path.resolve()) if path.exists() else None,
        file_size_bytes=file_size,
        step_schema="IGES",
        units="mm",
    )
    assembly.model_summary = compute_model_summary(assembly)
