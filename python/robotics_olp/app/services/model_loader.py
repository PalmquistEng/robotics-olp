"""
Model loading: CAD file -> Assembly.

Supported formats:
  - STEP (.step, .stp) — assembly-aware XCAF loading with per-face colors
  - IGES (.iges, .igs) — healed bodies with colors; 1 body → single Part,
    multiple bodies → artificial Assembly
  - STL (.stl) — mesh-only (single Part, no B-rep topology, no colors)
  - glTF (.gltf, .glb) — mesh-only assembly with hierarchy + PBR colors
  - VRML (.wrl, .vrml) — mesh-only assembly with hierarchy + diffuse colors
  - OBJ (.obj) — mesh-only assembly with per-group instances + Kd colors
  - BREP (.brep, .brp) — OCC native B-rep, single-part Assembly
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from robotics_olp.config.models import CadConfig
from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.domain.model.file_metadata import FileMetadata
from robotics_olp.domain.services.model_summary import compute_model_summary
from typing import Callable

from robotics_olp.domain.model.brep_model import BodyTopology, WatertightStatus
from robotics_olp.geometry.build_part import build_part_from_shape
from robotics_olp.geometry.gltf import load_gltf_as_assembly
from robotics_olp.geometry.iges import (
    IGESTopologyStats,
    analyze_iges_topology,
    load_iges_healed_bodies,
    load_iges_raw_bodies,
    load_iges_xcaf,
)
from robotics_olp.geometry.native_brep import load_brep_as_assembly
from robotics_olp.geometry.obj import load_obj_as_assembly
from robotics_olp.geometry.step import load_step_as_assembly
from robotics_olp.geometry.step_header import parse_step_header
from robotics_olp.geometry.stl import load_stl_as_assembly
from robotics_olp.geometry.vrml import load_vrml_as_assembly

_log = logging.getLogger(__name__)

_STEP_EXTENSIONS = {".step", ".stp"}
_IGES_EXTENSIONS = {".iges", ".igs"}
_STL_EXTENSIONS = {".stl"}
_GLTF_EXTENSIONS = {".gltf", ".glb"}
_VRML_EXTENSIONS = {".wrl", ".vrml"}
_OBJ_EXTENSIONS = {".obj"}
_BREP_EXTENSIONS = {".brep", ".brp"}


def load_model(
    file_path: str | Path,
    config: CadConfig,
    heal_prompt: Callable[[IGESTopologyStats], bool] | None = None,
    progress: Callable[[str], None] | None = None,
) -> Assembly:
    """Load a CAD file and return an Assembly.

    Dispatches to the appropriate reader based on the file extension.

    Raises ``ValueError`` for unsupported formats.
    """
    cfg = config
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext in _STEP_EXTENSIONS:
        t0 = time.perf_counter()
        assembly = load_step_as_assembly(file_path, progress=progress)
        t1 = time.perf_counter()
        if progress is not None:
            progress("Finalizing import\u2026")
        _attach_step_metadata(assembly, path)
        t2 = time.perf_counter()
        _log.info(
            "Import timing (STEP): xcaf_read=%.3fs finalize_metadata=%.3fs",
            t1 - t0,
            t2 - t1,
        )
        return assembly

    if ext in _IGES_EXTENSIONS:
        return _load_iges_as_assembly(
            file_path, cfg, heal_prompt=heal_prompt, progress=progress,
        )

    if ext in _STL_EXTENSIONS:
        t0 = time.perf_counter()
        assembly = load_stl_as_assembly(file_path, progress=progress)
        t1 = time.perf_counter()
        if progress is not None:
            progress("Finalizing import\u2026")
        _attach_mesh_metadata(assembly, path, schema="STL")
        t2 = time.perf_counter()
        _log.info(
            "Import timing (STL): stl_read=%.3fs finalize_metadata=%.3fs",
            t1 - t0,
            t2 - t1,
        )
        return assembly

    if ext in _GLTF_EXTENSIONS:
        t0 = time.perf_counter()
        assembly = load_gltf_as_assembly(file_path, progress=progress)
        t1 = time.perf_counter()
        if progress is not None:
            progress("Finalizing import\u2026")
        _attach_mesh_metadata(assembly, path, schema="glTF")
        t2 = time.perf_counter()
        _log.info(
            "Import timing (glTF): gltf_read=%.3fs finalize_metadata=%.3fs",
            t1 - t0,
            t2 - t1,
        )
        return assembly

    if ext in _VRML_EXTENSIONS:
        t0 = time.perf_counter()
        assembly = load_vrml_as_assembly(file_path, progress=progress)
        t1 = time.perf_counter()
        if progress is not None:
            progress("Finalizing import\u2026")
        _attach_mesh_metadata(assembly, path, schema="VRML")
        t2 = time.perf_counter()
        _log.info(
            "Import timing (VRML): vrml_read=%.3fs finalize_metadata=%.3fs",
            t1 - t0,
            t2 - t1,
        )
        return assembly

    if ext in _OBJ_EXTENSIONS:
        t0 = time.perf_counter()
        assembly = load_obj_as_assembly(file_path, progress=progress)
        t1 = time.perf_counter()
        if progress is not None:
            progress("Finalizing import\u2026")
        _attach_mesh_metadata(assembly, path, schema="OBJ")
        t2 = time.perf_counter()
        _log.info(
            "Import timing (OBJ): obj_read=%.3fs finalize_metadata=%.3fs",
            t1 - t0,
            t2 - t1,
        )
        return assembly

    if ext in _BREP_EXTENSIONS:
        t0 = time.perf_counter()
        assembly = load_brep_as_assembly(file_path, progress=progress)
        t1 = time.perf_counter()
        if progress is not None:
            progress("Finalizing import\u2026")
        _attach_mesh_metadata(assembly, path, schema="BREP")
        t2 = time.perf_counter()
        _log.info(
            "Import timing (BREP): brep_read=%.3fs finalize_metadata=%.3fs",
            t1 - t0,
            t2 - t1,
        )
        return assembly

    supported = sorted(
        _STEP_EXTENSIONS
        | _IGES_EXTENSIONS
        | _STL_EXTENSIONS
        | _GLTF_EXTENSIONS
        | _VRML_EXTENSIONS
        | _OBJ_EXTENSIONS
        | _BREP_EXTENSIONS
    )
    raise ValueError(
        f"Unsupported file format '{ext}'. Supported: {', '.join(supported)}"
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
        file_name=header.file_name or path.name,
        file_path=str(path.resolve()) if path.exists() else None,
        file_size_bytes=file_size,
        step_schema=header.file_schema,
        authoring_system=header.authoring_system,
        preprocessor_version=header.preprocessor_version,
        export_date=header.export_date,
        author=header.author,
        organization=header.organization,
        units="mm",
    )
    assembly.file_metadata = file_metadata
    assembly.model_summary = compute_model_summary(assembly)

    # Propagate model_summary to first child when it's the top assembly (single top-level node)
    if len(assembly.nodes) == 1 and isinstance(assembly.nodes[0], Assembly):
        assembly.nodes[0].model_summary = assembly.model_summary


def _load_iges_as_assembly(
    file_path: str | Path,
    config: CadConfig,
    heal_prompt: Callable[[IGESTopologyStats], bool] | None = None,
    progress: Callable[[str], None] | None = None,
) -> Assembly:
    """Load an IGES file and build an Assembly.

    1. Analyse topology of raw XCAF shapes (no modification).
    2. If only solids → import directly without healing.
    3. If faces or open shells found → ask user via heal_prompt callback.
    4. If user says yes → run full healing pipeline.
    5. If user says no → import raw (no healing).
    """
    path = Path(file_path)
    if progress is not None:
        progress("Reading IGES file\u2026")
    doc, shape_tool, color_tool = load_iges_xcaf(file_path)

    if progress is not None:
        progress("Analyzing geometry\u2026")
    topo = analyze_iges_topology(shape_tool)
    _log.info(
        "IGES topology: %d solids, %d open shells, %d faces",
        topo.n_solids, topo.n_open_shells, topo.n_loose_faces,
    )

    do_heal = False
    if topo.needs_healing and heal_prompt is not None:
        do_heal = heal_prompt(topo)

    if do_heal:
        if progress is not None:
            progress("Healing geometry (this may take a moment)\u2026")
        bodies, body_face_colors, body_topologies, stats = load_iges_healed_bodies(file_path)
    else:
        if progress is not None:
            progress("Importing geometry\u2026")
        bodies, body_face_colors, body_topologies, stats = load_iges_raw_bodies(
            doc, shape_tool, color_tool, file_path,
        )

    if not bodies:
        raise ValueError(f"No geometry found in IGES file: {file_path}")

    _TOPOLOGY_LABELS = {
        BodyTopology.SOLID: "body",
        BodyTopology.OPEN_SHELL: "Open shell",
        BodyTopology.FACE: "Face",
    }
    nodes: list[ComponentInstance | Assembly] = []
    single_body = len(bodies) == 1
    counters: dict[BodyTopology, int] = {}
    total_bodies = len(bodies)

    t_parts = time.perf_counter()
    for idx, (body, colors, topology) in enumerate(
        zip(bodies, body_face_colors, body_topologies), 1,
    ):
        if progress is not None:
            progress(f"Processing part {idx} of {total_bodies}\u2026")
        counters[topology] = counters.get(topology, 0) + 1
        label = _TOPOLOGY_LABELS.get(topology, "Part")
        name = path.stem if single_body else f"{label} {counters[topology]}"
        part = build_part_from_shape(body, name=name, face_colors=colors)
        part = part.model_copy(
            update={
                "metadata": part.metadata.model_copy(
                    update={
                        "name": name,
                        "topology": topology,
                        "watertight": WatertightStatus.YES if topology == BodyTopology.SOLID else WatertightStatus.NO,
                    }
                )
            }
        )
        nodes.append(ComponentInstance(name=name, part=part))

    t_after_parts = time.perf_counter()
    _log.info(
        "Import timing (IGES): build_part_from_shape_loop=%.3fs parts=%d",
        t_after_parts - t_parts,
        total_bodies,
    )

    if progress is not None:
        progress("Finalizing import\u2026")
    assembly = Assembly(name=path.stem, nodes=nodes)
    t_meta0 = time.perf_counter()
    _attach_iges_metadata(assembly, path)
    _log.info("Import timing (IGES): finalize_metadata=%.3fs", time.perf_counter() - t_meta0)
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


def _attach_mesh_metadata(assembly: Assembly, path: Path, schema: str) -> None:
    """Attach minimal file metadata and model summary for mesh-only formats.

    Mesh formats (STL / glTF / VRML) carry no rich header — no author,
    no originating system beyond the format name, no explicit units.
    We still populate ``file_metadata`` with file name / size so the
    properties panel has something to show, and tag ``step_schema`` with
    the format label (``"STL"`` / ``"glTF"`` / ``"VRML"``) so downstream
    code can recognise the mesh-only source.
    """
    file_size = path.stat().st_size if path.exists() else None
    assembly.file_metadata = FileMetadata(
        file_name=path.name,
        file_path=str(path.resolve()) if path.exists() else None,
        file_size_bytes=file_size,
        step_schema=schema,
        units="mm",
    )
    assembly.model_summary = compute_model_summary(assembly)
