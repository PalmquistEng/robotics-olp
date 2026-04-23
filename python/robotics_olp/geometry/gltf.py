"""
glTF / GLB file loading via Open CASCADE's XCAF mesh reader.

Open CASCADE ships ``RWGltf_CafReader`` which reads ``.gltf`` (JSON + external
buffers) and ``.glb`` (self-contained binary) into the same XCAF document
format we already use for STEP. That means the existing
:func:`build_assembly_from_xcaf` handles hierarchy, instance transforms,
and per-node materials / colors *for free*.

Consequences of the mesh-only nature:

* Faces are *surfaceless* — only a :class:`Poly_Triangulation` sits
  behind each face, no parametric geometry. B-rep-level measurements
  (radius / length / full edge topology) aren't available. 3D point-to-
  point and mesh-vertex picks still work.
* Every triangulation is smoothed with crease-aware per-node normals
  before it reaches the viewer; without that pass the AIS renderer
  would fall back to flat per-triangle shading and every triangle edge
  would be visible (see :mod:`robotics_olp.geometry.mesh_smoothing`).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from OCC.Core.Message import Message_ProgressRange
from OCC.Core.RWGltf import RWGltf_CafReader
from OCC.Core.RWMesh import RWMesh_CoordinateSystem_Zup
from OCC.Core.TDF import TDF_LabelSequence
from OCC.Core.TDocStd import TDocStd_Document
from OCC.Core.XCAFDoc import XCAFDoc_DocumentTool

from robotics_olp.domain.model.assembly import Assembly
from robotics_olp.geometry.build_assembly import build_assembly_from_xcaf
from robotics_olp.geometry.mesh_smoothing import smooth_faces_in_shape

_log = logging.getLogger(__name__)


def _resolve_path(file_path: str | Path) -> Path:
    """Normalize and resolve a file path, stripping whitespace/quotes."""
    raw = str(file_path).strip().strip('"').strip("'")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"glTF file not found: {path}")
    return path


def load_gltf_as_assembly(
    file_path: str | Path,
    progress: Callable[[str], None] | None = None,
) -> Assembly:
    """Read a ``.gltf`` / ``.glb`` file and return an :class:`Assembly`.

    Hierarchy, instance transforms, and PBR base colors are preserved
    through the XCAF pipeline. glTF's native coordinate system is
    Y-up; we force the reader's *system* coordinate system to Z-up so
    imported content sits upright next to our STEP / IGES imports
    (OCC handles the swap internally).

    Raises :class:`FileNotFoundError` if the path doesn't exist and
    :class:`ValueError` if the reader fails or produces no shapes.
    """
    path = _resolve_path(file_path)

    if progress is not None:
        progress("Reading glTF file\u2026")

    doc = TDocStd_Document("pythonocc-doc")
    shape_tool = XCAFDoc_DocumentTool.ShapeTool(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool(doc.Main())

    reader = RWGltf_CafReader()
    reader.SetDocument(doc)
    # OCC reader defaults to glTF's Y-up; our viewer is Z-up.
    reader.SetSystemCoordinateSystem(RWMesh_CoordinateSystem_Zup)
    # Parallel decoding for large glTF (helps .glb with many meshes).
    reader.SetParallel(True)
    # If a scene references external buffers / images that are missing,
    # prefer a partial import over hard-failing so the user at least sees
    # whatever geometry the reader managed to decode.
    reader.SetFillIncompleteDocument(True)

    ok = reader.Perform(str(path), Message_ProgressRange())
    if not ok:
        raise ValueError(f"Failed to read glTF file: {path}")

    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)
    if labels.Length() == 0:
        raise ValueError(f"glTF file has no geometry: {path}")

    # Use SingleShape() rather than walking free labels individually: for
    # assembly-style glTF the free label IS the assembly root, whose
    # GetShape() returns a compound that doesn't always expose the
    # instance faces to TopExp_Explorer. SingleShape is the reader's
    # explicit "everything flattened" accessor and is reliable across
    # all XCAF layouts. Deduplication inside smooth_faces_in_shape makes
    # it safe even when a prototype face is referenced by N instances.
    if progress is not None:
        progress("Computing smooth normals\u2026")
    all_geometry = reader.SingleShape()
    total_smoothed = smooth_faces_in_shape(all_geometry)
    _log.info(
        "glTF: %d free-shape root(s), %d mesh face(s) smoothed (%s)",
        labels.Length(), total_smoothed, path.name,
    )

    if progress is not None:
        progress("Analyzing geometry\u2026")
    return build_assembly_from_xcaf(shape_tool, color_tool, progress=progress)
