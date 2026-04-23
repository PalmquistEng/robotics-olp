"""
VRML (.wrl / .vrml) file loading via Open CASCADE's XCAF mesh reader.

OCC's ``VrmlAPI_CafReader`` handles VRML97 / VRML 2.0 import into the
same XCAF document we use for STEP and glTF. Like glTF, VRML is a
mesh-only format, so the same surfaceless-face considerations apply —
faces have no parametric surface, and the triangulations need crease-
aware per-node normals to avoid flat per-triangle shading in the AIS
renderer.

Notes for callers:

* Only scene geometry ends up in the XCAF document; lighting and
  cameras from the VRML file are ignored (we already have our own).
* Materials map to flat base colors — VRML's shininess / emissive
  properties aren't (yet) carried through; we use the diffuse color.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from OCC.Core.Message import Message_ProgressRange
from OCC.Core.RWMesh import RWMesh_CoordinateSystem_Zup
from OCC.Core.TDF import TDF_LabelSequence
from OCC.Core.TDocStd import TDocStd_Document
from OCC.Core.VrmlAPI import VrmlAPI_CafReader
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
        raise FileNotFoundError(f"VRML file not found: {path}")
    return path


def load_vrml_as_assembly(
    file_path: str | Path,
    progress: Callable[[str], None] | None = None,
) -> Assembly:
    """Read a ``.wrl`` / ``.vrml`` file and return an :class:`Assembly`.

    The XCAF pipeline preserves the scene hierarchy from the VRML
    ``Transform`` / ``Group`` nodes and the diffuse base color of each
    ``Material``.

    Raises :class:`FileNotFoundError` if the path doesn't exist and
    :class:`ValueError` if the reader fails or produces no shapes.
    """
    path = _resolve_path(file_path)

    if progress is not None:
        progress("Reading VRML file\u2026")

    doc = TDocStd_Document("pythonocc-doc")
    shape_tool = XCAFDoc_DocumentTool.ShapeTool(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool(doc.Main())

    reader = VrmlAPI_CafReader()
    reader.SetDocument(doc)
    # VRML97 conventionally authored Y-up; match our STEP/IGES/glTF
    # world by having OCC swap axes on the way in.
    reader.SetSystemCoordinateSystem(RWMesh_CoordinateSystem_Zup)
    reader.SetFillIncompleteDocument(True)

    ok = reader.Perform(str(path), Message_ProgressRange())
    if not ok:
        raise ValueError(f"Failed to read VRML file: {path}")

    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)
    if labels.Length() == 0:
        raise ValueError(f"VRML file has no geometry: {path}")

    # Use SingleShape() — same reasoning as in gltf.py: walking free
    # labels misses faces nested inside XCAF instance references for
    # many real-world VRML exporters, leaving the mesh flat-shaded.
    if progress is not None:
        progress("Computing smooth normals\u2026")
    all_geometry = reader.SingleShape()
    total_smoothed = smooth_faces_in_shape(all_geometry)
    _log.info(
        "VRML: %d free-shape root(s), %d mesh face(s) smoothed (%s)",
        labels.Length(), total_smoothed, path.name,
    )

    if progress is not None:
        progress("Analyzing geometry\u2026")
    return build_assembly_from_xcaf(shape_tool, color_tool, progress=progress)
