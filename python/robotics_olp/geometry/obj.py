"""
Wavefront OBJ (.obj) file loading via Open CASCADE's XCAF mesh reader.

OCC ships ``RWObj_CafReader`` which reads ``.obj`` files (plus their
optional ``.mtl`` material sidecar, resolved automatically from the same
directory) into the XCAF document format we already use for STEP and
glTF. That gives us the full :func:`build_assembly_from_xcaf` pipeline
— object groups become child instances, material ``Kd`` diffuse colors
become per-instance colors — without writing any parser code.

Like glTF / VRML this is a mesh-only format:

* Faces are *surfaceless* — picking, measurement, and shading all rely
  on the triangulation alone. B-rep-level edge / radius measurements
  aren't available.
* Per-node normals are rebuilt with crease-aware smoothing (see
  :mod:`robotics_olp.geometry.mesh_smoothing`); without that pass the
  AIS renderer would fall back to flat per-triangle shading.

Note on units: the OBJ format has no unit declaration. We leave the
reader at its default (no scaling) and tag the metadata as ``mm`` like
the other mesh formats — rescale in a downstream tool if the source
file was authored in meters or inches.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from OCC.Core.Message import Message_ProgressRange
from OCC.Core.RWMesh import RWMesh_CoordinateSystem_Zup
from OCC.Core.RWObj import RWObj_CafReader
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
        raise FileNotFoundError(f"OBJ file not found: {path}")
    return path


def load_obj_as_assembly(
    file_path: str | Path,
    progress: Callable[[str], None] | None = None,
) -> Assembly:
    """Read a ``.obj`` file and return an :class:`Assembly`.

    Groups in the OBJ file map to child :class:`ComponentInstance`
    nodes; ``.mtl`` material diffuse colors become per-instance
    colors through the XCAF pipeline.

    Raises :class:`FileNotFoundError` if the path doesn't exist and
    :class:`ValueError` if the reader fails or produces no shapes.
    """
    path = _resolve_path(file_path)

    if progress is not None:
        progress("Reading OBJ file\u2026")

    doc = TDocStd_Document("pythonocc-doc")
    shape_tool = XCAFDoc_DocumentTool.ShapeTool(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool(doc.Main())

    reader = RWObj_CafReader()
    reader.SetDocument(doc)
    # OBJ conventionally authored Y-up; have OCC swap to our Z-up world
    # so imports sit upright alongside STEP / IGES / glTF content.
    reader.SetSystemCoordinateSystem(RWMesh_CoordinateSystem_Zup)
    # Prefer a partial import over a hard fail when material sidecars
    # or texture images are missing — the user should still see the
    # geometry even if the .mtl is not shipped alongside the .obj.
    reader.SetFillIncompleteDocument(True)

    ok = reader.Perform(str(path), Message_ProgressRange())
    if not ok:
        raise ValueError(f"Failed to read OBJ file: {path}")

    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)
    if labels.Length() == 0:
        raise ValueError(f"OBJ file has no geometry: {path}")

    # SingleShape() is the reader's "everything flattened" accessor and
    # avoids the instance-face visibility issues that walking free
    # labels individually can hit in complex XCAF layouts. The
    # deduplication inside smooth_faces_in_shape keeps cost linear in
    # unique faces even when a prototype is reused N times.
    if progress is not None:
        progress("Computing smooth normals\u2026")
    all_geometry = reader.SingleShape()
    total_smoothed = smooth_faces_in_shape(all_geometry)
    _log.info(
        "OBJ: %d free-shape root(s), %d mesh face(s) smoothed (%s)",
        labels.Length(), total_smoothed, path.name,
    )

    if progress is not None:
        progress("Analyzing geometry\u2026")
    return build_assembly_from_xcaf(shape_tool, color_tool, progress=progress)
