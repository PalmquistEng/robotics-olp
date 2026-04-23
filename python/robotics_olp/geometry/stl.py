"""
STL file loading via Open CASCADE (mesh-only).

Unlike STEP / IGES, an STL file carries no B-rep topology: there are no
parametric surfaces, analytic edges, or vertices — just a bag of triangles.
We read the triangulation with OCC's ``rwstl`` reader and wrap it in a
single :class:`TopoDS_Face` whose only content is that triangulation. That
lets the rest of the pipeline (``extract_brep`` / ``tessellate`` / AIS
display) treat the STL the same way as any other shape.

Consequences of the mesh-only nature that callers should be aware of:

* Only one "face" exists — the wrapping face — so face-level picking
  can't distinguish regions.
* There are no parametric edges or vertices, so edge / radius / length
  measurements from B-rep topology aren't available. 3D point-to-point
  measurements on mesh vertices still work.
* No per-face colors (the standard STL format has no color channel).
  The part renders in the fallback grey.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from OCC.Core.BRep import BRep_Builder
from OCC.Core.RWStl import rwstl
from OCC.Core.TopoDS import TopoDS_Face

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.geometry.build_part import build_part_from_shape
from robotics_olp.geometry.mesh_smoothing import smooth_triangulation_with_creases

_log = logging.getLogger(__name__)


def _resolve_path(file_path: str | Path) -> Path:
    """Normalize and resolve a file path, stripping whitespace/quotes."""
    raw = str(file_path).strip().strip('"').strip("'")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"STL file not found: {path}")
    return path


def load_stl_as_assembly(
    file_path: str | Path,
    progress: Callable[[str], None] | None = None,
) -> Assembly:
    """Read an STL file and return an :class:`Assembly` with a single mesh Part.

    Handles both ASCII and binary STL — ``rwstl.ReadFile`` auto-detects.
    Raises :class:`FileNotFoundError` if the path doesn't exist and
    :class:`ValueError` if the reader returns no triangles.

    Per-node normals are pre-computed with crease-aware smoothing (see
    :func:`smooth_triangulation_with_creases`) so the AIS renderer shades
    the mesh smoothly across curved surfaces while keeping sharp
    mechanical edges crisp — without that step every triangle would be
    visibly faceted.
    """
    path = _resolve_path(file_path)
    if progress is not None:
        progress("Reading STL file\u2026")

    triangulation = rwstl.ReadFile(str(path))
    if triangulation is None or triangulation.NbTriangles() == 0:
        raise ValueError(f"STL file has no triangles: {path}")

    _log.info(
        "Loaded STL: %d nodes, %d triangles (%s)",
        triangulation.NbNodes(), triangulation.NbTriangles(), path.name,
    )

    if progress is not None:
        progress("Computing smooth normals\u2026")
    triangulation = smooth_triangulation_with_creases(triangulation)

    # Wrap the triangulation in a surfaceless face so the rest of the
    # viewer pipeline (which expects a TopoDS_Shape) can consume it.
    # BRep_Tool.Triangulation(face, loc) then returns this same object
    # in downstream tessellation.
    builder = BRep_Builder()
    face = TopoDS_Face()
    builder.MakeFace(face, triangulation)

    if progress is not None:
        progress("Processing geometry\u2026")
    name = path.stem
    part = build_part_from_shape(face, name=name)
    node = ComponentInstance(name=name, part=part)
    return Assembly(name=name, nodes=[node])
