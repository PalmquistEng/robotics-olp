"""
Native OCC B-rep (``.brep``) file loading.

Module name is :mod:`native_brep` rather than :mod:`brep` because
``robotics_olp.geometry.brep`` is already the internal B-rep
extraction / tessellation subpackage — Python would let the directory
package shadow a sibling module file with the same name.

The B-rep format is Open CASCADE's own serialisation of a
``TopoDS_Shape``. Unlike STEP or IGES it carries no assembly
structure, no metadata, and no colors — just the raw topology and
geometry of a single shape (which may itself be a compound of many
solids).

That makes it trivial to load: :func:`BRepTools.Read` fills an empty
shape and we wrap the result as a single-part :class:`Assembly` the
same way we do for STL.

Use cases:

* Round-tripping OCC shapes between tools (``BRepTools.Write`` → share
  → ``BRepTools.Read``).
* Quick diagnostic dumps — the simplest way to persist exactly what a
  pipeline produced without any translation loss.
* Fixtures for tests and debugging.

Because the B-rep *usually* carries proper parametric surfaces, AIS
shades the imported shape from the surfaces directly and no mesh
smoothing is needed. If the author happened to persist a surfaceless
mesh-wrapping face (rare), the later :func:`smooth_faces_in_shape`
call will still produce crease-aware normals for it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepTools import breptools
from OCC.Core.TopoDS import TopoDS_Shape

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.geometry.build_part import build_part_from_shape
from robotics_olp.geometry.mesh_smoothing import smooth_faces_in_shape
from robotics_olp.geometry.tessellation import mesh_shape

_log = logging.getLogger(__name__)


def _resolve_path(file_path: str | Path) -> Path:
    """Normalize and resolve a file path, stripping whitespace/quotes."""
    raw = str(file_path).strip().strip('"').strip("'")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"BREP file not found: {path}")
    return path


def load_brep_as_assembly(
    file_path: str | Path,
    progress: Callable[[str], None] | None = None,
) -> Assembly:
    """Read a ``.brep`` file and return a single-part :class:`Assembly`.

    The shape may be a compound containing many solids — we don't
    split it, because .brep has no naming/attribution information that
    would let us produce meaningful per-part names. Users who need
    split parts should work in STEP instead.

    Raises :class:`FileNotFoundError` if the path doesn't exist and
    :class:`ValueError` if the reader fails or returns an empty shape.
    """
    path = _resolve_path(file_path)
    if progress is not None:
        progress("Reading BREP file\u2026")

    shape = TopoDS_Shape()
    ok = breptools.Read(shape, str(path), BRep_Builder())
    if not ok or shape.IsNull():
        raise ValueError(f"Failed to read BREP file: {path}")

    # .brep files written with BRepTools.Write do not persist
    # triangulation by default — they store only topology + parametric
    # surfaces. Tessellate here so build_part_from_shape's per-face
    # mesh reader finds data; without this the resulting part has
    # zero triangles and renders as anchors/edges only.
    if progress is not None:
        progress("Meshing shape\u2026")
    mesh_shape(shape)

    # Only smooths surfaceless mesh-wrapped faces; faces with real
    # parametric surfaces don't need it (OCC's per-face normals from
    # the surface UV parametrisation already shade smoothly).
    if progress is not None:
        progress("Computing smooth normals\u2026")
    smooth_faces_in_shape(shape)

    if progress is not None:
        progress("Processing geometry\u2026")
    name = path.stem
    part = build_part_from_shape(shape, name=name)
    node = ComponentInstance(name=name, part=part)

    _log.info("Loaded BREP: %s (shape type=%d)", path.name, shape.ShapeType())
    return Assembly(name=name, nodes=[node])
