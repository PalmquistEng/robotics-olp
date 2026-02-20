"""
IGES file loading via Open CASCADE.

IGES has no reliable assembly structure, so all geometry is returned as a single
sewn shape.  The caller wraps it in a synthetic Assembly with one ComponentInstance.

Primary entry point:
  - load_iges_shape: read + sew → TopoDS_Shape
"""

from __future__ import annotations

import logging
from pathlib import Path

from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.IGESControl import IGESControl_Reader
from OCC.Core.TopoDS import TopoDS_Shape

_log = logging.getLogger(__name__)

_SEWING_TOLERANCE = 1e-6


def _resolve_path(file_path: str | Path) -> Path:
    """Normalize and resolve a file path, stripping whitespace/quotes."""
    raw = str(file_path).strip().strip('"').strip("'")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"IGES file not found: {path}")
    return path


def _sew_shape(shape: TopoDS_Shape, tolerance: float = _SEWING_TOLERANCE) -> TopoDS_Shape:
    """Sew loose surfaces/shells into closed solids where possible.

    IGES files often contain unsewn faces; without sewing, volume computation
    and face adjacency analysis will fail.
    """
    sewing = BRepBuilderAPI_Sewing(tolerance)
    sewing.Add(shape)
    sewing.Perform()
    return sewing.SewedShape()


def load_iges_shape(file_path: str | Path) -> TopoDS_Shape:
    """Read an IGES file and return a sewn TopoDS_Shape.

    Raises ``RuntimeError`` if the IGES reader cannot parse the file and
    ``ValueError`` if the result is a null shape.
    """
    path = _resolve_path(file_path)

    reader = IGESControl_Reader()
    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read IGES file: {path} (status={status})")

    reader.TransferRoots()
    shape = reader.OneShape()

    if shape.IsNull():
        raise ValueError(f"IGES file produced null shape: {path}")

    _log.info("IGES loaded, sewing surfaces …")
    sewn = _sew_shape(shape)
    if sewn.IsNull():
        _log.warning("Sewing produced null shape; using original")
        return shape

    return sewn
