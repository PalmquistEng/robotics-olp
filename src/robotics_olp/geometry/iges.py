"""
IGES file loading via Open CASCADE XCAF (color-aware) with full healing.

Primary entry points:
  - load_iges_healed_bodies: load, heal (sew → ShapeFix → solid), return
    individual bodies with per-face colors.  This is the main entry for the
    model loader.
  - load_iges_xcaf: (low-level) read IGES into XCAF document.

Healing pipeline (standard OpenCascade approach):
  1. Load XCAF for color metadata (IGES entity 314)
  2. Sew all free shapes (BRepBuilderAPI_Sewing — merges coincident edges)
  3. ShapeFix_Shape — fixes face/wire orientation, edge tolerances
  4. Upgrade closed shells to solids (BRepBuilderAPI_MakeSolid)
     — guarantees outward normals via positive volume
  5. Mesh and map pre-heal face colors by UV-midpoint proximity

IGES has no reliable assembly structure.  If the healing pipeline produces
multiple bodies (solids / open shells), the model loader creates an artificial
assembly to give users some structure.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.GProp import GProp_GProps
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.IGESCAFControl import IGESCAFControl_Reader
from OCC.Core.Quantity import Quantity_ColorRGBA, Quantity_TOC_sRGB
from OCC.Core.ShapeFix import ShapeFix_Shape
from OCC.Core.TDF import TDF_LabelSequence
from OCC.Core.TDocStd import TDocStd_Document
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_VERTEX
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Shape, topods
from OCC.Core.XCAFDoc import XCAFDoc_DocumentTool
from OCC.Core.XCAFPrs import XCAFPrs_IndexedDataMapOfShapeStyle, xcafprs

from robotics_olp.core_types import ColorRGBA

if TYPE_CHECKING:
    from OCC.Core.XCAFDoc import XCAFDoc_ColorTool, XCAFDoc_ShapeTool

_log = logging.getLogger(__name__)

_DEFAULT_SEWING_TOLERANCE = 1e-3


@dataclass
class HealingStats:
    """Topology statistics from the IGES healing pipeline."""

    n_solids: int = 0
    n_open_shells: int = 0
    n_loose_faces: int = 0

    @property
    def is_watertight(self) -> bool:
        return self.n_solids > 0 and self.n_open_shells == 0 and self.n_loose_faces == 0

    @property
    def topology_label(self) -> str:
        if self.is_watertight:
            return "solid"
        if self.n_solids > 0:
            return "mixed (solid + open shell)"
        return "open shell"


def _resolve_path(file_path: str | Path) -> Path:
    """Normalize and resolve a file path, stripping whitespace/quotes."""
    raw = str(file_path).strip().strip('"').strip("'")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"IGES file not found: {path}")
    return path


def load_iges_xcaf(
    file_path: str | Path,
) -> tuple[TDocStd_Document, "XCAFDoc_ShapeTool", "XCAFDoc_ColorTool"]:
    """
    Load an IGES file into an XCAF document with color support.

    Uses IGESCAFControl_Reader which transfers IGES entity 314 (Color Definition)
    into XCAFDoc color labels, accessible via XCAFPrs::CollectStyleSettings.

    Returns (doc, shape_tool, color_tool) for downstream traversal.
    """
    path = _resolve_path(file_path)

    doc = TDocStd_Document("pythonocc-doc")
    shape_tool = XCAFDoc_DocumentTool.ShapeTool(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool(doc.Main())

    reader = IGESCAFControl_Reader()
    reader.SetColorMode(True)
    reader.SetNameMode(True)
    reader.SetLayerMode(True)

    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read IGES file: {path} (status={status})")

    reader.Transfer(doc)

    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)
    if labels.Length() == 0:
        raise ValueError(f"XCAF document has no shapes after transfer: {path}")

    return doc, shape_tool, color_tool


# ---------------------------------------------------------------------------
# Color extraction helpers
# ---------------------------------------------------------------------------

def _rgba_from_occ(c: Quantity_ColorRGBA) -> ColorRGBA:
    """Convert OCC Quantity_ColorRGBA to plain sRGB RGBA tuple."""
    rgb = c.GetRGB()
    r, g, b = rgb.Values(Quantity_TOC_sRGB)
    return (r, g, b, c.Alpha())


def _collect_styled_face_colors(label: object) -> dict[int, ColorRGBA]:
    """Extract face-hash → color map from a label's CollectStyleSettings."""
    settings = XCAFPrs_IndexedDataMapOfShapeStyle()
    try:
        xcafprs.CollectStyleSettings(label, TopLoc_Location(), settings)
    except Exception:
        return {}

    colors: dict[int, ColorRGBA] = {}
    for i in range(1, settings.Size() + 1):
        styled = settings.FindKey(i)
        style = settings.FindFromIndex(i)
        if not style.IsSetColorSurf() and not style.IsSetColorCurv():
            continue
        if style.IsSetColorSurf():
            c = style.GetColorSurfRGBA()
        else:
            c = Quantity_ColorRGBA(style.GetColorCurv(), 1.0)
        rgba = _rgba_from_occ(c)

        exp = TopExp_Explorer(styled, TopAbs_FACE)
        while exp.More():
            f = topods.Face(exp.Current())
            colors[hash(f.Located(TopLoc_Location()))] = rgba
            exp.Next()

    return colors


def _face_midpoint_3d(
    face: TopoDS_Shape,
) -> tuple[float, float, float] | None:
    """Compute 3D point at the UV centre of a face (includes Location transform)."""
    try:
        surf = BRepAdaptor_Surface(face)
        u = (surf.FirstUParameter() + surf.LastUParameter()) / 2
        v = (surf.FirstVParameter() + surf.LastVParameter()) / 2
        pnt = surf.Value(u, v)
        return (pnt.X(), pnt.Y(), pnt.Z())
    except Exception:
        return None


def _map_colors_by_midpoint(
    shape: TopoDS_Shape,
    pre_heal_data: list[tuple[tuple[float, float, float], ColorRGBA | None]],
) -> list[ColorRGBA | None]:
    """Assign colors to faces in *shape* by nearest-midpoint match to pre-heal data."""
    if not pre_heal_data:
        return []

    pre_points = np.array([p for p, _ in pre_heal_data], dtype=np.float64)
    pre_colors = [c for _, c in pre_heal_data]

    face_colors: list[ColorRGBA | None] = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = topods.Face(exp.Current())
        mid = _face_midpoint_3d(face)
        if mid is not None:
            diffs = pre_points - np.array(mid, dtype=np.float64)
            dists_sq = np.sum(diffs * diffs, axis=1)
            idx = int(np.argmin(dists_sq))
            face_colors.append(pre_colors[idx] if dists_sq[idx] < 1.0 else None)
        else:
            face_colors.append(None)
        exp.Next()

    return face_colors


# ---------------------------------------------------------------------------
# Healing: ShapeFix + solid building
# ---------------------------------------------------------------------------

def _try_make_solid(shell: TopoDS_Shape) -> TopoDS_Shape | None:
    """Try to build a correctly oriented solid from a shell.

    Returns the solid (with guaranteed outward normals via positive volume)
    or None if the shell is open or degenerate.
    """
    try:
        maker = BRepBuilderAPI_MakeSolid(topods.Shell(shell))
        if not maker.IsDone():
            return None
        solid = maker.Solid()

        gp = GProp_GProps()
        brepgprop.VolumeProperties(solid, gp)
        vol = gp.Mass()

        if abs(vol) < 1e-10:
            return None

        if vol < 0:
            solid.Reverse()

        return solid
    except Exception:
        return None


def _heal_shape(
    sewn: TopoDS_Shape,
) -> tuple[TopoDS_Shape, list[TopoDS_Shape], HealingStats]:
    """Run ShapeFix, then upgrade closed shells to solids.

    ShapeFix corrects face/wire orientation and edge tolerances.
    For each closed shell, BRepBuilderAPI_MakeSolid builds a solid whose
    volume sign guarantees outward-pointing normals.
    Open shells and loose faces are kept as-is.

    Returns ``(compound, bodies, stats)`` where *bodies* is the list of
    individual solids, open shells, and (if any) a compound of loose faces.
    """
    fixer = ShapeFix_Shape(sewn)
    fixer.Perform()
    fixed = fixer.Shape()

    builder = BRep_Builder()
    result = TopoDS_Compound()
    builder.MakeCompound(result)

    stats = HealingStats()
    bodies: list[TopoDS_Shape] = []

    shell_faces: list[TopoDS_Shape] = []

    exp = TopExp_Explorer(fixed, TopAbs_SHELL)
    while exp.More():
        shell = topods.Shell(exp.Current())

        fe = TopExp_Explorer(shell, TopAbs_FACE)
        while fe.More():
            shell_faces.append(fe.Current())
            fe.Next()

        solid = _try_make_solid(shell)
        if solid is not None:
            builder.Add(result, solid)
            bodies.append(solid)
            stats.n_solids += 1
        else:
            builder.Add(result, shell)
            bodies.append(shell)
            stats.n_open_shells += 1

        exp.Next()

    # Loose faces not part of any shell (uses IsSame for reliable comparison)
    loose: list[TopoDS_Shape] = []
    exp = TopExp_Explorer(fixed, TopAbs_FACE)
    while exp.More():
        face = exp.Current()
        if not any(face.IsSame(sf) for sf in shell_faces):
            builder.Add(result, face)
            loose.append(face)
            stats.n_loose_faces += 1
        exp.Next()

    if loose:
        loose_compound = TopoDS_Compound()
        lb = BRep_Builder()
        lb.MakeCompound(loose_compound)
        for f in loose:
            lb.Add(loose_compound, f)
        bodies.append(loose_compound)

    return result, bodies, stats


# ---------------------------------------------------------------------------
# Public: load + heal
# ---------------------------------------------------------------------------

def load_iges_healed_bodies(
    file_path: str | Path,
    *,
    linear_deflection: float = 0.1,
    sewing_tolerance: float = _DEFAULT_SEWING_TOLERANCE,
) -> tuple[list[TopoDS_Shape], list[list[ColorRGBA | None]], HealingStats]:
    """Load an IGES file, sew + heal, and return individual bodies.

    Returns ``(bodies, body_face_colors, stats)`` where:
      - *bodies* is a list of individual solids, open shells, and (if any)
        a compound of loose faces
      - *body_face_colors[i]* is aligned with
        ``TopExp_Explorer(bodies[i], TopAbs_FACE)`` order
      - *stats* has topology counts (solids, open shells, loose faces)

    If the healing pipeline produces a single body, the caller should treat
    it as a single Part.  If multiple bodies are produced, the caller should
    wrap them in an artificial Assembly.

    Healing pipeline:
      1. Load XCAF for color metadata (IGES entity 314)
      2. Collect face colors from all free shapes via CollectStyleSettings
      3. Sew all shapes (BRepBuilderAPI_Sewing with proper config)
      4. ShapeFix_Shape — fixes face/wire orientation, edge tolerances
      5. Upgrade closed shells to solids (outward normals via positive volume)
      6. Mesh the compound (all bodies share the triangulation)
      7. Map pre-heal face colors to post-heal faces by UV-midpoint proximity,
         separately for each body
    """
    doc, shape_tool, color_tool = load_iges_xcaf(file_path)

    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)

    # Phase 1: Collect face colors + midpoints, add shapes to sewing
    sewing = BRepBuilderAPI_Sewing(sewing_tolerance)
    sewing.SetFaceMode(True)
    sewing.SetFloatingEdgesMode(True)
    sewing.SetNonManifoldMode(False)

    pre_heal_data: list[tuple[tuple[float, float, float], ColorRGBA | None]] = []

    for i in range(1, labels.Length() + 1):
        label = labels.Value(i)
        shape = shape_tool.GetShape(label)
        if shape.IsNull():
            continue

        sewing.Add(shape)

        styled_colors = _collect_styled_face_colors(label)

        exp = TopExp_Explorer(shape, TopAbs_FACE)
        while exp.More():
            face = topods.Face(exp.Current())
            key = hash(face.Located(TopLoc_Location()))
            color = styled_colors.get(key)
            mid = _face_midpoint_3d(face)
            if mid is not None:
                pre_heal_data.append((mid, color))
            exp.Next()

    # Phase 2: Sew
    sewing.Perform()
    sewn = sewing.SewedShape()

    if sewn.IsNull():
        raise ValueError(f"Sewing produced null shape for: {file_path}")

    # Phase 3: Heal (ShapeFix + solid building)
    compound, bodies, stats = _heal_shape(sewn)

    _log.info(
        "IGES healed %d free shapes (%d faces) → %d solids, %d open shells, "
        "%d loose faces → %d bodies",
        labels.Length(),
        len(pre_heal_data),
        stats.n_solids,
        stats.n_open_shells,
        stats.n_loose_faces,
        len(bodies),
    )

    # Phase 4: Mesh the compound (triangulates all sub-shapes in one pass)
    BRepMesh_IncrementalMesh(compound, linear_deflection)

    # Phase 5: Map colors per body
    body_face_colors = [
        _map_colors_by_midpoint(body, pre_heal_data) for body in bodies
    ]

    return bodies, body_face_colors, stats
