"""
IGES file loading via Open CASCADE XCAF (color-aware) with full healing.

Primary entry points:
  - load_iges_healed_bodies: load, heal per-cluster, return individual bodies
    with per-face colors.  This is the main entry for the model loader.
  - load_iges_xcaf: (low-level) read IGES into XCAF document.

Healing pipeline (professional IGES import approach):
  1. Load XCAF for color metadata (IGES entity 314)
  2. Collect all faces into a compound
  3. Build AAG (adjacency graph) from shared edges
  4. Split into connected face clusters
  5. Per cluster: sew → ShapeFix → solid building (outward normals via volume)
  6. Mesh and map pre-heal face colors by UV-midpoint proximity

Per-cluster sewing prevents cross-part sewing: faces from different logical
parts that are geometrically touching are never merged into the same shell.

IGES has no reliable assembly structure.  If the healing pipeline produces
multiple bodies, the model loader creates an artificial assembly.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.IGESCAFControl import IGESCAFControl_Reader
from OCC.Core.Quantity import Quantity_ColorRGBA, Quantity_TOC_sRGB
from OCC.Core.BRepCheck import BRepCheck_Shell, BRepCheck_NoError
from OCC.Core.ShapeFix import ShapeFix_Shape
from OCC.Core.TDF import TDF_LabelSequence
from OCC.Core.TDocStd import TDocStd_Document
from OCC.Core.TopAbs import TopAbs_COMPOUND, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Iterator, TopoDS_Shape, topods
from OCC.Core.XCAFDoc import XCAFDoc_DocumentTool
from OCC.Core.XCAFPrs import XCAFPrs_IndexedDataMapOfShapeStyle, xcafprs

from robotics_olp.core_types import ColorRGBA
from robotics_olp.domain.model.base import StrictBaseModel
from robotics_olp.domain.model.brep_model import BodyTopology
from robotics_olp.geometry.aag import build_aag, connected_components
from robotics_olp.geometry.tessellation import mesh_shape

if TYPE_CHECKING:
    from OCC.Core.XCAFDoc import XCAFDoc_ColorTool, XCAFDoc_ShapeTool

_log = logging.getLogger(__name__)

_DEFAULT_SEWING_TOLERANCE = 0.01


class HealingStats(StrictBaseModel):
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


class IGESTopologyStats(StrictBaseModel):
    """Pre-healing topology analysis of IGES free shapes (no modification)."""

    n_solids: int = 0
    n_open_shells: int = 0
    n_loose_faces: int = 0

    @property
    def needs_healing(self) -> bool:
        return self.n_open_shells > 0 or self.n_loose_faces > 0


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
# Topology analysis (fast, no modification)
# ---------------------------------------------------------------------------

def _accumulate_topology(shape: TopoDS_Shape, stats: IGESTopologyStats) -> None:
    """Recursively count topology types in shape; mutates stats."""
    st = shape.ShapeType()
    if st == TopAbs_SOLID:
        stats.n_solids += 1
    elif st == TopAbs_FACE:
        stats.n_loose_faces += 1
    elif st == TopAbs_SHELL:
        if _is_shell_closed(shape):
            stats.n_solids += 1
        else:
            stats.n_open_shells += 1
    elif st == TopAbs_COMPOUND:
        it = TopoDS_Iterator(shape)
        while it.More():
            _accumulate_topology(it.Value(), stats)
            it.Next()


def analyze_iges_topology(shape_tool: "XCAFDoc_ShapeTool") -> IGESTopologyStats:
    """Fast topology analysis of IGES free shapes (no modification, no healing)."""
    stats = IGESTopologyStats()
    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)
    for i in range(1, labels.Length() + 1):
        shape = shape_tool.GetShape(labels.Value(i))
        if shape.IsNull():
            continue
        _accumulate_topology(shape, stats)
    return stats


# ---------------------------------------------------------------------------
# Raw import (no healing)
# ---------------------------------------------------------------------------

def _decompose_into_bodies(shape: TopoDS_Shape) -> list[TopoDS_Shape]:
    """Recursively expand compounds into individual solids, shells, and faces."""
    st = shape.ShapeType()
    if st in (TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE):
        return [shape]
    if st == TopAbs_COMPOUND:
        bodies: list[TopoDS_Shape] = []
        it = TopoDS_Iterator(shape)
        while it.More():
            bodies.extend(_decompose_into_bodies(it.Value()))
            it.Next()
        return bodies
    return []


def load_iges_raw_bodies(
    doc: TDocStd_Document,
    shape_tool: "XCAFDoc_ShapeTool",
    color_tool: "XCAFDoc_ColorTool",
    file_path: str | Path,
) -> tuple[list[TopoDS_Shape], list[list[ColorRGBA | None]], list[BodyTopology], HealingStats]:
    """Load IGES bodies without healing. Compounds are decomposed into individual bodies."""
    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)

    styled_colors: dict[int, ColorRGBA] = {}
    raw_shapes: list[TopoDS_Shape] = []
    for i in range(1, labels.Length() + 1):
        label = labels.Value(i)
        shape = shape_tool.GetShape(label)
        if shape.IsNull():
            continue
        styled_colors.update(_collect_styled_face_colors(label))
        raw_shapes.append(shape)

    all_bodies: list[TopoDS_Shape] = []
    for shape in raw_shapes:
        all_bodies.extend(_decompose_into_bodies(shape))

    result_bodies: list[TopoDS_Shape] = []
    body_face_colors: list[list[ColorRGBA | None]] = []
    body_topologies: list[BodyTopology] = []
    stats = HealingStats()

    for body in all_bodies:
        if not TopExp_Explorer(body, TopAbs_FACE).More():
            continue
        mesh_shape(body)
        face_colors: list[ColorRGBA | None] = []
        exp = TopExp_Explorer(body, TopAbs_FACE)
        while exp.More():
            face = topods.Face(exp.Current())
            key = hash(face.Located(TopLoc_Location()))
            face_colors.append(styled_colors.get(key))
            exp.Next()
        result_bodies.append(body)
        body_face_colors.append(face_colors)
        topo = _body_topology_type(body)
        body_topologies.append(topo)
        if topo == BodyTopology.SOLID:
            stats.n_solids += 1
        elif topo == BodyTopology.OPEN_SHELL:
            stats.n_open_shells += 1
        else:
            stats.n_loose_faces += 1

    return result_bodies, body_face_colors, body_topologies, stats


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
    except RuntimeError:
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
    except RuntimeError:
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

def _is_shell_closed(shell: TopoDS_Shape) -> bool:
    """Check if a shell is topologically closed (every edge shared by exactly two faces)."""
    try:
        checker = BRepCheck_Shell(topods.Shell(shell))
        return checker.Closed() == BRepCheck_NoError
    except RuntimeError:
        return False


def _try_make_solid(shell: TopoDS_Shape) -> TopoDS_Shape | None:
    """Try to build a correctly oriented solid from a shell.

    Only attempts solid building if the shell is topologically closed.
    Returns the solid (with guaranteed outward normals via positive volume)
    or None if the shell is open or degenerate.
    """
    try:
        if not _is_shell_closed(shell):
            return None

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
    except RuntimeError:
        return None


def _body_topology_type(shape: TopoDS_Shape) -> BodyTopology:
    """Return BodyTopology for the given body."""
    st = shape.ShapeType()
    if st == TopAbs_SOLID:
        return BodyTopology.SOLID
    if st == TopAbs_SHELL:
        return BodyTopology.OPEN_SHELL
    if st == TopAbs_FACE:
        return BodyTopology.FACE
    if st == TopAbs_COMPOUND:
        exp = TopExp_Explorer(shape, TopAbs_FACE)
        if exp.More():
            return BodyTopology.FACE
    return BodyTopology.UNKNOWN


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
    sewing_tolerance: float = _DEFAULT_SEWING_TOLERANCE,
) -> tuple[list[TopoDS_Shape], list[list[ColorRGBA | None]], list[BodyTopology], HealingStats]:
    """Load an IGES file, sew per-cluster, heal, and return individual bodies.

    Returns ``(bodies, body_face_colors, body_topologies, stats)`` where:
      - *bodies* is a list of individual solids, open shells, and (if any)
        a compound of loose faces
      - *body_face_colors[i]* is aligned with
        ``TopExp_Explorer(bodies[i], TopAbs_FACE)`` order
      - *body_topologies[i]* is BodyTopology (SOLID, OPEN_SHELL, FACE) for bodies[i]
      - *stats* has topology counts (solids, open shells, loose faces)

    If the healing pipeline produces a single body, the caller should treat
    it as a single Part.  If multiple bodies are produced, the caller should
    wrap them in an artificial Assembly.

    Healing pipeline:
      1. Load XCAF for color metadata (IGES entity 314)
      2. Collect all free shapes into a compound
      3. Build AAG (adjacency graph) from shared edges
      4. Split into connected face clusters
      5. Per cluster: sew → ShapeFix → try solid building
      6. Mesh the result compound
      7. Map pre-heal face colors per body by UV-midpoint proximity
    """
    doc, shape_tool, color_tool = load_iges_xcaf(file_path)

    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)

    # Phase 1: Collect face colors + midpoints, gather all free shapes
    pre_heal_data: list[tuple[tuple[float, float, float], ColorRGBA | None]] = []
    all_compound = TopoDS_Compound()
    cb = BRep_Builder()
    cb.MakeCompound(all_compound)
    n_free_shapes = 0

    for i in range(1, labels.Length() + 1):
        label = labels.Value(i)
        shape = shape_tool.GetShape(label)
        if shape.IsNull():
            continue

        cb.Add(all_compound, shape)
        n_free_shapes += 1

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

    # Phase 2: Build AAG and split into connected face clusters
    # proximity_tolerance enables geometric matching for IGES loose surfaces
    # that have coincident boundary curves without shared topology.
    aag, face_index = build_aag(all_compound, proximity_tolerance=sewing_tolerance)
    clusters = connected_components(aag)

    cluster_sizes = sorted((len(c) for c in clusters), reverse=True)
    _log.info(
        "IGES: %d free shapes, %d faces → %d connected clusters "
        "(sizes: %s, tolerance=%.4f)",
        n_free_shapes,
        aag.face_count,
        len(clusters),
        ", ".join(str(s) for s in cluster_sizes[:10])
        + (" …" if len(cluster_sizes) > 10 else ""),
        sewing_tolerance,
    )

    # Phase 3: Per-cluster sewing + healing
    result_builder = BRep_Builder()
    result_compound = TopoDS_Compound()
    result_builder.MakeCompound(result_compound)

    all_bodies: list[TopoDS_Shape] = []
    stats = HealingStats()

    for cluster_fids in clusters:
        # Build a compound of this cluster's faces
        cluster_compound = TopoDS_Compound()
        ccb = BRep_Builder()
        ccb.MakeCompound(cluster_compound)
        for fid in cluster_fids:
            ccb.Add(cluster_compound, face_index.face_shape(fid))

        # Sew this cluster independently
        sewing = BRepBuilderAPI_Sewing(sewing_tolerance)
        sewing.SetFaceMode(True)
        sewing.SetFloatingEdgesMode(True)
        sewing.SetNonManifoldMode(False)
        sewing.Add(cluster_compound)
        sewing.Perform()
        sewn = sewing.SewedShape()

        if sewn.IsNull():
            _log.warning("Cluster sewing produced null shape (%d faces)", len(cluster_fids))
            continue

        # Heal: ShapeFix + solid building
        healed_compound, bodies, cluster_stats = _heal_shape(sewn)

        _log.debug(
            "Cluster (%d faces) → %d solids, %d open shells, %d loose faces",
            len(cluster_fids),
            cluster_stats.n_solids,
            cluster_stats.n_open_shells,
            cluster_stats.n_loose_faces,
        )

        stats.n_solids += cluster_stats.n_solids
        stats.n_open_shells += cluster_stats.n_open_shells
        stats.n_loose_faces += cluster_stats.n_loose_faces

        for body in bodies:
            result_builder.Add(result_compound, body)
            all_bodies.append(body)

    if not all_bodies:
        raise ValueError(f"Healing produced no bodies for: {file_path}")

    _log.info(
        "IGES healed %d clusters → %d solids, %d open shells, "
        "%d loose faces → %d bodies",
        len(clusters),
        stats.n_solids,
        stats.n_open_shells,
        stats.n_loose_faces,
        len(all_bodies),
    )

    # Phase 4: Mesh each body individually. Meshing the full compound
    # in one call (which we used to do) derives the linear deflection
    # from the *assembly* bounding box, so a 1 mm feature inside a
    # 1 m assembly inherits the 1 m-scale chord error and tessellates
    # far coarser than it should. Per-body meshing keeps deflection
    # proportional to each body's own size, matching what STEP does.
    for body in all_bodies:
        mesh_shape(body)

    # Phase 5: Map colors per body and compute per-body topology
    body_face_colors = [
        _map_colors_by_midpoint(body, pre_heal_data) for body in all_bodies
    ]
    body_topologies = [_body_topology_type(body) for body in all_bodies]

    return all_bodies, body_face_colors, body_topologies, stats
