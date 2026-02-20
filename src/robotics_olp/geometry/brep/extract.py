"""Extract mesh and edges from OCC shapes (assembly placements applied)."""

from __future__ import annotations

import logging

from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GeomAbs import (
    GeomAbs_BSplineCurve,
    GeomAbs_BSplineSurface,
    GeomAbs_BezierCurve,
    GeomAbs_BezierSurface,
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Ellipse,
    GeomAbs_Hyperbola,
    GeomAbs_Line,
    GeomAbs_OffsetCurve,
    GeomAbs_OffsetSurface,
    GeomAbs_OtherCurve,
    GeomAbs_OtherSurface,
    GeomAbs_Parabola,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Shape, topods

from robotics_olp.app.config.models import AdapterConfig
from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import BRepModel, Edge, Face, Vertex
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.domain.scene_model import EdgeData, MeshData
from robotics_olp.geometry.brep.tessellate import _compute_normals_from_triangles, tessellate

_log = logging.getLogger(__name__)

# -- Surface / curve type name tables ----------------------------------------

_SURFACE_TYPE_NAMES: dict[int, str] = {
    GeomAbs_Plane: "Plane",
    GeomAbs_Cylinder: "Cylinder",
    GeomAbs_Cone: "Cone",
    GeomAbs_Sphere: "Sphere",
    GeomAbs_Torus: "Torus",
    GeomAbs_BezierSurface: "Bezier",
    GeomAbs_BSplineSurface: "BSpline",
    GeomAbs_SurfaceOfRevolution: "Revolution",
    GeomAbs_SurfaceOfExtrusion: "Extrusion",
    GeomAbs_OffsetSurface: "Offset",
    GeomAbs_OtherSurface: "Other",
}

_CURVE_TYPE_NAMES: dict[int, str] = {
    GeomAbs_Line: "Line",
    GeomAbs_Circle: "Circle",
    GeomAbs_Ellipse: "Ellipse",
    GeomAbs_Hyperbola: "Hyperbola",
    GeomAbs_Parabola: "Parabola",
    GeomAbs_BezierCurve: "Bezier",
    GeomAbs_BSplineCurve: "BSpline",
    GeomAbs_OffsetCurve: "Offset",
    GeomAbs_OtherCurve: "Other",
}


def shape_to_mesh(shape: TopoDS_Shape) -> MeshData:
    """Extract triangulated mesh from an OCC shape (with assembly placements)."""
    vertices: list[Point3] = []
    triangles: list[tuple[int, int, int]] = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    vert_count = 0

    while exp.More():
        face = topods.Face(exp.Current())
        loc = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation(face, loc)
        reversed_ = face.Orientation() == TopAbs_REVERSED
        trsf = face.Location().Transformation()

        if triangulation:
            for i in range(1, triangulation.NbNodes() + 1):
                p = triangulation.Node(i)
                q = p.Transformed(trsf)
                vertices.append((q.X(), q.Y(), q.Z()))
            for i in range(1, triangulation.NbTriangles() + 1):
                tri = triangulation.Triangle(i)
                i1, i2, i3 = tri.Get()
                if reversed_:
                    triangles.append((vert_count + i1 - 1, vert_count + i3 - 1, vert_count + i2 - 1))
                else:
                    triangles.append((vert_count + i1 - 1, vert_count + i2 - 1, vert_count + i3 - 1))
            vert_count += triangulation.NbNodes()
        exp.Next()

    normals = _compute_normals_from_triangles(vertices, triangles)
    return MeshData(vertices=vertices, normals=normals, triangles=triangles)


def mesh_to_boundary_edges(mesh_data: MeshData) -> EdgeData:
    """Boundary edges from mesh (edges in exactly one triangle)."""
    vertices = mesh_data.vertices
    triangles = mesh_data.triangles
    edge_count: dict[tuple[int, int], int] = {}
    for i0, i1, i2 in triangles:
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (min(a, b), max(a, b))
            edge_count[key] = edge_count.get(key, 0) + 1
    polylines = [[vertices[a], vertices[b]] for (a, b), c in edge_count.items() if c == 1]
    return EdgeData(polylines=polylines)


def shape_to_edges(shape: TopoDS_Shape, config: AdapterConfig | None = None) -> EdgeData:
    """Extract B-rep edges as polylines."""
    cfg = config if config is not None else AdapterConfig()
    n = cfg.samples_per_edge

    polylines: list[list[Point3]] = []
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        edge = topods.Edge(exp.Current())
        trsf = edge.Location().Transformation()
        adaptor = BRepAdaptor_Curve(edge)
        first, last = adaptor.FirstParameter(), adaptor.LastParameter()
        step = (last - first) / max(1, n - 1)
        pts: list[Point3] = []
        for i in range(n):
            p = adaptor.Value(first + i * step)
            q = p.Transformed(trsf)
            pts.append((q.X(), q.Y(), q.Z()))
        polylines.append(pts)
        exp.Next()

    return EdgeData(polylines=polylines)


def _discretize_edge(occ_edge: "TopoDS_Shape", n_samples: int) -> list[Point3]:
    """Sample *n_samples* points along an OCC edge curve (fallback)."""
    trsf = occ_edge.Location().Transformation()
    adaptor = BRepAdaptor_Curve(topods.Edge(occ_edge))
    first, last = adaptor.FirstParameter(), adaptor.LastParameter()
    step = (last - first) / max(1, n_samples - 1)
    pts: list[Point3] = []
    for i in range(n_samples):
        p = adaptor.Value(first + i * step)
        q = p.Transformed(trsf)
        pts.append((q.X(), q.Y(), q.Z()))
    return pts


def _extract_face_props(occ_face) -> dict:
    """Compute surface type, area, and radius for one OCC face."""
    props: dict = {}
    try:
        adaptor = BRepAdaptor_Surface(occ_face)
        stype = adaptor.GetType()
        props["surface_type"] = _SURFACE_TYPE_NAMES.get(stype, "Other")

        if stype in (GeomAbs_Cylinder,):
            props["radius"] = adaptor.Cylinder().Radius()
        elif stype == GeomAbs_Sphere:
            props["radius"] = adaptor.Sphere().Radius()
        elif stype == GeomAbs_Cone:
            # Half-angle reference radius at the apex
            props["radius"] = adaptor.Cone().RefRadius()
        elif stype == GeomAbs_Torus:
            props["radius"] = adaptor.Torus().MajorRadius()

        gp = GProp_GProps()
        brepgprop.SurfaceProperties(occ_face, gp)
        props["area"] = gp.Mass()
    except Exception:
        _log.debug("Failed to extract face properties", exc_info=True)
    return props


def _extract_edge_props(occ_edge) -> dict:
    """Compute curve type, length, and radius for one OCC edge."""
    props: dict = {}
    try:
        adaptor = BRepAdaptor_Curve(topods.Edge(occ_edge))
        ctype = adaptor.GetType()
        props["curve_type"] = _CURVE_TYPE_NAMES.get(ctype, "Other")

        if ctype == GeomAbs_Circle:
            props["radius"] = adaptor.Circle().Radius()
        elif ctype == GeomAbs_Ellipse:
            props["radius"] = adaptor.Ellipse().MajorRadius()

        gp = GProp_GProps()
        brepgprop.LinearProperties(occ_edge, gp)
        props["length"] = gp.Mass()
    except Exception:
        _log.debug("Failed to extract edge properties", exc_info=True)
    return props


def extract_brep(shape: TopoDS_Shape, samples_per_edge: int = 20) -> BRepModel:
    """
    Extract B-Rep topology **and** edge polylines from an OCC shape.

    Edge polylines are sampled from the parametric curves.  They are used
    for topological edge picking / highlighting.  Visual edge rendering
    uses mesh boundary edges instead (see ``boundary_polylines`` in the
    assembly renderer) so that edges are guaranteed to align with the
    tessellated faces.

    Geometric properties (surface/curve type, area, length, radius) are
    computed from OCC and stored on each Face / Edge for the property panel.
    """
    faces_brep: list[Face] = []
    edges_brep: list[Edge] = []
    vertices_brep: list[Vertex] = []

    face_exp = TopExp_Explorer(shape, TopAbs_FACE)
    face_idx = 0
    while face_exp.More():
        occ_face = topods.Face(face_exp.Current())
        fp = _extract_face_props(occ_face)
        faces_brep.append(Face(
            occ_index=face_idx,
            surface_type=fp.get("surface_type", "Unknown"),
            area=fp.get("area"),
            radius=fp.get("radius"),
        ))
        face_idx += 1
        face_exp.Next()

    edge_exp = TopExp_Explorer(shape, TopAbs_EDGE)
    edge_idx = 0
    while edge_exp.More():
        occ_edge = edge_exp.Current()
        polyline = _discretize_edge(occ_edge, samples_per_edge)
        ep = _extract_edge_props(occ_edge)
        edges_brep.append(Edge(
            occ_index=edge_idx,
            polyline=polyline,
            curve_type=ep.get("curve_type", "Unknown"),
            length=ep.get("length"),
            radius=ep.get("radius"),
        ))
        edge_idx += 1
        edge_exp.Next()

    vert_exp = TopExp_Explorer(shape, TopAbs_VERTEX)
    vert_idx = 0
    while vert_exp.More():
        v = topods.Vertex(vert_exp.Current())
        pnt = BRep_Tool.Pnt(v)
        vertices_brep.append(Vertex(
            occ_index=vert_idx,
            position=(pnt.X(), pnt.Y(), pnt.Z()),
        ))
        vert_idx += 1
        vert_exp.Next()

    return BRepModel(faces=faces_brep, edges=edges_brep, vertices=vertices_brep)


def shape_to_brep_and_mesh(shape: TopoDS_Shape) -> tuple[BRepModel, MeshRepresentation]:
    """
    Build B-Rep model and mesh from OCC shape (extract_brep + tessellate).

    Kept for backward compatibility. Prefer: extract_brep(shape), tessellate(shape, brep).
    """
    brep = extract_brep(shape)
    mesh = tessellate(shape, brep)
    return brep, mesh
