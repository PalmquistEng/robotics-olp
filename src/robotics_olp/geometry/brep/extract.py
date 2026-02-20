"""Extract mesh and edges from OCC shapes (assembly placements applied)."""

from __future__ import annotations

from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX
from OCC.Core.TopoDS import topods
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Shape

from robotics_olp.app.config.models import AdapterConfig
from robotics_olp.domain.model.brep_model import BRepModel, Edge, Face, Vertex
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.domain.scene_model import EdgeData, MeshData
from robotics_olp.geometry.brep.tessellate import _compute_normals_from_triangles, tessellate
from robotics_olp.core_types import Point3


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


def extract_brep(shape: TopoDS_Shape, samples_per_edge: int = 20) -> BRepModel:
    """
    Extract B-Rep topology **and** edge polylines from an OCC shape.

    Edge polylines are sampled from the parametric curves.  They are used
    for topological edge picking / highlighting.  Visual edge rendering
    uses mesh boundary edges instead (see ``boundary_polylines`` in the
    assembly renderer) so that edges are guaranteed to align with the
    tessellated faces.
    """
    faces_brep: list[Face] = []
    edges_brep: list[Edge] = []
    vertices_brep: list[Vertex] = []

    face_exp = TopExp_Explorer(shape, TopAbs_FACE)
    face_idx = 0
    while face_exp.More():
        faces_brep.append(Face(occ_index=face_idx))
        face_idx += 1
        face_exp.Next()

    edge_exp = TopExp_Explorer(shape, TopAbs_EDGE)
    edge_idx = 0
    while edge_exp.More():
        polyline = _discretize_edge(edge_exp.Current(), samples_per_edge)
        edges_brep.append(Edge(occ_index=edge_idx, polyline=polyline))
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
