"""Extract mesh and edges from OCC shapes (assembly placements applied)."""

from __future__ import annotations

import logging

from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepTools import breptools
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
from OCC.Core.GCPnts import GCPnts_AbscissaPoint
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopTools import (
    TopTools_IndexedDataMapOfShapeListOfShape,
    TopTools_IndexedMapOfShape,
    TopTools_ListIteratorOfListOfShape,  # type: ignore[attr-defined]
)
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.gp import gp_Pnt, gp_Vec

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.brep_model import (
    BRepModel,
    CurveType,
    Edge,
    EdgeExtractResult,
    Face,
    FaceExtractResult,
    SurfaceType,
    Vertex,
)
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.domain.scene_model import EdgeData, MeshData
from robotics_olp.geometry.brep.tessellate import _compute_normals_from_triangles, tessellate

_log = logging.getLogger(__name__)

# -- OCC type to domain enum ------------------------------------------------

_OCC_TO_SURFACE_TYPE: dict[int, SurfaceType] = {
    GeomAbs_Plane: SurfaceType.PLANE,
    GeomAbs_Cylinder: SurfaceType.CYLINDER,
    GeomAbs_Cone: SurfaceType.CONE,
    GeomAbs_Sphere: SurfaceType.SPHERE,
    GeomAbs_Torus: SurfaceType.TORUS,
    GeomAbs_BezierSurface: SurfaceType.BEZIER,
    GeomAbs_BSplineSurface: SurfaceType.BSPLINE,
    GeomAbs_SurfaceOfRevolution: SurfaceType.REVOLUTION,
    GeomAbs_SurfaceOfExtrusion: SurfaceType.EXTRUSION,
    GeomAbs_OffsetSurface: SurfaceType.OFFSET,
    GeomAbs_OtherSurface: SurfaceType.OTHER,
}

_OCC_TO_CURVE_TYPE: dict[int, CurveType] = {
    GeomAbs_Line: CurveType.LINE,
    GeomAbs_Circle: CurveType.CIRCLE,
    GeomAbs_Ellipse: CurveType.ELLIPSE,
    GeomAbs_Hyperbola: CurveType.HYPERBOLA,
    GeomAbs_Parabola: CurveType.PARABOLA,
    GeomAbs_BezierCurve: CurveType.BEZIER,
    GeomAbs_BSplineCurve: CurveType.BSPLINE,
    GeomAbs_OffsetCurve: CurveType.OFFSET,
    GeomAbs_OtherCurve: CurveType.UNKNOWN,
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


def shape_to_edges(shape: TopoDS_Shape, *, samples_per_edge: int = 10) -> EdgeData:
    """Extract B-rep edges as polylines."""
    n = samples_per_edge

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
    """Sample *n_samples* points along an OCC edge, arc-length parameterised
    via :class:`GCPnts_AbscissaPoint` for freeform curves (LINE/CIRCLE use
    the fast parametric path — uniform-in-parameter already matches
    uniform-in-arc-length there).
    """
    trsf = occ_edge.Location().Transformation()
    adaptor = BRepAdaptor_Curve(topods.Edge(occ_edge))
    first, last = adaptor.FirstParameter(), adaptor.LastParameter()
    ctype = adaptor.GetType()

    params: list[float] = []
    if ctype not in (GeomAbs_Line, GeomAbs_Circle):
        try:
            gp = GProp_GProps()
            brepgprop.LinearProperties(occ_edge, gp)
            total = float(gp.Mass())
        except (RuntimeError, TypeError):
            total = 0.0
        if total > 0.0:
            params.append(first)
            for i in range(1, n_samples - 1):
                s = total * (i / max(1, n_samples - 1))
                try:
                    apt = GCPnts_AbscissaPoint(adaptor, s, first)
                    if apt.IsDone():
                        params.append(float(apt.Parameter()))
                        continue
                except (RuntimeError, TypeError):
                    pass
                # Linear fallback if the abscissa solver fails.
                params.append(first + (last - first) * (i / max(1, n_samples - 1)))
            params.append(last)
    if not params:
        step = (last - first) / max(1, n_samples - 1)
        params = [first + i * step for i in range(n_samples)]

    pts: list[Point3] = []
    for p_val in params:
        p = adaptor.Value(p_val)
        q = p.Transformed(trsf)
        pts.append((q.X(), q.Y(), q.Z()))
    return pts


def _point_from_gp(p: gp_Pnt) -> Point3:
    """Convert gp_Pnt to Point3 tuple."""
    return (p.X(), p.Y(), p.Z())


def _vec_from_gp(v: gp_Vec) -> Point3:
    """Convert gp_Vec to Point3 tuple (direction)."""
    return (v.X(), v.Y(), v.Z())


def _surface_center_uv_midpoint(
    occ_face, adaptor: BRepAdaptor_Surface, trsf,
) -> Point3 | None:
    """UV-midpoint POI for a face, or ``None`` for full-revolution faces.

    Planar faces always qualify; curved faces qualify only when
    neither U nor V spans the full period of a periodic parameter —
    otherwise the midpoint lands at an arbitrary meridian
    (``u = π``) and makes a confusing snap target.
    """
    try:
        umin, umax, vmin, vmax = breptools.UVBounds(occ_face)
    except RuntimeError:
        return None
    if adaptor.IsUPeriodic():
        try:
            u_period = adaptor.UPeriod()
        except RuntimeError:
            u_period = 0.0
        if u_period > 0.0 and (umax - umin) >= 0.999 * u_period:
            return None
    if adaptor.IsVPeriodic():
        try:
            v_period = adaptor.VPeriod()
        except RuntimeError:
            v_period = 0.0
        if v_period > 0.0 and (vmax - vmin) >= 0.999 * v_period:
            return None
    u_mid = 0.5 * (umin + umax)
    v_mid = 0.5 * (vmin + vmax)
    try:
        p_mid = adaptor.Value(u_mid, v_mid).Transformed(trsf)
    except RuntimeError:
        return None
    return _point_from_gp(p_mid)


def _extract_face_props(occ_face) -> FaceExtractResult:
    """Surface type, area, radius, POI (UV midpoint), normal, axis for one OCC face.

    ``FaceExtractResult.centroid`` is the UV-midpoint surface-centre
    POI (in part-local space), or ``None`` for full-revolution
    analytic faces — see :func:`_surface_center_uv_midpoint`.

    Mesh-only faces (e.g. from STL loading) have no underlying
    ``Geom_Surface``; :class:`BRepAdaptor_Surface` segfaults on such
    faces rather than raising, so we short-circuit with an all-``None``
    result when ``BRep_Tool.Surface(face)`` reports no surface.
    """
    surface_type = SurfaceType.OTHER
    area: float | None = None
    radius: float | None = None
    centroid: Point3 | None = None
    plane_normal: Point3 | None = None
    axis: Point3 | None = None
    centerline: tuple[Point3, Point3] | None = None
    cone_half_angle_rad: float | None = None
    minor_radius: float | None = None
    if BRep_Tool.Surface(occ_face) is None:
        return FaceExtractResult(
            surface_type=surface_type,
            area=area,
            radius=radius,
            centroid=centroid,
            plane_normal=plane_normal,
            axis=axis,
            centerline=centerline,
            cone_half_angle_rad=cone_half_angle_rad,
            minor_radius=minor_radius,
        )
    try:
        trsf = occ_face.Location().Transformation()
        adaptor = BRepAdaptor_Surface(occ_face)
        stype = adaptor.GetType()
        surface_type = _OCC_TO_SURFACE_TYPE.get(stype, SurfaceType.OTHER)

        if stype in (GeomAbs_Cylinder,):
            radius = adaptor.Cylinder().Radius()
        elif stype == GeomAbs_Sphere:
            radius = adaptor.Sphere().Radius()
        elif stype == GeomAbs_Cone:
            cone = adaptor.Cone()
            radius = cone.RefRadius()
            cone_half_angle_rad = cone.SemiAngle()
        elif stype == GeomAbs_Torus:
            torus = adaptor.Torus()
            radius = torus.MajorRadius()
            minor_radius = torus.MinorRadius()

        gp = GProp_GProps()
        brepgprop.SurfaceProperties(occ_face, gp)
        area = gp.Mass()

        centroid = _surface_center_uv_midpoint(occ_face, adaptor, trsf)

        if stype == GeomAbs_Plane:
            pln = adaptor.Plane()
            ax = pln.Axis()
            d = ax.Direction()
            v = gp_Vec(d.X(), d.Y(), d.Z())
            # Orient outward: BRepAdaptor returns the *geometric* axis
            # of the underlying ``Geom_Plane`` regardless of how the
            # ``TopoDS_Face`` is oriented in the body. A ``REVERSED``
            # face has its outward normal *opposite* to that axis, so
            # without this flip the cached ``plane_normal`` direction
            # is unpredictable per-face — picking the same face on
            # different bodies (or different sides of one body) can
            # produce normals pointing into the material on some and
            # out of it on others. Consumers (sectioning gizmo,
            # face-vs-face measurements, etc.) expect a stable
            # outward-facing normal.
            if occ_face.Orientation() == TopAbs_REVERSED:
                v.Reverse()
            v.Transform(trsf)
            plane_normal = _vec_from_gp(v)
        elif stype == GeomAbs_Cylinder:
            cyl = adaptor.Cylinder()
            ax = cyl.Axis()
            loc = ax.Location().Transformed(trsf)
            d = ax.Direction()
            v = gp_Vec(d.X(), d.Y(), d.Z())
            v.Transform(trsf)
            axis = _vec_from_gp(v)
            centerline = (_point_from_gp(loc), _vec_from_gp(v))
        elif stype == GeomAbs_Cone:
            ax = adaptor.Cone().Axis()
            loc = ax.Location().Transformed(trsf)
            d = ax.Direction()
            v = gp_Vec(d.X(), d.Y(), d.Z())
            v.Transform(trsf)
            axis = _vec_from_gp(v)
            centerline = (_point_from_gp(loc), _vec_from_gp(v))
    except RuntimeError:
        _log.debug("Failed to extract face properties", exc_info=True)
    return FaceExtractResult(
        surface_type=surface_type,
        area=area,
        radius=radius,
        centroid=centroid,
        plane_normal=plane_normal,
        axis=axis,
        centerline=centerline,
        cone_half_angle_rad=cone_half_angle_rad,
        minor_radius=minor_radius,
    )


def _extract_edge_props(occ_edge) -> EdgeExtractResult:
    """Compute curve type, length, radius, and POI (midpoint, center, direction) for one OCC edge."""
    curve_type = CurveType.UNKNOWN
    length: float | None = None
    radius: float | None = None
    mid_point: Point3 | None = None
    circle_center: Point3 | None = None
    circle_normal: Point3 | None = None
    direction: Point3 | None = None
    try:
        trsf = occ_edge.Location().Transformation()
        adaptor = BRepAdaptor_Curve(topods.Edge(occ_edge))
        ctype = adaptor.GetType()
        first, last = adaptor.FirstParameter(), adaptor.LastParameter()

        curve_type = _OCC_TO_CURVE_TYPE.get(ctype, CurveType.UNKNOWN)

        if ctype == GeomAbs_Circle:
            radius = adaptor.Circle().Radius()
        elif ctype == GeomAbs_Ellipse:
            radius = adaptor.Ellipse().MajorRadius()

        gp = GProp_GProps()
        brepgprop.LinearProperties(occ_edge, gp)
        length = gp.Mass()

        # Arc-length midpoint: for LINE / CIRCLE this coincides with the
        # parametric midpoint, but for BSpline / Bezier / offset / other
        # freeform curves with non-uniform parameterisation the two can
        # differ dramatically (halfway in parameter can be nowhere near
        # halfway along the curve). Use ``GCPnts_AbscissaPoint`` to find
        # the parameter at ``length / 2`` so the "midpoint POI" is always
        # the visually central point of the edge.
        mid_param = (first + last) / 2
        if (
            length is not None
            and length > 0.0
            and ctype not in (GeomAbs_Line, GeomAbs_Circle)
        ):
            try:
                abs_pt = GCPnts_AbscissaPoint(adaptor, float(length) / 2.0, first)
                if abs_pt.IsDone():
                    mid_param = float(abs_pt.Parameter())
            except (RuntimeError, TypeError):
                pass
        p_mid = adaptor.Value(mid_param).Transformed(trsf)
        mid_point = _point_from_gp(p_mid)

        if ctype == GeomAbs_Circle:
            circ = adaptor.Circle()
            center = circ.Location().Transformed(trsf)
            circle_center = _point_from_gp(center)
            axis_dir = circ.Axis().Direction()
            circle_normal = _vec_from_gp(axis_dir)
        elif ctype == GeomAbs_Ellipse:
            ell = adaptor.Ellipse()
            center = ell.Location().Transformed(trsf)
            circle_center = _point_from_gp(center)
            axis_dir = ell.Axis().Direction()
            circle_normal = _vec_from_gp(axis_dir)
        elif ctype == GeomAbs_Line:
            p0 = adaptor.Value(first).Transformed(trsf)
            p1 = adaptor.Value(last).Transformed(trsf)
            dx = p1.X() - p0.X()
            dy = p1.Y() - p0.Y()
            dz = p1.Z() - p0.Z()
            mag = (dx * dx + dy * dy + dz * dz) ** 0.5
            if mag > 1e-12:
                direction = (dx / mag, dy / mag, dz / mag)
    except RuntimeError:
        _log.debug("Failed to extract edge properties", exc_info=True)
    return EdgeExtractResult(
        curve_type=curve_type,
        length=length,
        radius=radius,
        mid_point=mid_point,
        circle_center=circle_center,
        circle_normal=circle_normal,
        direction=direction,
    )


def extract_brep(shape: TopoDS_Shape, samples_per_edge: int = 10) -> BRepModel:
    """Extract B-Rep topology + edge polylines + analytic face/edge props from an OCC shape.

    Edge polylines are parametric samples used for topological picking
    and highlighting; visual rendering uses mesh boundary edges so it
    stays aligned with the tessellation.
    """
    faces_brep: list[Face] = []
    edges_brep: list[Edge] = []
    vertices_brep: list[Vertex] = []

    face_map = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, face_map)
    for face_idx in range(1, face_map.Size() + 1):
        occ_face = topods.Face(face_map(face_idx))
        fp = _extract_face_props(occ_face)
        faces_brep.append(Face(
            occ_index=face_idx - 1,
            surface_type=fp.surface_type,
            area=fp.area,
            radius=fp.radius,
            centroid=fp.centroid,
            plane_normal=fp.plane_normal,
            axis=fp.axis,
            centerline=fp.centerline,
            cone_half_angle_rad=fp.cone_half_angle_rad,
            minor_radius=fp.minor_radius,
        ))

    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, edge_face_map)

    edge_map = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_EDGE, edge_map)
    for edge_idx in range(1, edge_map.Size() + 1):
        occ_edge = edge_map(edge_idx)
        polyline = _discretize_edge(occ_edge, samples_per_edge)
        ep = _extract_edge_props(occ_edge)
        adjacent_face_indices: list[int] = []
        if edge_face_map.Contains(occ_edge):
            faces_list = edge_face_map.FindFromKey(occ_edge)
            it = TopTools_ListIteratorOfListOfShape(faces_list)
            while it.More():
                fid = face_map.FindIndex(it.Value())
                if fid > 0:
                    adjacent_face_indices.append(fid - 1)
                it.Next()
        edges_brep.append(Edge(
            occ_index=edge_idx - 1,
            polyline=polyline,
            curve_type=ep.curve_type,
            length=ep.length,
            radius=ep.radius,
            mid_point=ep.mid_point,
            circle_center=ep.circle_center,
            circle_normal=ep.circle_normal,
            direction=ep.direction,
            adjacent_face_indices=adjacent_face_indices,
        ))

    # Vertices must use the same MapShapes order as AIS topology picking
    # (``build_shape_index_map(..., TopAbs_VERTEX)``); TopExp_Explorer order can differ.
    vert_map = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_VERTEX, vert_map)
    for vert_idx in range(1, vert_map.Size() + 1):
        v = topods.Vertex(vert_map(vert_idx))
        pnt = BRep_Tool.Pnt(v)
        vertices_brep.append(Vertex(
            occ_index=vert_idx - 1,
            position=(pnt.X(), pnt.Y(), pnt.Z()),
        ))

    return BRepModel(faces=faces_brep, edges=edges_brep, vertices=vertices_brep)


def shape_to_brep_and_mesh(shape: TopoDS_Shape) -> tuple[BRepModel, MeshRepresentation]:
    """
    Build B-Rep model and mesh from OCC shape (extract_brep + tessellate).

    Kept for backward compatibility. Prefer: extract_brep(shape), tessellate(shape, brep).
    """
    brep = extract_brep(shape)
    mesh = tessellate(shape, brep)
    return brep, mesh
