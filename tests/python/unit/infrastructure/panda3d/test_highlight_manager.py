"""Unit tests for HighlightManager: build/clear logic and per-parent isolation."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from robotics_olp.config.models import ViewerConfig, ViewerHighlightConfig
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.brep_model import BRepModel, Vertex
from robotics_olp.domain.model.mesh_model import MeshRepresentation
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.infrastructure.panda3d.highlight_manager import HighlightManager


@pytest.fixture(scope="module")
def panda3d_base():
    """Bootstrap Panda3D headless for tests that need NodePath/GeomNode."""
    from robotics_olp.infrastructure.panda3d.bootstrap import init_graphics
    init_graphics(ViewerConfig(), offscreen=True)
    from direct.showbase.ShowBase import ShowBase
    base = ShowBase()
    yield base


@pytest.fixture
def render(panda3d_base):
    """Scene root for creating NodePaths."""
    return panda3d_base.render


@pytest.fixture
def config():
    return ViewerHighlightConfig()


def _make_part(mesh_vertices=None, mesh_triangles=None, face_ranges=None) -> PartDefinition:
    """Minimal PartDefinition with mesh and brep."""
    if mesh_vertices is None:
        mesh_vertices = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    if mesh_triangles is None:
        mesh_triangles = [(0, 1, 2)]
    if face_ranges is None:
        face_ranges = [(0, 1)]
    mesh = MeshRepresentation(
        vertices=mesh_vertices,
        triangles=mesh_triangles,
        normals=[(0.0, 0.0, 1.0)] * len(mesh_vertices),
        face_triangle_ranges=face_ranges,
    )
    brep = BRepModel(
        vertices=[Vertex(occ_index=i, position=v) for i, v in enumerate(mesh_vertices)],
        edges=[],
    )
    return PartDefinition(brep=brep, mesh=mesh)


def _make_instance(instance_id=None) -> ComponentInstance:
    return ComponentInstance(
        id=instance_id or uuid4(),
        part=_make_part(),
    )


class TestBuildHighlightInstanceCacheMiss:
    """build_highlight returns early when instance not in cache."""

    def test_instance_cache_miss_returns_early(self, config, render):
        mock_renderer = MagicMock()
        noop_edge = lambda np_, thickness, color: None
        noop_vertex = lambda np_, radius, color: None
        mgr = HighlightManager(config, mock_renderer, noop_edge, noop_vertex)

        parent = render.attachNewNode("parent")
        result = PickResult(
            mode=PickMode.FACE,
            instance_id=uuid4(),
            face_index=0,
        )
        mgr.build_highlight(result, parent, is_hover=False)
        mock_renderer.get_instance_np.assert_not_called()
        parent.removeNode()


class TestBuildHighlightInstanceMode:
    """Instance mode: hover shows boundary edges; selection shows nothing."""

    def test_instance_selection_no_overlay(self, config, render):
        instance = _make_instance()
        mock_renderer = MagicMock()
        mock_renderer.get_instance_np.return_value = render.attachNewNode("inst")
        mock_renderer.get_boundary_polylines.return_value = [[(0, 0, 0), (1, 0, 0)]]
        noop_edge = MagicMock()
        noop_vertex = MagicMock()
        mgr = HighlightManager(config, mock_renderer, noop_edge, noop_vertex)
        mgr._instance_cache[instance.id] = instance

        parent = render.attachNewNode("parent")
        result = PickResult(mode=PickMode.INSTANCE, instance_id=instance.id)
        mgr.build_highlight(result, parent, is_hover=False)
        noop_edge.assert_not_called()
        parent.removeNode()
        mock_renderer.get_instance_np.return_value.removeNode()


class TestClearHighlightIsolation:
    """clear_highlight(parent) only removes highlights belonging to that parent."""

    def test_clearing_parent_a_does_not_remove_parent_b_highlights(
        self, config, render,
    ):
        """Key regression: selection highlight must survive hover clear."""
        instance = _make_instance()
        mock_renderer = MagicMock()
        inst_np = render.attachNewNode("inst")
        mock_renderer.get_instance_np.return_value = inst_np
        mock_renderer.get_boundary_polylines.return_value = [[(0, 0, 0), (1, 0, 0)]]
        noop_edge = lambda np_, t, c: None
        noop_vertex = lambda np_, r, c: None
        mgr = HighlightManager(config, mock_renderer, noop_edge, noop_vertex)
        mgr._instance_cache[instance.id] = instance

        parent_a = render.attachNewNode("hover_parent")
        parent_b = render.attachNewNode("selection_parent")

        result = PickResult(
            mode=PickMode.EDGE,
            instance_id=instance.id,
            edge_index=0,
        )
        mgr.build_highlight(result, parent_a, is_hover=True)
        mgr.build_highlight(result, parent_b, is_hover=False)

        tracked_a = mgr._live_highlights.get(id(parent_a), [])
        tracked_b = mgr._live_highlights.get(id(parent_b), [])
        assert len(tracked_a) >= 1
        assert len(tracked_b) >= 1

        mgr.clear_highlight(parent_a)
        assert id(parent_a) not in mgr._live_highlights
        assert id(parent_b) in mgr._live_highlights
        for np_ in tracked_a:
            assert np_.isEmpty() or not np_.getParent().isEmpty()
        for np_ in tracked_b:
            assert not np_.isEmpty()

        mgr.clear_highlight(parent_b)
        assert id(parent_b) not in mgr._live_highlights
        parent_a.removeNode()
        parent_b.removeNode()
        inst_np.removeNode()


class TestBuildFaceGeom:
    """_build_face_geom: static helper for face highlight geometry."""

    def test_out_of_range_returns_none(self):
        mesh = MeshRepresentation(
            vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0)],
            triangles=[(0, 1, 2)],
            normals=[(0, 0, 1)] * 3,
            face_triangle_ranges=[(0, 1)],
        )
        assert HighlightManager._build_face_geom(mesh, 1) is None
        assert HighlightManager._build_face_geom(mesh, 99) is None

    def test_valid_face_returns_geom_node(self):
        mesh = MeshRepresentation(
            vertices=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
            triangles=[(0, 1, 2)],
            normals=[(0.0, 0.0, 1.0)] * 3,
            face_triangle_ranges=[(0, 1)],
        )
        node = HighlightManager._build_face_geom(mesh, 0)
        assert node is not None
        assert node.getNumGeoms() == 1
        geom = node.getGeom(0)
        assert geom.getNumPrimitives() == 1
        prim = geom.getPrimitive(0)
        assert prim.getNumVertices() == 3
