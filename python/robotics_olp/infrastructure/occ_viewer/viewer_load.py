"""Assembly load path: erase scene, walk hierarchy, display AIS bodies."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Iterator

import numpy as np
from OCC.Core.AIS import AIS_ColoredShape, AIS_Shape
from OCC.Core.TopLoc import TopLoc_Location

from robotics_olp.domain.model.assembly import Assembly, ComponentInstance
from robotics_olp.infrastructure.occ_viewer.shape_display import (
    DEFAULT_MATERIAL,
    configure_colored_shape_faces,
    configure_uniform_ais_shape,
    face_color_palette_degenerate,
    np_4x4_to_gp_trsf,
    rgba_to_quantity_color,
)

log = logging.getLogger(__name__)


class OccViewerLoadMixin:
    """``load_assembly`` and deferred redraw context manager."""

    def load_assembly(self, assembly: Assembly) -> None:
        t0 = time.perf_counter()
        ctx = self._viewport.context
        ctx.EraseAll(False)
        self._scene_csys_trihedron = None
        self._selection_overlay = None
        self._selection_face_boundary_overlay = None
        self._selection_topology_key = None
        self._hover_applied_key = None
        self._hover_vertex_overlay = None
        self._hover_vertex_tune = None
        self._hover_subshape_overlay = None
        self._hover_subshape_halo_overlay = None
        self._hover_face_boundary_overlay = None
        self._hover_face_shaded_overlay = None
        self._selection_vertex_tune = None
        self._selection_vertex_ring_overlay = None

        self._assembly = assembly
        self._uuid_to_ais.clear()
        self._uuid_to_instance.clear()
        self._wf_edge_overlays.clear()
        self._hover_instance_wire_overlays.clear()
        self._ghosted_uids.clear()
        self._selected_uids.clear()
        self._isolation_visible_ids = None
        self._manual_hidden_instance_ids.clear()
        self._wf_overlay_instance_ids = frozenset()
        self._topology_hover_subshape_activation = False
        self._unfocus_instance()
        self._global_topology_picking = False
        self._measurement_shape_index_maps = {}

        t_after_setup = time.perf_counter()
        instance_count = 0
        colored_shape_count = 0

        def _walk(node: Assembly | ComponentInstance, parent_xform: np.ndarray) -> None:
            nonlocal instance_count, colored_shape_count
            if isinstance(node, ComponentInstance):
                world = parent_xform @ node.transform
                shape = node.part.occ_shape
                if shape is None:
                    return

                fc_list = node.part.face_colors
                uniform_face_rgba: tuple[float, float, float, float] | None = None
                if fc_list and node.color_override is None:
                    uniform_face_rgba = face_color_palette_degenerate(node)
                use_per_face = (
                    fc_list is not None
                    and len(fc_list) > 0
                    and node.color_override is None
                    and uniform_face_rgba is None
                )
                if use_per_face:
                    ais = AIS_ColoredShape(shape)
                else:
                    ais = AIS_Shape(shape)
                ais.SetMaterial(DEFAULT_MATERIAL)

                vis = node.effective_visual()
                display_rgba = uniform_face_rgba if uniform_face_rgba is not None else vis.color
                ctx.SetColor(ais, rgba_to_quantity_color(display_rgba), False)
                if vis.transparency > 0:
                    ctx.SetTransparency(ais, vis.transparency, False)

                if use_per_face:
                    configure_colored_shape_faces(ais, shape, node)
                    colored_shape_count += 1
                else:
                    configure_uniform_ais_shape(ais)

                trsf = np_4x4_to_gp_trsf(world)
                ctx.SetLocation(ais, TopLoc_Location(trsf))

                ctx.Display(ais, False)
                instance_count += 1

                self._uuid_to_ais[node.id] = ais
                self._uuid_to_instance[node.id] = node

            elif isinstance(node, Assembly):
                for child in node.nodes:
                    _walk(child, parent_xform)

        with self._suspend_immediate_view_redraw():
            _walk(assembly, np.eye(4, dtype=np.float64))
        t_after_walk = time.perf_counter()
        ctx.UpdateCurrentViewer()
        self._update_scene_coordinate_axes()
        if not self._global_topology_picking and self._focused_uid is None:
            self._apply_default_ais_selection_modes_to_all()
        t_done = time.perf_counter()

        log.info(
            "AIS scene: %d instances displayed (%d multi-color AIS_ColoredShape, %d uniform AIS_Shape)",
            instance_count,
            colored_shape_count,
            instance_count - colored_shape_count,
        )
        log.info(
            "load_assembly timing: erase=%.3fs walk+display=%.3fs update_viewer=%.3fs (instances=%d)",
            t_after_setup - t0,
            t_after_walk - t_after_setup,
            t_done - t_after_walk,
            instance_count,
        )

    @contextmanager
    def _suspend_immediate_view_redraw(self) -> Iterator[None]:
        """Defer intermediate view redraws while AIS presentations are updated."""
        view = self._viewport.view
        prev = view.SetImmediateUpdate(False)
        try:
            yield
        finally:
            view.SetImmediateUpdate(prev)
