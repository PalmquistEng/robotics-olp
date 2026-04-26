"""Assembly load path: erase scene, walk hierarchy, display AIS bodies."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Callable, Iterator

import numpy as np
from OCC.Core.AIS import AIS_ColoredShape, AIS_Shape
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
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

    def load_assembly(
        self,
        assembly: Assembly,
        progress: Callable[[str], None] | None = None,
    ) -> None:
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
        try:
            self.clear_sections()
        except (AttributeError, TypeError, RuntimeError):
            pass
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
        # Progress feedback is nearly free now (the dialog's ``processEvents``
        # is short-circuited when the text is unchanged), so we tick often
        # enough that a user can see motion even when an individual part is
        # expensive — otherwise a single multi-second ``ctx.Display`` inside
        # the batch looks like a hang.
        progress_tick_every = 32
        # Remember the slowest instances so a post-walk log can point at the
        # parts actually driving the cost (typically 1-2 outliers dominate
        # a hung-looking assembly load).
        slow_instances: list[tuple[float, str, int, int]] = []
        slow_threshold_s = 0.5

        def _walk(node: Assembly | ComponentInstance, parent_xform: np.ndarray) -> None:
            nonlocal instance_count, colored_shape_count
            if isinstance(node, ComponentInstance):
                t_inst_start = time.perf_counter()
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

                elapsed = time.perf_counter() - t_inst_start
                if elapsed > slow_threshold_s:
                    part_name = (
                        getattr(node.part.metadata, "name", None) or node.part.id
                    )
                    n_tris_ = (
                        len(node.part.mesh.triangles) if node.part.mesh else -1
                    )
                    n_faces_ = 0
                    exp_ = TopExp_Explorer(shape, TopAbs_FACE)
                    while exp_.More():
                        n_faces_ += 1
                        exp_.Next()
                    slow_instances.append(
                        (elapsed, str(part_name), n_tris_, n_faces_),
                    )

                if (
                    progress is not None
                    and instance_count % progress_tick_every == 0
                ):
                    progress(f"Preparing 3D view: {instance_count} parts\u2026")

            elif isinstance(node, Assembly):
                for child in node.nodes:
                    _walk(child, parent_xform)

        with self._suspend_immediate_view_redraw():
            _walk(assembly, np.eye(4, dtype=np.float64))
        t_after_walk = time.perf_counter()
        if progress is not None:
            progress(f"Finalizing 3D view ({instance_count} parts)\u2026")
        ctx.UpdateCurrentViewer()
        self._update_scene_coordinate_axes()
        # ``ctx.Display(ais, False)`` above, with default args and OCC's default
        # ``AutoActivateSelection=True``, already activates ``AIS_SEL_SHAPE`` on
        # every displayed AIS. The old code then called
        # ``_apply_default_ais_selection_modes_to_all`` which, for each AIS,
        # did ``Deactivate`` + ``Activate(AIS_SEL_SHAPE)`` again — pure
        # redundancy in the common (non-topology) path and 2·N cross-language
        # round-trips of frozen UI on large assemblies. We only need that pass
        # when topology hover picking is active (it also turns on FACE / EDGE /
        # VERTEX modes) or when a focused instance left non-default modes on.
        need_selection_reset = (
            self._topology_hover_subshape_activation
            and not self._global_topology_picking
            and self._focused_uid is None
        )
        if need_selection_reset:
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
        if slow_instances:
            # Sort slowest first; only emit the top 15 so the log stays readable
            # on assemblies with lots of heavy parts.
            slow_instances.sort(reverse=True)
            total_slow = sum(e for e, _, _, _ in slow_instances)
            log.info(
                "Slow instances during walk (>%.1fs each): %d parts, %.2fs total — "
                "single-part ctx.Display is the real per-instance cost and "
                "usually tracks triangle + face count on those parts.",
                slow_threshold_s, len(slow_instances), total_slow,
            )
            for elapsed, name, n_tris, n_faces in slow_instances[:15]:
                log.info(
                    "  slow walk step: %.2fs  tris=%d  faces=%d  part=%s",
                    elapsed, n_tris, n_faces, name,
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
