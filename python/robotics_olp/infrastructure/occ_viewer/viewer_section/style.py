"""Per-instance cap colour palette: stable across rebuilds, keyed by ``TopoDS_TShape``."""

from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from PySide6.QtCore import QTimer

from OCC.Core.AIS import AIS_Shaded, AIS_Shape, AIS_WireFrame
from OCC.Core.Aspect import Aspect_TOL_SOLID
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.Graphic3d import (
    Graphic3d_ClipPlane,
    Graphic3d_MaterialAspect,
)
from OCC.Core.Graphic3d import Graphic3d_NameOfMaterial as _NMat
from OCC.Core.Prs3d import Prs3d_LineAspect
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec

from robotics_olp.core_types import Point3
from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.part import PartDefinition, PartMetadata
from robotics_olp.domain.model.section import SectionPlaneState, SectionSource

from ._helpers import (
    _CAP_HATCH_ENABLED,
    _DEBUG_SECTION_EDGES,
    _GIZMO_HIT_TOLERANCE_PX,
    _GIZMO_TRANSLATE_RGBA,
    _SKIP_PREVIEW,
    _closest_param_on_axis_to_ray,
    _count_explorer,
    _normalize_vec3,
    _rgba_to_quantity,
    _segment_distance_px,
    _v3_add,
    _v3_cross,
    _v3_dot,
    _v3_norm,
    _v3_scale,
    _v3_sub,
    _v3_unit,
)
from ._types import (
    _CapJob,
    _GizmoHandles,
    _SavedRenderParams,
    _SectionDrag,
    _SectionEntry,
)

if TYPE_CHECKING:
    from robotics_olp.config.models import ViewerSectionConfig

log = logging.getLogger(__name__)


class OccViewerSectionStyleMixin:
    """``_tshape_color_cache`` / ``_color_from_index`` / ``_cap_style_for_shape``."""

    def _tshape_color_cache(
        self,
    ) -> list[tuple[Any, Quantity_Color, int]]:
        """Canonical-shape → cap-colour palette (lazy-init).

        A list of ``(canonical_shape, color)`` tuples keyed by
        ``TopoDS_Shape.IsSame`` (which compares the underlying
        ``TopoDS_TShape`` pointer in OCCT C++, ignoring location
        and orientation). We use a list scan rather than a dict
        because pythonocc's ``Handle.HashCode`` is keyed off the
        Python-side handle wrapper — a fresh wrapper is created
        on every ``shape.TShape()`` call, so HashCode is *not*
        stable across rebuilds, which is what was causing cap
        colours to flicker on every offset-slider step.

        ``IsSame`` goes straight to the C++ TShape pointer and
        is stable for the lifetime of the loaded model. The
        scan is O(unique-TShape-count) per part, which for a
        1700-part assembly with ~20 unique parts is a few tens
        of microseconds — negligible compared to the boolean
        op we run for each cap.

        The cache lives on the controller (not per-section) so
        the same underlying topology keeps the same colour
        across cap rebuilds *and* across multiple active
        section planes. The cache resets when the controller
        is recreated (e.g. on model reload).
        """
        cache = getattr(self, "_tshape_color_cache_list", None)
        if cache is None:
            cache = []
            self._tshape_color_cache_list = cache
        return cache

    @staticmethod
    def _color_from_index(index: int) -> Quantity_Color:
        """Generate the *index*-th visually-distinct cap colour.

        Walks HSV hue with the golden-ratio fraction so adjacent
        indices land at maximally separated hues, picks a
        moderate saturation (0.55) and value (0.85) that reads
        as "tinted metal" rather than fully-saturated neon (the
        cap is meant to be a clear cross-section, not the
        scene's focal point).
        """
        import colorsys
        golden = 0.6180339887498949
        h = (index * golden + 0.07) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.55, 0.85)
        return Quantity_Color(
            float(r), float(g), float(b), Quantity_TOC_RGB,
        )

    def _cap_style_for_shape(
        self,
        shape: Any,
        cache: list[tuple[Any, Quantity_Color, int]],
        fallback: Quantity_Color,
    ) -> tuple[Quantity_Color, int]:
        """Resolve / assign the cap (colour, palette index) for a part.

        Walks the canonical-shape list and returns the matching
        ``(color, index)`` for the first entry whose canonical
        shape ``IsSame`` as *shape*. On a miss, allocates the
        next palette slot, stores ``(shape, color, index)`` as
        a new canonical entry, and returns it.

        The palette index is what the hatch-style picker uses
        to choose a hatch direction (4 angles in 45° steps,
        cycling), so two parts that share a TShape get the
        *same* colour AND the *same* hatch direction, while
        different parts cycle through both.

        Returns ``(fallback, -1)`` only if everything raises
        (extremely unusual — means we can't read the TShape at
        all). The ``-1`` index disables hatching for that part.
        """
        for canonical, color, index in cache:
            try:
                if canonical.IsSame(shape):
                    return color, index
            except (AttributeError, TypeError, RuntimeError):
                continue
        try:
            new_index = len(cache)
            new_color = self._color_from_index(new_index)
            cache.append((shape, new_color, new_index))
            return new_color, new_index
        except (AttributeError, TypeError, RuntimeError):
            return fallback, -1

