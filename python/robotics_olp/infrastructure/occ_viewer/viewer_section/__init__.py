"""Section (cutting-plane) rendering on top of the AIS viewer.

Owns the live ``Graphic3d_ClipPlane`` handles and the translucent
plane-preview AIS shown to the user. Public API returns UUIDs that
the UI layer stores in its :class:`SectionPlaneState` objects.

The plane the user conceptually sees is::

    origin_eff = origin + offset_mm * normal
    normal_eff = -normal if flipped else normal

Only ``origin_eff`` / ``normal_eff`` make it into the OCCT equation —
the reference ``origin`` / ``normal`` stay stable so the offset
spinner behaves as a simple linear slider along a fixed axis.

Module layout — this used to be one ~4900-line file. It has been
split into a package whose modules group together related concerns
(state, clip plane, gizmo, cap geometry, hatch, …) so each file
stays under ~500 lines. :class:`OccViewerSectionMixin` re-composes
all sub-mixins into the one class that ``viewer.py`` imports, so
nothing outside this package needs to know about the split.
"""

from __future__ import annotations

from ._types import _SectionEntry
from .bbox import OccViewerSectionBBoxMixin
from .cache import OccViewerSectionCacheMixin
from .cap_brep import OccViewerSectionCapBRepMixin
from .cap_clip import OccViewerSectionCapClipMixin
from .cap_display import OccViewerSectionCapDisplayMixin
from .cap_face_builder import OccViewerSectionCapFaceBuilderMixin
from .cap_rebuild import OccViewerSectionCapRebuildMixin
from .cap_registry import OccViewerSectionCapRegistryMixin
from .cap_via_common import OccViewerSectionCapViaCommonMixin
from .clip import OccViewerSectionClipMixin
from .gizmo import OccViewerSectionGizmoMixin
from .gizmo_input import OccViewerSectionGizmoInputMixin
from .hatch import OccViewerSectionHatchMixin
from .preview import OccViewerSectionPreviewMixin
from .render_mode import OccViewerSectionRenderModeMixin
from .state import OccViewerSectionStateMixin
from .style import OccViewerSectionStyleMixin
from .uv_sampling import OccViewerSectionUVSamplingMixin
from .wire_repair import OccViewerSectionWireRepairMixin


class OccViewerSectionMixin(
    OccViewerSectionStateMixin,
    OccViewerSectionClipMixin,
    OccViewerSectionRenderModeMixin,
    OccViewerSectionBBoxMixin,
    OccViewerSectionPreviewMixin,
    OccViewerSectionGizmoMixin,
    OccViewerSectionGizmoInputMixin,
    OccViewerSectionCapRebuildMixin,
    OccViewerSectionCapDisplayMixin,
    OccViewerSectionCapBRepMixin,
    OccViewerSectionCapViaCommonMixin,
    OccViewerSectionCapClipMixin,
    OccViewerSectionCacheMixin,
    OccViewerSectionStyleMixin,
    OccViewerSectionHatchMixin,
    OccViewerSectionWireRepairMixin,
    OccViewerSectionCapFaceBuilderMixin,
    OccViewerSectionUVSamplingMixin,
    OccViewerSectionCapRegistryMixin,
):
    """Cutting-plane rendering: ``add_section`` / update / remove.

    Sections are attached to the ``V3d_View`` (not individual AIS)
    so they clip the entire scene, including overlays.
    """


__all__ = ["OccViewerSectionMixin", "_SectionEntry"]
