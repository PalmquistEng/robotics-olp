"""Controller glue around :mod:`domain.services.measurement_compat`.

Translates the measurement pick state into the inputs the pure
classifier needs (pre-resolving each FACE pick's analytic
:class:`SurfaceType`) and surfaces the rejection message as a
status-bar toast on the main window.

This is a small mixin rather than inline methods on
:class:`MeasurementCommitMixin` to keep the commit mixin focused on
commit paths and within its 500-line budget; the classifier itself
is already pure and lives in the domain layer.
"""

from __future__ import annotations

import logging

from robotics_olp.domain.model.brep_model import SurfaceType
from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.domain.services.measurement_compat import (
    ComboDecision,
    classify_pair,
)
from robotics_olp.ui.controllers.measurement_face_anchors import (
    axes_are_coaxial,
)

log = logging.getLogger(__name__)

_STATUS_TOAST_TIMEOUT_MS = 4000

# Shown on the status bar when two AXIS_AXIS picks resolve to a
# coincident axis line. Kept as a module-level constant so unit tests
# can assert on the exact toast string without duplicating it.
COAXIAL_REJECTION_MESSAGE = (
    "Selected cylinders share the same axis — "
    "no axis-to-axis distance to measure."
)


class MeasurementCompatMixin:
    """Compat classifier + status-bar toast plumbing for measurement commits."""

    def _classify_measurement_pair(
        self, ref1: PickResult, ref2: PickResult,
    ) -> ComboDecision:
        """Pre-resolve FACE surface types and classify (ref1, ref2)."""
        sf1 = self._surface_type_for_face_pick(ref1)
        sf2 = self._surface_type_for_face_pick(ref2)
        return classify_pair(ref1, ref2, sf1, sf2)

    def _surface_type_for_face_pick(
        self, pick: PickResult,
    ) -> SurfaceType | None:
        """Analytic :class:`SurfaceType` for a FACE pick, else ``None``.

        Non-FACE picks never need a surface type; the classifier
        ignores the argument in that case. Resolution is delegated to
        :meth:`_face_surface_world` on the anchors mixin — when that
        hop is missing (unit-test harness with a stubbed controller)
        we return ``None`` and let the classifier treat the pick as a
        curved face (conservatively unsupported).
        """
        if pick.mode != PickMode.FACE:
            return None
        resolver = getattr(self, "_face_surface_world", None)
        if resolver is None:
            return None
        info = resolver(pick)
        return info.surface_type if info is not None else None

    def _axis_axis_coaxial_rejection_reason(
        self, ref1: PickResult, ref2: PickResult,
    ) -> str | None:
        """Geometric guard for AXIS_AXIS commits: reject coaxial pairs.

        The compat classifier is purely *type*-based — it happily
        classifies two coaxial bores as ``AXIS_AXIS`` because it can't
        see the geometry. This helper runs *after* the classifier when
        the combo is ``AXIS_AXIS`` and the commit path has resolved
        both picks' world-space ``FaceSurfaceInfo``. It returns the
        status-bar toast string when the pair is coaxial (parallel
        axes with zero offset), or ``None`` to let the commit proceed.
        Intersecting (non-parallel) axes with zero shortest distance
        are *not* rejected — the commit records ``0 mm`` so users can
        still document cross-drilled bores that meet at a point.
        """
        if ref1.mode != PickMode.FACE or ref2.mode != PickMode.FACE:
            return None
        resolver = getattr(self, "_face_surface_world", None)
        if resolver is None:
            return None
        face1 = resolver(ref1)
        face2 = resolver(ref2)
        if not axes_are_coaxial(face1, face2):
            return None
        return COAXIAL_REJECTION_MESSAGE

    def _show_measurement_status_toast(self, message: str) -> None:
        """Flash *message* on the main window's status bar for a few seconds.

        Gated at every hop (``_window`` → ``widget`` → ``statusBar``)
        so unit-test harnesses without a full Qt window degrade to a
        silent no-op.
        """
        window = getattr(self, "_window", None)
        widget = getattr(window, "widget", None) if window is not None else None
        status_bar = widget.statusBar() if widget is not None else None
        if status_bar is None:
            return
        status_bar.showMessage(message, _STATUS_TOAST_TIMEOUT_MS)
