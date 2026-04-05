"""Unit tests for selection popup row formatting."""

from __future__ import annotations

from uuid import uuid4

import pytest

from robotics_olp.domain.model.selection import PickMode, PickResult
from robotics_olp.ui.widgets.selection_popup import _format_row


class TestFormatRow:
    """_format_row: popup list row formatting."""

    def test_instance_format(self):
        result = PickResult(mode=PickMode.INSTANCE, instance_id=uuid4())
        assert _format_row(result, "GearHousing") == "Instance – GearHousing"

    def test_face_format(self):
        result = PickResult(
            mode=PickMode.FACE, instance_id=uuid4(), face_index=12
        )
        assert _format_row(result, "BearingBlock") == "Face #12 – BearingBlock"

    def test_edge_format(self):
        result = PickResult(
            mode=PickMode.EDGE, instance_id=uuid4(), edge_index=5
        )
        assert _format_row(result, "Shaft") == "Edge #5 – Shaft"

    def test_vertex_format(self):
        result = PickResult(
            mode=PickMode.VERTEX, instance_id=uuid4(), vertex_index=3
        )
        assert _format_row(result, "Bracket") == "Vertex #3 – Bracket"
