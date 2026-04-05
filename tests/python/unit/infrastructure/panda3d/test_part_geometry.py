"""Unit tests for part_geometry (mesh → GeomNode helpers)."""

from __future__ import annotations

import pytest

from robotics_olp.infrastructure.panda3d.part_geometry import has_transparency


class TestHasTransparency:
    """has_transparency: True if any color has alpha < 1."""

    def test_default_opaque_returns_false(self):
        assert has_transparency(None, (1.0, 1.0, 1.0, 1.0)) is False

    def test_default_transparent_returns_true(self):
        assert has_transparency(None, (1.0, 1.0, 1.0, 0.5)) is True

    def test_face_colors_all_opaque_returns_false(self):
        face_colors = [(1.0, 0, 0, 1.0), (0, 1.0, 0, 1.0)]
        assert has_transparency(face_colors, (0.2, 0.2, 0.2, 1.0)) is False

    def test_face_color_with_alpha_returns_true(self):
        face_colors = [(1.0, 0, 0, 1.0), (0, 1.0, 0, 0.8)]
        assert has_transparency(face_colors, (0.2, 0.2, 0.2, 1.0)) is True

    def test_none_face_color_ignored(self):
        face_colors = [None, (0, 0, 1.0, 0.5)]
        assert has_transparency(face_colors, (1.0, 1.0, 1.0, 1.0)) is True
