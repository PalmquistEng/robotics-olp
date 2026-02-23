"""Unit tests for ComponentInstance.effective_visual (color override)."""

from __future__ import annotations

import pytest

from robotics_olp.domain.model.assembly import ComponentInstance
from robotics_olp.domain.model.part import PartDefinition
from robotics_olp.domain.model.visual import VisualProperties


def _part(visual: VisualProperties | None = None) -> PartDefinition:
    base = VisualProperties(color=(0.2, 0.3, 0.4, 1.0), transparency=0.1)
    return PartDefinition(visual=visual or base)


class TestEffectiveVisual:
    """Instance color override overrides part default; transparency inherited."""

    def test_no_override_returns_part_visual(self):
        part_visual = VisualProperties(color=(0.1, 0.2, 0.3, 1.0), transparency=0.5)
        part = _part(visual=part_visual)
        inst = ComponentInstance(part=part, color_override=None)
        out = inst.effective_visual()
        assert out.color == (0.1, 0.2, 0.3, 1.0)
        assert out.transparency == 0.5

    def test_color_override_uses_override_color_keeps_transparency(self):
        part_visual = VisualProperties(color=(0.1, 0.2, 0.3, 1.0), transparency=0.2)
        part = _part(visual=part_visual)
        inst = ComponentInstance(part=part, color_override=(1.0, 0.0, 0.0, 1.0))
        out = inst.effective_visual()
        assert out.color == (1.0, 0.0, 0.0, 1.0)
        assert out.transparency == 0.2

    def test_default_visual_when_no_override(self):
        inst = ComponentInstance(part=_part())
        out = inst.effective_visual()
        assert out.color == (0.2, 0.3, 0.4, 1.0)
        assert out.transparency == 0.1
