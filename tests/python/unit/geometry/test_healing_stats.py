"""Unit tests for IGES healing stats (HealingStats)."""

from __future__ import annotations

import pytest

from robotics_olp.geometry.iges import HealingStats


class TestHealingStats:
    """HealingStats.is_watertight and topology_label."""

    def test_default_not_watertight(self):
        s = HealingStats()
        assert s.n_solids == 0
        assert not s.is_watertight
        assert s.topology_label == "open shell"

    def test_solid_only_watertight(self):
        s = HealingStats(n_solids=1, n_open_shells=0, n_loose_faces=0)
        assert s.is_watertight
        assert s.topology_label == "solid"

    def test_solid_plus_open_shell_not_watertight(self):
        s = HealingStats(n_solids=1, n_open_shells=1, n_loose_faces=0)
        assert not s.is_watertight
        assert "mixed" in s.topology_label

    def test_loose_faces_not_watertight(self):
        s = HealingStats(n_solids=0, n_open_shells=0, n_loose_faces=5)
        assert not s.is_watertight
        assert s.topology_label == "open shell"

    def test_mutable_accumulation(self):
        s = HealingStats()
        s.n_solids += 1
        assert s.n_solids == 1
        s.n_solids += 1
        assert s.n_solids == 2
        assert s.is_watertight
