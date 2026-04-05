"""Unit tests for picking: PickRegistry encoding, PickBuffer _read_pixel and _scan_window.

These tests use synthetic buffers only (no GPU render). They guard against regressions
in pick ID encoding and pixel scanning logic.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("panda3d")

from robotics_olp.infrastructure.panda3d.pick_buffer import PickBuffer
from robotics_olp.infrastructure.panda3d.pick_registry import PickRegistry


def _make_buffer(w: int, h: int, pixels: dict[tuple[int, int], tuple[int, int, int]]) -> bytes:
    """Build BGRA buffer (h rows, w cols). pixels: (x, y) -> (r, g, b). y=0 is top (screen)."""
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    for (x, y), (r, g, b) in pixels.items():
        buf_y = (h - 1) - y
        if 0 <= x < w and 0 <= buf_y < h:
            arr[buf_y, x, 0] = b
            arr[buf_y, x, 1] = g
            arr[buf_y, x, 2] = r
            arr[buf_y, x, 3] = 255
    return arr.tobytes()


class TestPickRegistryEncoding:
    """PickRegistry.color_to_id and id_to_color roundtrip."""

    def test_color_to_id_zero(self):
        assert PickRegistry.color_to_id(0, 0, 0) == 0

    def test_color_to_id_small(self):
        assert PickRegistry.color_to_id(5, 0, 0) == 5
        assert PickRegistry.color_to_id(0, 1, 0) == 256
        assert PickRegistry.color_to_id(0, 0, 1) == 65536

    def test_color_to_id_roundtrip(self):
        for pick_id in (1, 5, 255, 256, 1000, 0x010203, 0xFFFFFF):
            r = pick_id & 0xFF
            g = (pick_id >> 8) & 0xFF
            b = (pick_id >> 16) & 0xFF
            assert PickRegistry.color_to_id(r, g, b) == pick_id

    def test_id_to_color_roundtrip(self):
        for pick_id in (1, 5, 255, 256, 1000):
            r, g, b, a = PickRegistry.id_to_color(pick_id)
            decoded = int(r * 255) | (int(g * 255) << 8) | (int(b * 255) << 16)
            assert decoded == pick_id


class TestPickBufferReadPixel:
    """PickBuffer._read_pixel: coordinate mapping and BGRA extraction."""

    def test_out_of_bounds_returns_black(self):
        data = bytes(100 * 100 * 4)
        assert PickBuffer._read_pixel(data, -1, 0, 100, 100) == (0, 0, 0)
        assert PickBuffer._read_pixel(data, 0, -1, 100, 100) == (0, 0, 0)
        assert PickBuffer._read_pixel(data, 100, 0, 100, 100) == (0, 0, 0)
        assert PickBuffer._read_pixel(data, 0, 100, 100, 100) == (0, 0, 0)

    def test_reads_correct_pixel_bgra(self):
        w, h = 10, 10
        pixels = {(5, 5): (10, 20, 30)}
        data = _make_buffer(w, h, pixels)
        r, g, b = PickBuffer._read_pixel(data, 5, 5, w, h)
        assert (r, g, b) == (10, 20, 30)

    def test_y_flip_screen_to_buffer(self):
        w, h = 4, 4
        pixels = {(0, 0): (1, 0, 0), (0, 3): (0, 1, 0)}
        data = _make_buffer(w, h, pixels)
        assert PickBuffer._read_pixel(data, 0, 0, w, h) == (1, 0, 0)
        assert PickBuffer._read_pixel(data, 0, 3, w, h) == (0, 1, 0)


class TestPickBufferScanWindow:
    """PickBuffer._scan_window: circular scan, distance, dedupe."""

    def _scan(self, data: bytes, x: int, y: int, w: int, h: int, radius: int):
        return PickBuffer._scan_window(object(), data, x, y, w, h, radius)

    def test_empty_window_returns_empty(self):
        data = bytes(20 * 20 * 4)
        hits = self._scan(data, 10, 10, 20, 20, 3)
        assert hits == []

    def test_single_hit_at_center(self):
        w, h = 20, 20
        pixels = {(10, 10): (5, 0, 0)}
        data = _make_buffer(w, h, pixels)
        hits = self._scan(data, 10, 10, w, h, 3)
        assert len(hits) == 1
        assert hits[0][0] == (5, 0, 0)
        assert hits[0][1] == 0

    def test_circular_radius_excludes_corners(self):
        w, h = 20, 20
        pixels = {
            (10, 10): (1, 0, 0),
            (13, 10): (2, 0, 0),
            (14, 10): (3, 0, 0),
        }
        data = _make_buffer(w, h, pixels)
        hits = self._scan(data, 10, 10, w, h, 3)
        rgb_hits = [h[0] for h in hits]
        assert (1, 0, 0) in rgb_hits
        assert (2, 0, 0) in rgb_hits
        assert (3, 0, 0) not in rgb_hits

    def test_dist_sq_ordering(self):
        w, h = 20, 20
        pixels = {
            (10, 10): (1, 0, 0),
            (11, 10): (2, 0, 0),
            (12, 10): (3, 0, 0),
        }
        data = _make_buffer(w, h, pixels)
        hits = self._scan(data, 10, 10, w, h, 5)
        by_rgb = {h[0]: h[1] for h in hits}
        assert by_rgb[(1, 0, 0)] == 0
        assert by_rgb[(2, 0, 0)] == 1
        assert by_rgb[(3, 0, 0)] == 4

    def test_background_excluded(self):
        w, h = 20, 20
        pixels = {(10, 10): (0, 0, 0)}
        data = _make_buffer(w, h, pixels)
        hits = self._scan(data, 10, 10, w, h, 3)
        assert hits == []

    def test_clamped_at_edges(self):
        w, h = 10, 10
        pixels = {(0, 0): (1, 0, 0), (9, 9): (2, 0, 0)}
        data = _make_buffer(w, h, pixels)
        hits = self._scan(data, 0, 0, w, h, 5)
        assert any(h[0] == (1, 0, 0) for h in hits)
        hits = self._scan(data, 9, 9, w, h, 5)
        assert any(h[0] == (2, 0, 0) for h in hits)


class TestPickBufferScanWindowMatchesRegistry:
    """_scan_window output decodes correctly via PickRegistry.color_to_id."""

    def _scan(self, data: bytes, x: int, y: int, w: int, h: int, radius: int):
        return PickBuffer._scan_window(object(), data, x, y, w, h, radius)

    def test_pick_ids_decode_correctly(self):
        w, h = 20, 20
        pick_ids = [1, 5, 255, 256, 1000]
        pixels = {(10 + i, 10): ((pid & 0xFF), ((pid >> 8) & 0xFF), ((pid >> 16) & 0xFF))
                  for i, pid in enumerate(pick_ids)}
        data = _make_buffer(w, h, pixels)
        hits = self._scan(data, 12, 10, w, h, 5)
        decoded = {PickRegistry.color_to_id(r, g, b) for (r, g, b), _ in hits}
        for pid in pick_ids:
            assert pid in decoded
