"""Unit tests for geometry transform helpers (rigid_safe_4x4)."""

from __future__ import annotations

import numpy as np
import pytest

from robotics_olp.geometry.transform import rigid_safe_4x4


class TestRigidSafe4x4:
    """rigid_safe_4x4 returns identity for invalid inputs, otherwise the matrix."""

    def test_identity_passthrough(self):
        I = np.eye(4, dtype=np.float64)
        out = rigid_safe_4x4(I)
        np.testing.assert_array_almost_equal(out, I)

    def test_valid_rigid_passthrough(self):
        # Rotation 90° around Z
        c, s = 0.0, 1.0
        tr = np.array(
            [
                [c, -s, 0, 10],
                [s, c, 0, 20],
                [0, 0, 1, 30],
                [0, 0, 0, 1],
            ],
            dtype=np.float64,
        )
        out = rigid_safe_4x4(tr)
        np.testing.assert_array_almost_equal(out, tr)

    def test_wrong_size_returns_identity(self):
        out = rigid_safe_4x4(np.array([1.0, 2.0, 3.0]))
        np.testing.assert_array_almost_equal(out, np.eye(4))

    def test_flat_16_elements_reshaped(self):
        tr = np.eye(4, dtype=np.float64).ravel()
        out = rigid_safe_4x4(tr)
        np.testing.assert_array_almost_equal(out, np.eye(4))

    def test_non_finite_returns_identity(self):
        tr = np.eye(4, dtype=np.float64)
        tr[0, 0] = np.nan
        out = rigid_safe_4x4(tr)
        np.testing.assert_array_almost_equal(out, np.eye(4))

    def test_singular_det_returns_identity(self):
        # Zero determinant (singular)
        tr = np.eye(4, dtype=np.float64)
        tr[2, 2] = 0.0
        out = rigid_safe_4x4(tr)
        np.testing.assert_array_almost_equal(out, np.eye(4))

    def test_scaling_det_returns_identity(self):
        # Scale 2 -> det = 8, not rigid
        tr = np.eye(4, dtype=np.float64)
        tr[0, 0] = 2.0
        out = rigid_safe_4x4(tr)
        np.testing.assert_array_almost_equal(out, np.eye(4))
