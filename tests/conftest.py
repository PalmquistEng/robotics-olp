"""Pytest configuration and shared fixtures."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest


@pytest.fixture
def root_assembly_id():
    """A stable ID for the root assembly in selection tests."""
    return uuid4()


@pytest.fixture
def instance_id():
    """A stable ID for a component instance in selection tests."""
    return uuid4()


@pytest.fixture
def test_resources_dir() -> Path:
    """Path to tests/resources (test model catalog)."""
    return Path(__file__).resolve().parent / "resources"
