"""Unit tests for FileMetadata and ModelSummary (domain metadata)."""

from __future__ import annotations

import pytest

from robotics_olp.domain.model.file_metadata import FileMetadata, ModelSummary


class TestFileMetadataFormatFileSize:
    """FileMetadata.format_file_size() human-readable bytes."""

    def test_none_returns_em_dash(self):
        meta = FileMetadata(file_name="x.stp", file_size_bytes=None)
        assert meta.format_file_size() == "—"

    def test_bytes(self):
        meta = FileMetadata(file_name="x.stp", file_size_bytes=100)
        assert meta.format_file_size() == "100 B"

    def test_kilobytes(self):
        meta = FileMetadata(file_name="x.stp", file_size_bytes=2048)
        assert meta.format_file_size() == "2.0 KB"

    def test_megabytes(self):
        meta = FileMetadata(file_name="x.stp", file_size_bytes=2 * 1024 * 1024)
        assert meta.format_file_size() == "2.0 MB"

    def test_fractional_kb(self):
        meta = FileMetadata(file_name="x.stp", file_size_bytes=1536)
        assert "1.5" in meta.format_file_size()
        assert "KB" in meta.format_file_size()


class TestModelSummary:
    """ModelSummary default and field semantics."""

    def test_defaults(self):
        s = ModelSummary()
        assert s.assemblies == 0
        assert s.parts == 0
        assert s.instances == 0
        assert s.faces == 0
        assert s.edges == 0
        assert s.vertices == 0

    def test_explicit_values(self):
        s = ModelSummary(
            assemblies=2,
            parts=5,
            instances=10,
            faces=100,
            edges=200,
            vertices=300,
        )
        assert s.assemblies == 2
        assert s.faces == 100
