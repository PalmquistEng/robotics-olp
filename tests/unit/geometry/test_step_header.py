"""Unit tests for STEP header parsing (pure parsing helpers)."""

from __future__ import annotations

from datetime import datetime

import pytest

from robotics_olp.geometry.step_header import (
    _extract_quoted_strings,
    _humanize_schema_name,
    _parse_file_description,
    _parse_file_name_section,
    _parse_file_schema,
    _parse_timestamp,
    parse_step_header,
)


class TestExtractQuotedStrings:
    """_extract_quoted_strings extracts STEP-style '...' strings."""

    def test_single_quoted(self):
        out = _extract_quoted_strings("'hello'")
        assert out == ["hello"]

    def test_escaped_quotes(self):
        out = _extract_quoted_strings("'it''s'")
        assert out == ["it's"]

    def test_multiple(self):
        out = _extract_quoted_strings("'a','b','c'")
        assert out == ["a", "b", "c"]

    def test_empty_returns_empty(self):
        out = _extract_quoted_strings("")
        assert out == []


class TestHumanizeSchemaName:
    """_humanize_schema_name converts AUTOMOTIVE_DESIGN to 'Automotive Design'."""

    def test_underscores_to_title(self):
        assert _humanize_schema_name("AUTOMOTIVE_DESIGN") == "Automotive Design"

    def test_empty_stays(self):
        assert _humanize_schema_name("") == ""

    def test_single_word(self):
        assert _humanize_schema_name("AP214") == "Ap214"


class TestParseFileNameSection:
    """_parse_file_name_section parses FILE_NAME(...) body."""

    def test_typical(self):
        text = "FILE_NAME ( 'model.stp', '2026-02-20T07:32:15', 'Author', 'Org', 'Pre', 'SolidWorks', 'Auth' );"
        out = _parse_file_name_section(text)
        assert out.name == "model.stp"
        assert out.time_stamp == "2026-02-20T07:32:15"
        assert out.author == "Author"
        assert out.organization == "Org"
        assert out.originating_system == "SolidWorks"

    def test_no_match_empty(self):
        out = _parse_file_name_section("FILE_DESCRIPTION ();")
        assert out.name is None


class TestParseFileDescription:
    """_parse_file_description extracts schema hint from FILE_DESCRIPTION."""

    def test_ap214(self):
        text = "FILE_DESCRIPTION ( ('STEP AP214'), 'assembly' );"
        out = _parse_file_description(text)
        assert out == "STEP AP214"

    def test_no_match_none(self):
        assert _parse_file_description("FILE_NAME ( 'x' );") is None


class TestParseFileSchema:
    """_parse_file_schema returns human-readable schema string."""

    def test_ap214_with_brace(self):
        text = "FILE_SCHEMA ( ('AUTOMOTIVE_DESIGN { 1 0 10303 214 3 1 1 }'));"
        out = _parse_file_schema(text)
        assert out == "STEP AP214 (Automotive Design)"

    def test_ap242_style(self):
        text = "FILE_SCHEMA ( ('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));"
        out = _parse_file_schema(text)
        assert "AP242" in out

    def test_no_match_none(self):
        out = _parse_file_schema("FILE_DESCRIPTION ();")
        assert out is None


class TestParseTimestamp:
    """_parse_timestamp parses ISO-like timestamps."""

    def test_iso_seconds(self):
        out = _parse_timestamp("2026-02-20T07:32:15")
        assert out == datetime(2026, 2, 20, 7, 32, 15)

    def test_none_returns_none(self):
        assert _parse_timestamp(None) is None

    def test_empty_returns_none(self):
        assert _parse_timestamp("") is None

    def test_invalid_returns_none(self):
        assert _parse_timestamp("not-a-date") is None


class TestParseStepHeader:
    """parse_step_header returns StepHeaderResult; requires real path."""

    def test_missing_file_returns_defaults(self, tmp_path):
        path = tmp_path / "nonexistent.stp"
        out = parse_step_header(path)
        assert out.file_name == "nonexistent.stp"

    def test_minimal_step_file(self, tmp_path):
        path = tmp_path / "minimal.stp"
        path.write_text(
            "ISO-10303-21;\n"
            "HEADER;\n"
            "FILE_DESCRIPTION(('STEP AP214'));\n"
            "FILE_NAME('minimal.stp','2026-02-18T12:00:00','u','u','Pre','System','');\n"
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 3 1 1 }'));\n"
            "ENDSEC;\n"
        )
        out = parse_step_header(path)
        assert out.file_name == "minimal.stp"
        assert "AP214" in (out.file_schema or "")
        assert out.export_date == datetime(2026, 2, 18, 12, 0, 0)

    def test_fallback_to_file_description_when_no_schema(self, tmp_path):
        """When FILE_SCHEMA is missing, schema comes from FILE_DESCRIPTION."""
        path = tmp_path / "desc_only.stp"
        path.write_text(
            "ISO-10303-21;\n"
            "HEADER;\n"
            "FILE_DESCRIPTION(('STEP AP242'));\n"
            "FILE_NAME('x.stp','2026-01-01T00:00:00','','','','','');\n"
            "ENDSEC;\n"
        )
        out = parse_step_header(path)
        assert out.file_schema == "STEP AP242"
