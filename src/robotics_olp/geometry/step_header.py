"""
Parse STEP file header for metadata (FILE_NAME, FILE_DESCRIPTION, FILE_SCHEMA).

Uses text-based parsing for robustness across PythonOCC versions. Reads the first
~200 lines and extracts originating_system, schema, export date, author, organization.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path


def _read_header_lines(path: Path, max_lines: int = 200) -> str:
    """Read the first lines of a STEP file as text."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = []
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            lines.append(line)
    return "".join(lines)


def _extract_quoted_strings(text: str) -> list[str]:
    """Extract quoted strings from STEP-style content: 'value' or ('a','b').

    STEP escapes a single quote by doubling it (''); we unescape to one quote.
    """
    # Match '...' (non-greedy), handling escaped quotes
    pattern = r"'([^']*(?:''[^']*)*)'"
    raw = re.findall(pattern, text)
    return [s.replace("''", "'") for s in raw]


def _parse_file_name_section(header_text: str) -> dict[str, str | None]:
    """Parse FILE_NAME(...) section. Returns dict with keys from STEP spec."""
    match = re.search(r"FILE_NAME\s*\((.*?)\)\s*;", header_text, re.DOTALL)
    if not match:
        return {}

    body = match.group(1)
    strings = _extract_quoted_strings(body)

    # STEP FILE_NAME order: name, time_stamp, author, organization,
    # preprocessor_version, originating_system, authorization
    result: dict[str, str | None] = {
        "name": None,
        "time_stamp": None,
        "author": None,
        "organization": None,
        "preprocessor_version": None,
        "originating_system": None,
    }
    keys = ["name", "time_stamp", "author", "organization", "preprocessor_version", "originating_system"]
    for i, key in enumerate(keys):
        if i < len(strings):
            val = strings[i].strip()
            if val:
                result[key] = val
    return result


def _parse_file_description(header_text: str) -> str | None:
    """Extract schema hint from FILE_DESCRIPTION, e.g. 'STEP AP214' or 'STEP AP242'."""
    match = re.search(r"FILE_DESCRIPTION\s*\(\s*\(\s*'([^']+)'", header_text)
    if match:
        return match.group(1).strip()
    return None


def _humanize_schema_name(name: str) -> str:
    """Convert AUTOMOTIVE_DESIGN to 'Automotive Design'."""
    return name.replace("_", " ").strip().title() or name


def _parse_file_schema(header_text: str) -> str | None:
    """Parse FILE_SCHEMA and return human-readable value like 'STEP AP214 (Automotive Design)'.

    Handles formats:
      - 'AUTOMOTIVE_DESIGN { 1 0 10303 214 3 1 1 }' -> STEP AP214 (Automotive Design)
      - 'AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF' -> STEP AP242
    """
    match = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", header_text)
    if not match:
        return None

    raw = match.group(1).strip()

    # Extract AP number from { 1 0 10303 214 3 1 1 } pattern
    ap_match = re.search(r"10303\s+(\d{3})", raw)
    ap_num = ap_match.group(1) if ap_match else None

    # Schema name is the part before '{' (e.g. AUTOMOTIVE_DESIGN)
    name_part = raw.split("{")[0].strip() if "{" in raw else raw

    if ap_num:
        human_name = _humanize_schema_name(name_part) if name_part else ""
        if human_name:
            return f"STEP AP{ap_num} ({human_name})"
        return f"STEP AP{ap_num}"

    # Fallback: AP242_MANAGED... style
    for prefix in ("AP242", "AP214", "AP203"):
        if prefix in raw:
            return f"STEP {prefix}"
    return raw


def _parse_timestamp(ts: str | None) -> datetime | None:
    """Parse STEP timestamp like '2026-02-20T07:32:15'."""
    if not ts:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(ts.strip()[:19], fmt)
        except ValueError:
            continue
    return None


def parse_step_header(file_path: str | Path) -> dict:
    """Parse STEP file header and return metadata dict.

    Returns dict with: file_name, schema, authoring_system, export_date, author,
    organization, preprocessor_version. Values are None when not found.
    """
    path = Path(file_path)
    if not path.exists():
        return {}

    text = _read_header_lines(path)
    file_name_data = _parse_file_name_section(text)
    schema = _parse_file_schema(text) or _parse_file_description(text)

    ts = file_name_data.get("time_stamp")
    export_date = _parse_timestamp(ts) if isinstance(ts, str) else None

    return {
        "file_name": file_name_data.get("name") or path.name,
        "schema": schema,
        "authoring_system": file_name_data.get("originating_system")
        or file_name_data.get("preprocessor_version"),
        "preprocessor_version": file_name_data.get("preprocessor_version"),
        "export_date": export_date,
        "author": file_name_data.get("author"),
        "organization": file_name_data.get("organization"),
    }
