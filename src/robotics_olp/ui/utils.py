"""UI utilities: formatting, display helpers."""

from __future__ import annotations


def format_number(value: float | None, decimals: int = 3, unit: str = "") -> str:
    """Format a number with optional unit, stripping trailing zeros.

    Examples:
        format_number(500.1, 3) -> "500.1"
        format_number(500.0, 3) -> "500"
        format_number(500.1, 3, "mm") -> "500.1 mm"
    """
    if value is None:
        return "—"
    s = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
    return f"{s} {unit}".strip()
