"""Timestamp formatting helpers for transcript output."""

from __future__ import annotations


def format_timestamp(seconds: float, style: str = "txt") -> str:
    """Format a duration in seconds as a timestamp string.

    Args:
        seconds: Duration in seconds (float).
        style: Format style — "txt" produces "HH:MM:SS", "srt" produces "HH:MM:SS,mmm".

    Returns:
        Formatted timestamp string.
    """
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)

    if style == "srt":
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
