"""Plain-text transcript formatter."""

from __future__ import annotations

import re

from covey.core.dataclasses import SegmentData, TranscriptionResult
from covey.core.timestamps import format_timestamp
from covey.formatters.base import Formatter

_TIMESTAMP_RE = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\]\s*(?:(.+?):\s*)?(.*)$")


def _parse_timestamp(timestr: str) -> float:
    """Parse 'HH:MM:SS' into seconds."""
    parts = timestr.split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


class TxtFormatter(Formatter):
    """Format transcript as plain text with timestamps and speaker labels.

    Output format:
        [00:00:12] Speaker 1: Let's start the meeting.
        [00:00:18] Speaker 2: Sounds good.
    """

    def format(self, result: TranscriptionResult) -> str:
        lines: list[str] = []
        for seg in result.segments:
            ts = format_timestamp(seg.start)
            if seg.speaker:
                lines.append(f"[{ts}] {seg.speaker}: {seg.text}")
            else:
                lines.append(f"[{ts}] {seg.text}")
        return "\n".join(lines) + "\n"

    def file_extension(self) -> str:
        return "txt"

    @staticmethod
    def parse(text: str) -> TranscriptionResult:
        """Parse a plain-text transcript back into a TranscriptionResult."""
        segments: list[SegmentData] = []
        for line in text.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            m = _TIMESTAMP_RE.match(line)
            if not m:
                continue
            h, m_, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
            start = h * 3600 + m_ * 60 + s
            speaker = m.group(4).strip() if m.group(4) else None
            seg_text = m.group(5).strip() if m.group(5) else ""
            if seg_text:
                segments.append(
                    SegmentData(
                        start=start,
                        end=start,
                        text=seg_text,
                        confidence=1.0,
                        speaker=speaker,
                    )
                )

        duration = segments[-1].start if segments else 0.0
        return TranscriptionResult(
            segments=segments,
            language="",
            language_probability=1.0,
            duration=duration,
        )
