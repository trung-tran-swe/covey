"""SRT subtitle formatter."""

from __future__ import annotations

import re

from covey.core.dataclasses import SegmentData, TranscriptionResult
from covey.core.timestamps import format_timestamp
from covey.formatters.base import Formatter

_SRT_TS_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})")
_SPEAKER_RE = re.compile(r"^(.+?):\s*(.*)$")


def _parse_srt_timestamp(timestr: str) -> float:
    """Parse 'HH:MM:SS,mmm' into seconds."""
    m = _SRT_TS_RE.match(timestr)
    if not m:
        return 0.0
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000


class SrtFormatter(Formatter):
    """Format transcript as SRT subtitles.

    Standard indexed subtitle blocks with optional speaker prefix:
        1
        00:00:12,000 --> 00:00:15,500
        Speaker 1: Let's start the meeting.

        2
        00:00:18,000 --> 00:00:22,300
        Speaker 2: Sounds good.
    """

    def format(self, result: TranscriptionResult) -> str:
        blocks: list[str] = []
        for i, seg in enumerate(result.segments, 1):
            start_ts = format_timestamp(seg.start, style="srt")
            end_ts = format_timestamp(seg.end, style="srt")
            speaker_prefix = f"{seg.speaker}: " if seg.speaker else ""
            blocks.append(f"{i}\n{start_ts} --> {end_ts}\n{speaker_prefix}{seg.text}\n")
        return "\n".join(blocks) + "\n"

    def file_extension(self) -> str:
        return "srt"

    @staticmethod
    def parse(text: str) -> TranscriptionResult:
        """Parse an SRT file back into a TranscriptionResult."""
        segments: list[SegmentData] = []
        blocks = text.strip().split("\n\n")
        for block in blocks:
            lines = block.strip().splitlines()
            if len(lines) < 3:
                continue

            # Line 0: index (skip)
            # Line 1: timestamps
            ts_line = lines[1]
            parts = ts_line.split("-->")
            if len(parts) != 2:
                continue
            start = _parse_srt_timestamp(parts[0].strip())
            end = _parse_srt_timestamp(parts[1].strip())

            # Lines 2+: text with optional speaker prefix
            text_lines = lines[2:]
            full_text = " ".join(text_lines)

            speaker: str | None = None
            sm = _SPEAKER_RE.match(full_text)
            if sm and ":" in sm.group(1):
                speaker = sm.group(1).strip()
                full_text = sm.group(2).strip()
            else:
                # Try matching without regex (e.g. "Speaker 1: text")
                if ": " in full_text:
                    prefix, rest = full_text.split(": ", 1)
                    # Simple heuristic: if prefix looks like a speaker label
                    if "speaker" in prefix.lower() or prefix.replace(" ", "").isalnum():
                        speaker = prefix.strip()
                        full_text = rest.strip()

            if full_text:
                segments.append(
                    SegmentData(
                        start=start,
                        end=end,
                        text=full_text,
                        confidence=1.0,
                        speaker=speaker,
                    )
                )

        duration = segments[-1].end if segments else 0.0
        return TranscriptionResult(
            segments=segments,
            language="",
            language_probability=1.0,
            duration=duration,
        )
