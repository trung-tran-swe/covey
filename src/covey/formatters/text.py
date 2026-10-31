"""Plain-text transcript formatter."""

from __future__ import annotations

import re

from covey.core.dataclasses import SegmentData, TranscriptionResult
from covey.core.timestamps import format_timestamp
from covey.formatters.base import Formatter
from covey.utils.exceptions import TranscriptFormatError

_TIMESTAMP_RE = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\]\s*(?:(.+?):\s*)?(.*)$")

# Header used by transcript exports: "<speaker> (mm:ss)".  The first
# component is minutes for mm:ss but hours for the optional hh:mm:ss form.
_SPEAKER_TIME_RE = re.compile(
    r"^(?P<speaker>.+?)\s*\((?P<timestamp>\d{1,3}:\d{2}(?::\d{2})?)\)\s*$"
)


def _parse_timestamp(timestr: str) -> float:
    """Parse 'HH:MM:SS' into seconds."""
    parts = timestr.split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def _parse_speaker_timestamp(value: str, line_number: int) -> float:
    """Parse a ``mm:ss`` (or ``hh:mm:ss``) header timestamp into seconds."""
    parts = [int(part) for part in value.split(":")]

    if len(parts) == 2:
        minutes, seconds = parts
        if seconds >= 60:
            raise TranscriptFormatError(
                f"line {line_number}: seconds must be below 60 in '{value}'"
            )
        return minutes * 60 + seconds

    hours, minutes, seconds = parts
    if minutes >= 60 or seconds >= 60:
        raise TranscriptFormatError(
            f"line {line_number}: minutes and seconds must be below 60 in '{value}'"
        )
    return hours * 3600 + minutes * 60 + seconds


def parse_transcript_txt(text: str) -> TranscriptionResult:
    """Parse a transcript export in the ``<speaker> (mm:ss)`` format.

    The expected layout is a header line followed by the spoken text, with a
    blank line between turns (blank lines are optional; after one, the next
    line must be another header)::

        John (00:00)
        Hi

        Joe (00:10)
        Hello

    Raises:
        TranscriptFormatError: When the text does not follow this format.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    entries: list[tuple[int, str, float, list[str]]] = []
    current: tuple[int, str, float, list[str]] | None = None
    expect_header = False

    for line_number, raw_line in enumerate(normalized.split("\n"), start=1):
        line = raw_line.strip()
        if not line:
            # A blank line separates turns; the next line must be a header.
            if current is not None:
                expect_header = True
            continue

        match = _SPEAKER_TIME_RE.match(line)
        if match is not None:
            speaker = match.group("speaker").strip()
            if not speaker:
                raise TranscriptFormatError(f"line {line_number}: missing speaker name")
            start = _parse_speaker_timestamp(match.group("timestamp"), line_number)
            current = (line_number, speaker, start, [])
            entries.append(current)
            expect_header = False
        elif current is None:
            raise TranscriptFormatError(
                f"line {line_number}: expected a '<speaker> (mm:ss)' header, got {line!r}"
            )
        elif expect_header:
            raise TranscriptFormatError(
                f"line {line_number}: expected a '<speaker> (mm:ss)' header after "
                f"a blank line, got {line!r}"
            )
        else:
            current[3].append(line)

    if not entries:
        raise TranscriptFormatError("no transcript entries found")

    segments: list[SegmentData] = []
    for line_number, speaker, start, text_lines in entries:
        if not text_lines:
            raise TranscriptFormatError(f"line {line_number}: missing text for {speaker!r}")

        # Only a start time is available; use it for the end as well, matching
        # the other plain-text transcript parser.
        segments.append(
            SegmentData(
                start=start,
                end=start,
                text=" ".join(text_lines),
                confidence=1.0,
                speaker=speaker,
            )
        )

    return TranscriptionResult(
        segments=segments,
        language="",
        language_probability=1.0,
        duration=segments[-1].start,
        num_speakers=len({segment.speaker for segment in segments if segment.speaker}),
    )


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
        """Parse a plain-text transcript back into a TranscriptionResult.

        Supports both the app's own ``[HH:MM:SS] Speaker: text`` output and
        transcript files that use the ``<speaker> (mm:ss)`` header format.
        """
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
        if _SPEAKER_TIME_RE.match(first_line.lstrip("\ufeff")):
            return parse_transcript_txt(text)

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
