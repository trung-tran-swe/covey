"""Core data model — dataclasses for the transcription pipeline.

These types flow through the entire pipeline:
    audio → transcription → diarization → alignment → formatting
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class WordData:
    """A single word with its timestamp and confidence."""

    text: str
    start: float  # seconds from audio start
    end: float  # seconds from audio start
    probability: float  # 0.0 to 1.0


@dataclass
class SegmentData:
    """A transcript segment — one spoken utterance, possibly with a speaker label."""

    start: float  # seconds
    end: float  # seconds
    text: str
    confidence: float  # 0.0 to 1.0, average over words
    speaker: str | None = None  # "Speaker 1", "Speaker N", or None if no diarization
    words: list[WordData] = field(default_factory=list)


@dataclass
class SpeakerSegment:
    """Raw diarization segment — a time range with a speaker label."""

    start: float  # seconds
    end: float  # seconds
    speaker_id: str  # e.g. "SPEAKER_00" (raw pyannote label)


@dataclass
class TranscriptionResult:
    """Complete transcription pipeline output."""

    segments: list[SegmentData]
    language: str
    language_probability: float
    duration: float  # total audio duration in seconds
    audio_file: str | None = None
    num_speakers: int | None = None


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
