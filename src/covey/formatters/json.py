"""JSON transcript formatter (schema v1.0)."""

from __future__ import annotations

import json

from covey.core.dataclasses import SegmentData, TranscriptionResult, WordData
from covey.formatters.base import Formatter


class JsonFormatter(Formatter):
    """Format transcript as JSON with full metadata and word-level details.

    Follows schema v1.0: version, audio_file, duration, language, num_speakers,
    and segments[] with word-level timestamps and confidence.
    """

    SCHEMA_VERSION = "1.0"

    def format(self, result: TranscriptionResult) -> str:
        data: dict[str, object] = {
            "version": self.SCHEMA_VERSION,
            "audio_file": result.audio_file,
            "duration": result.duration,
            "language": result.language,
            "language_probability": result.language_probability,
            "num_speakers": result.num_speakers,
            "segments": [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "speaker": seg.speaker,
                    "text": seg.text,
                    "confidence": seg.confidence,
                    "words": [
                        {
                            "text": w.text,
                            "start": w.start,
                            "end": w.end,
                            "probability": w.probability,
                        }
                        for w in seg.words
                    ],
                }
                for seg in result.segments
            ],
        }
        return json.dumps(data, indent=2, ensure_ascii=False) + "\n"

    def file_extension(self) -> str:
        return "covey"

    @staticmethod
    def parse(text: str) -> TranscriptionResult:
        """Parse a JSON transcript back into a TranscriptionResult."""
        data = json.loads(text)

        segments: list[SegmentData] = []
        for s in data.get("segments", []):
            words = [
                WordData(
                    text=w["text"],
                    start=w.get("start", s["start"]),
                    end=w.get("end", s["end"]),
                    probability=w.get("probability", 1.0),
                )
                for w in s.get("words", [])
            ]
            segments.append(
                SegmentData(
                    start=s["start"],
                    end=s.get("end", s["start"]),
                    text=s["text"],
                    confidence=s.get("confidence", 1.0),
                    speaker=s.get("speaker"),
                    words=words,
                )
            )

        return TranscriptionResult(
            segments=segments,
            language=data.get("language", ""),
            language_probability=data.get("language_probability", 1.0),
            duration=data.get("duration", 0.0),
            audio_file=data.get("audio_file"),
            num_speakers=data.get("num_speakers"),
        )
