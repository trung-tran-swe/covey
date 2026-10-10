"""Speaker alignment — assign speaker labels to transcript segments via temporal overlap."""

from __future__ import annotations

import dataclasses
import logging

from covey.core.dataclasses import SegmentData, SpeakerSegment

logger = logging.getLogger(__name__)

# Minimum overlap (seconds) required to assign a speaker to a segment
MIN_OVERLAP_THRESHOLD = 0.1


def align_segments(
        transcript_segments: list[SegmentData],
        diarization_segments: list[SpeakerSegment],
) -> list[SegmentData]:
    """Assign speaker labels to transcription segments based on temporal overlap.

    For each transcript segment, finds which speaker has the most temporal overlap
    and assigns that speaker's normalized label.

    Args:
        transcript_segments: Segments from transcription (without speaker labels).
        diarization_segments: Raw speaker segments from diarization.

    Returns:
        New list of SegmentData with speaker fields populated.
    """
    if not diarization_segments:
        logger.info("No diarization segments — skipping speaker alignment")
        return transcript_segments

    # Map raw speaker IDs to friendly labels like "Speaker 1"
    speaker_map = _build_speaker_map(diarization_segments)

    result: list[SegmentData] = []
    for seg in transcript_segments:
        best_speaker_raw = _find_best_speaker(seg.start, seg.end, diarization_segments)
        speaker_label = speaker_map.get(best_speaker_raw) if best_speaker_raw else None
        result.append(dataclasses.replace(seg, speaker=speaker_label))

    return result


def _find_best_speaker(
        seg_start: float,
        seg_end: float,
        speaker_segments: list[SpeakerSegment],
) -> str | None:
    """Find the speaker with the most temporal overlap with the given time range.

    Returns the raw speaker_id with the greatest total overlap, or None if
    no speaker exceeds the minimum overlap threshold.
    """
    overlap_by_speaker: dict[str, float] = {}
    for spk_seg in speaker_segments:
        overlap = _compute_overlap(seg_start, seg_end, spk_seg.start, spk_seg.end)
        if overlap > 0:
            overlap_by_speaker[spk_seg.speaker_id] = (
                    overlap_by_speaker.get(spk_seg.speaker_id, 0.0) + overlap
            )

    if not overlap_by_speaker:
        return None

    best_speaker = max(overlap_by_speaker, key=lambda k: overlap_by_speaker[k])
    best_overlap = overlap_by_speaker[best_speaker]

    if best_overlap < MIN_OVERLAP_THRESHOLD:
        return None

    return best_speaker


def _compute_overlap(
        a_start: float,
        a_end: float,
        b_start: float,
        b_end: float,
) -> float:
    """Compute the overlap duration (seconds) between two time intervals."""
    overlap_start = max(a_start, b_start)
    overlap_end = min(a_end, b_end)
    return max(0.0, overlap_end - overlap_start)


def _build_speaker_map(
        speaker_segments: list[SpeakerSegment],
) -> dict[str, str]:
    """Map raw speaker IDs to friendly labels, numbered by first appearance.

    e.g. 'SPEAKER_00' -> 'Speaker 1', 'SPEAKER_01' -> 'Speaker 2'.
    """
    seen: dict[str, str] = {}
    counter = 1
    for seg in speaker_segments:
        if seg.speaker_id not in seen:
            seen[seg.speaker_id] = f"Speaker {counter}"
            counter += 1
    return seen
