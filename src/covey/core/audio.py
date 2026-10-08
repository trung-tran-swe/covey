"""Audio loading — decode any supported format to a numpy array via ffmpeg."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from covey.utils.exceptions import AudioError
from covey.utils.ffmpeg import SUPPORTED_FORMATS, decode_audio_to_array, get_audio_duration


class AudioLoader:
    """Load and validate audio files, producing numpy arrays for the pipeline."""

    def __init__(self, file_path: str | Path, target_sample_rate: int = 16000):
        self.file_path = Path(file_path)
        self.target_sample_rate = target_sample_rate

    def load(self) -> tuple[np.ndarray, int]:
        """Load the audio file and return (audio_array, sample_rate).

        The returned array is mono, float32, at the target sample rate.

        Raises AudioError if the file can't be loaded or the format is unsupported.
        """
        if not self.file_path.is_file():
            raise AudioError(f"Audio file not found: {self.file_path}")

        ext = self.file_path.suffix.lower()
        if ext not in SUPPORTED_FORMATS:
            raise AudioError(
                f"Unsupported audio format: {ext}. "
                f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
            )

        return decode_audio_to_array(self.file_path, self.target_sample_rate)

    @property
    def duration(self) -> float:
        """Get audio duration without fully loading the file."""
        return get_audio_duration(self.file_path)
