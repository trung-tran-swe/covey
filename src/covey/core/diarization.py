"""Speaker diarization — pyannote.audio wrapper for identifying speakers."""

from __future__ import annotations

import logging
from pathlib import Path

from covey.core import SpeakerSegment
from covey.utils.exceptions import DiarizationError

logger = logging.getLogger(__name__)


class Diarizer:
    """Wrapper around pyannote.audio for speaker diarization.

    Requires a HuggingFace token with access to the pyannote/speaker-diarization-3.1 model.
    """

    PIPELINE_NAME = "pyannote/speaker-diarization-3.1"

    def __init__(self, hf_token: str | None, device: str = "auto"):
        if not hf_token or not hf_token.strip():
            raise DiarizationError("HuggingFace token is required for speaker diarization.")
        self.hf_token = hf_token.strip()
        self.device = device
        self._pipeline = None

    def load_pipeline(self) -> None:
        """Load the pyannote diarization pipeline.

        Raises DiarizationError if the pipeline fails to load (bad token, no license, etc.).
        """
        try:
            from pyannote.audio import Pipeline
        except ImportError:
            raise DiarizationError(
                "pyannote.audio is not installed. Run: pip install covey[diarization]"
            )

        # Set token globally — huggingface_hub and pyannote sub-downloads both read
        # HF_TOKEN from the environment for every download.
        import os

        os.environ["HF_TOKEN"] = self.hf_token

        try:
            import huggingface_hub

            huggingface_hub.login(token=self.hf_token, add_to_git_credential=False)
        except Exception:
            pass

        try:
            logger.info("Loading diarization pipeline: %s", self.PIPELINE_NAME)
            self._pipeline = Pipeline.from_pretrained(
                self.PIPELINE_NAME,
                token=self.hf_token,
            )

            # Move the pipeline to the desired device if not "auto".
            # pyannote 4.x does not accept `device` in from_pretrained();
            # instead we call pipeline.to(torch.device) after loading.
            if self.device == "cpu":
                import torch

                logger.info("Moving diarization pipeline to CPU")
                self._pipeline.to(torch.device("cpu"))
            elif self.device == "cuda":
                import torch

                self._pipeline.to(torch.device("cuda"))
        except Exception as e:
            msg = str(e)
            if "401" in msg or "Unauthorized" in msg or "token" in msg.lower():
                raise DiarizationError(
                    "Invalid or expired HuggingFace token. Check your COVEY_HF_TOKEN in .env."
                ) from e
            if "403" in msg or "Forbidden" in msg or "gated" in msg.lower():
                raise DiarizationError(
                    "Access denied to a gated model. Accept the licenses at:\n"
                    "  • https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                    "  • https://huggingface.co/pyannote/speaker-diarization-community-1\n"
                    "Then restart the app."
                ) from e
            raise DiarizationError(f"Failed to load diarization pipeline: {e}") from e

    def diarize(
        self,
        audio_path: str | Path | None = None,
        waveform: "np.ndarray | None" = None,
        sample_rate: int = 16000,
    ) -> list[SpeakerSegment]:
        """Run speaker diarization on an audio file or pre-loaded waveform.

        Args:
            audio_path: Path to the audio file. Requires torchcodec for decoding.
            waveform: Float32 mono audio array. Bypasses torchcodec — preferred on CPU.
            sample_rate: Sample rate of the waveform (default 16000).

        Returns:
            List of SpeakerSegment with start, end, and raw speaker_id.

        Raises DiarizationError on failure.
        """
        if self._pipeline is None:
            raise DiarizationError("Diarization pipeline not loaded. Call load_pipeline() first.")

        # Build the pipeline input: prefer pre-loaded waveform to avoid torchcodec dependency.
        if waveform is not None:
            import numpy as np
            import torch

            arr = np.asarray(waveform, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)  # (time,) → (1, time)
            pipeline_input = {
                "waveform": torch.from_numpy(arr),
                "sample_rate": sample_rate,
            }
        elif audio_path is not None:
            audio_path = Path(audio_path)
            if not audio_path.is_file():
                raise DiarizationError(f"Audio file not found: {audio_path}")
            pipeline_input = str(audio_path)
        else:
            raise DiarizationError("Either audio_path or waveform must be provided.")

        try:
            logger.info("Running diarization...")
            result = self._pipeline(pipeline_input)

            # pyannote 4.x returns a DiarizeOutput; speaker diarization is under
            # .speaker_diarization (a pyannote.core.annotation.Annotation)
            annotation = result.speaker_diarization

            segments: list[SpeakerSegment] = []
            for turn, _, speaker in annotation.itertracks(yield_label=True):
                segments.append(
                    SpeakerSegment(
                        start=turn.start,
                        end=turn.end,
                        speaker_id=speaker,
                    )
                )

            logger.info("Diarization found %d speaker segments", len(segments))
            return segments

        except Exception as e:
            raise DiarizationError(f"Diarization failed: {e}") from e
