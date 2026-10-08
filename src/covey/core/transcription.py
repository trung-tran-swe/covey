"""Transcription engine — faster-whisper wrapper with GPU/CPU auto-detection."""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np

from covey.core import SegmentData, TranscriptionResult, WordData
from covey.utils.exceptions import TranscriptionError

logger = logging.getLogger(__name__)


class Transcriber:
    """Wrapper around faster-whisper for speech-to-text transcription.

    Handles model loading, GPU/CPU auto-detection, and segment-level progress.
    """

    # Fallback configuration when running on CPU
    CPU_FALLBACK_SIZE = "medium"
    CPU_FALLBACK_COMPUTE = "int8"

    def __init__(
        self,
        model_size: str = "large-v3",
        device: str = "auto",
        compute_type: str = "auto",
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None
        self._resolved_device: str = "cpu"
        self._resolved_compute: str = "int8"
        # Human-readable reason the resolved model/device differs from what was
        # requested (CPU downgrade or GPU→CPU fallback). Empty when unchanged.
        self.fallback_reason: str = ""

    def load_model(self) -> None:
        """Load the faster-whisper model, resolving device and compute type.

        Runs a quick CUDA smoke test after loading. If CUDA fails (e.g. missing
        libcublas.so.12), automatically falls back to CPU.

        Raises TranscriptionError if the model fails on both CUDA and CPU.
        """
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise TranscriptionError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            )

        self.fallback_reason = ""
        resolved_device, resolved_compute = self._resolve_device_and_compute()

        try:
            self._load_on_device(WhisperModel, resolved_device, resolved_compute)
        except Exception as e:
            if resolved_device == "cuda":
                logger.warning(
                    "CUDA failed (%s), falling back to CPU", e
                )
                reason = f"GPU unavailable ({self._summarize_cuda_failure(e)}) — using CPU"
                resolved_device, resolved_compute = self._cpu_device_fallback()
                # _cpu_device_fallback records a model downgrade, if any.
                self.fallback_reason = (
                    f"{reason}; {self.fallback_reason}" if self.fallback_reason else reason
                )
                try:
                    self._load_on_device(
                        WhisperModel, resolved_device, resolved_compute
                    )
                except Exception as e2:
                    raise TranscriptionError(
                        f"Failed to load Whisper model '{self.model_size}' "
                        f"on both CUDA and CPU: {e2}"
                    ) from e2
            else:
                raise TranscriptionError(
                    f"Failed to load Whisper model '{self.model_size}' "
                    f"on {resolved_device}/{resolved_compute}: {e}"
                ) from e

    def _load_on_device(
        self, whisper_model_cls: object, device: str, compute_type: str
    ) -> None:
        """Load model and run a smoke test to verify the device works."""
        logger.info(
            "Loading Whisper model: size=%s device=%s compute=%s",
            self.model_size,
            device,
            compute_type,
        )
        self._model = whisper_model_cls(
            self.model_size,
            device=device,
            compute_type=compute_type,
        )
        self._resolved_device = device
        self._resolved_compute = compute_type

        # Smoke test: if on CUDA, run a tiny inference to catch missing CUDA
        # libraries (e.g. libcublas.so.12) before real transcription starts
        if device == "cuda":
            dummy = np.zeros(1600, dtype=np.float32)  # 0.1s at 16kHz
            try:
                segments, _ = self._model.transcribe(dummy, language="en")
                next(iter(segments))
                logger.info("CUDA smoke test passed")
            except StopIteration:
                logger.info("CUDA smoke test passed (no speech)")
            except Exception as e:
                self._model = None
                raise TranscriptionError(
                    f"CUDA smoke test failed: {e}"
                ) from e

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
        beam_size: int = 5,
        vad_filter: bool = True,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> TranscriptionResult:
        """Transcribe audio and return a TranscriptionResult.

        Args:
            audio: Float32 mono audio array.
            sample_rate: Sample rate of the audio.
            language: Language code or None for auto-detection.
            beam_size: Beam size for decoding.
            vad_filter: Enable voice activity detection to filter silence.
            progress_callback: Optional callback(current_seconds, total_seconds)
                called after each segment is transcribed.

        Returns:
            TranscriptionResult with segments (without speaker labels).

        Raises TranscriptionError on failure.
        """
        if self._model is None:
            raise TranscriptionError("Model not loaded. Call load_model() first.")

        try:
            segments_generator, info = self._model.transcribe(
                audio,
                language=language,
                beam_size=beam_size,
                vad_filter=vad_filter,
                word_timestamps=True,
            )

            duration = audio.shape[0] / sample_rate if sample_rate > 0 else 0.0

            segments: list[SegmentData] = []
            for seg in segments_generator:
                words = [
                    WordData(
                        text=w.word,
                        start=w.start,
                        end=w.end,
                        probability=w.probability,
                    )
                    for w in (seg.words or [])
                ]
                segments.append(
                    SegmentData(
                        start=seg.start,
                        end=seg.end,
                        text=seg.text.strip(),
                        confidence=seg.avg_logprob,
                        words=words,
                    )
                )
                if progress_callback is not None:
                    progress_callback(int(seg.end), int(duration))

            return TranscriptionResult(
                segments=segments,
                language=info.language,
                language_probability=info.language_probability,
                duration=duration,
            )

        except Exception as e:
            raise TranscriptionError(f"Transcription failed: {e}") from e

    def _resolve_device_and_compute(self) -> tuple[str, str]:
        """Determine device and compute type based on settings and available hardware.

        Resolution logic:
        - 'auto' device: use 'cuda' if available, else 'cpu'
        - 'auto' compute: use 'float16' on GPU, 'int8' on CPU
        - On CPU: if model is 'large-v3', downgrade to 'medium' for practical runtimes
        """
        if self.device == "cuda":
            return "cuda", self._resolve_compute("cuda")
        if self.device == "cpu":
            return self._cpu_device_fallback()

        # 'auto' — detect
        if self._cuda_available():
            logger.info("Using GPU")
            return "cuda", self._resolve_compute("cuda")

        return self._cpu_device_fallback()

    def _cpu_device_fallback(self) -> tuple[str, str]:
        """Determine CPU settings, possibly downgrading the model."""
        compute = self._resolve_compute("cpu")
        if self.model_size == "large-v3":
            logger.info(
                "CPU detected — downgrading model from large-v3 to %s (%s)",
                self.CPU_FALLBACK_SIZE,
                self.CPU_FALLBACK_COMPUTE,
            )
            self.model_size = self.CPU_FALLBACK_SIZE
            compute = self.CPU_FALLBACK_COMPUTE
            self.fallback_reason = (
                f"'large-v3' is too slow on CPU — using '{self.model_size}' ({compute})"
            )
        return "cpu", compute

    def _resolve_compute(self, device: str) -> str:
        """Resolve compute type for a given device."""
        if self.compute_type != "auto":
            return self.compute_type
        return "float16" if device == "cuda" else "int8"

    @staticmethod
    def _summarize_cuda_failure(error: Exception) -> str:
        """Reduce a CUDA load failure to a concise, user-facing reason."""
        msg = str(error).lower()
        if "out of memory" in msg or "oom" in msg:
            return "GPU out of memory"
        if "libcublas" in msg or "cublas" in msg:
            return "missing CUDA library (libcublas)"
        if "no compatible" in msg or "driver" in msg:
            return "no compatible GPU driver"
        # Fall back to the first line of the original message, trimmed
        first_line = str(error).strip().splitlines()[0] if str(error).strip() else "unknown error"
        return first_line[:80]

    @staticmethod
    def _cuda_available() -> bool:
        """Check if ctranslate2 was built with CUDA support.

        Uses ctranslate2 directly — torch having CUDA does not mean
        ctranslate2 can use it (they are separate installs).
        """
        try:
            import ctranslate2

            supported = ctranslate2.get_supported_compute_types("cuda")
            return bool(supported)
        except ImportError:
            return False
        except Exception:
            return False
