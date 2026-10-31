"""Custom exception hierarchy for the covey application."""


class CoveyError(Exception):
    """Base exception for all covey errors."""


class ConfigError(CoveyError):
    """Configuration loading or validation error."""


class FfmpegNotFoundError(CoveyError):
    """ffmpeg is not installed or not on PATH."""


class AudioError(CoveyError):
    """Audio file loading or processing error."""


class ModelError(CoveyError):
    """Base for model-related errors (transcription or diarization)."""


class TranscriptionError(ModelError):
    """Transcription model failed to load or run."""


class DiarizationError(ModelError):
    """Diarization model failed to load or run."""


class FormatError(CoveyError):
    """Output formatting error."""


class TranscriptFormatError(CoveyError, ValueError):
    """A text transcript does not match the expected ``Speaker (mm:ss)`` format."""
