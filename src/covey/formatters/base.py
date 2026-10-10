"""Base class for output formatters."""

from __future__ import annotations

from abc import ABC, abstractmethod

from covey.core.dataclasses import TranscriptionResult


class Formatter(ABC):
    """Abstract base class for transcript formatters."""

    @abstractmethod
    def format(self, result: TranscriptionResult) -> str:
        """Format a transcription result as a string."""

    @abstractmethod
    def file_extension(self) -> str:
        """Return the file extension for this format (e.g. 'txt', 'json', 'srt')."""
