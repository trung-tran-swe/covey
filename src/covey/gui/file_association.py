"""File association helpers — pairing audio and transcription files.

Audio and transcription files are expected to share the same file name
(stem) and live in the same folder; only the extension differs.  When one
is opened, the matching sibling is looked up using a preference order:

    transcription: .json, .srt, .txt
    audio:         .wav, .m4a, .mp4
"""

from __future__ import annotations

from pathlib import Path

# Extension preference order — first match wins.
TRANSCRIPT_EXTENSIONS: tuple[str, ...] = (".json", ".srt", ".txt")
AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".m4a", ".mp4")


def find_sibling(path: Path, extensions: tuple[str, ...]) -> Path | None:
    """Return the first existing sibling of ``path`` with a preferred extension.

    ``extensions`` is searched in order, so earlier entries are preferred.
    Returns ``None`` when no sibling matches.
    """
    for ext in extensions:
        candidate = path.with_suffix(ext)
        if candidate.is_file():
            return candidate
    return None
