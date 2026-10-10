"""FFmpeg helper functions — audio decoding, validation, and metadata."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from covey.utils.exceptions import AudioError, FfmpegNotFoundError

SUPPORTED_FORMATS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma"}


def check_ffmpeg() -> None:
    """Verify ffmpeg is available on PATH. Raises FfmpegNotFoundError if not."""
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            check=True,
            timeout=10,
        )
    except FileNotFoundError:
        raise FfmpegNotFoundError(
            "ffmpeg is required but was not found on your PATH. "
            "Install it from https://ffmpeg.org/download.html"
        )
    except subprocess.TimeoutExpired:
        raise FfmpegNotFoundError("ffmpeg is installed but hung during version check.")
    except subprocess.CalledProcessError:
        raise FfmpegNotFoundError("ffmpeg is installed but returned an error. It may be corrupted.")


def get_audio_duration(path: str | Path) -> float:
    """Get the duration of an audio file in seconds using ffprobe.

    Raises AudioError if ffprobe fails or the file can't be read.
    """
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"Audio file not found: {path}")

    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except FileNotFoundError:
        raise FfmpegNotFoundError("ffprobe is required but was not found on your PATH.")
    except subprocess.CalledProcessError as e:
        raise AudioError(f"ffprobe could not read '{path}': {e.stderr.strip()}")
    except subprocess.TimeoutExpired:
        raise AudioError(f"ffprobe timed out reading '{path}'.")

    try:
        info = json.loads(result.stdout)
        duration_str = info["format"]["duration"]
        return float(duration_str)
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        raise AudioError(f"Could not parse duration from '{path}': {e}")


def decode_audio_to_array(
        path: str | Path,
        sample_rate: int = 16000,
) -> tuple[np.ndarray, int]:
    """Decode an audio file to a mono float32 numpy array at the given sample rate.

    Uses ffmpeg with output piped as raw f32le samples.

    Returns:
        (audio_array, actual_sample_rate) — audio is a 1-D float32 numpy array.

    Raises AudioError on any decoding failure.
    """
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"Audio file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        raise AudioError(
            f"Unsupported audio format: {ext}. Supported formats: {sorted(SUPPORTED_FORMATS)}"
        )

    try:
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-i",
                str(path),
                "-ac",
                "1",  # mono
                "-ar",
                str(sample_rate),
                "-f",
                "f32le",  # raw 32-bit float samples
                "-v",
                "quiet",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout, stderr = proc.communicate(timeout=120)

        if proc.returncode != 0:
            error_msg = stderr.decode("utf-8", errors="replace").strip()
            raise AudioError(f"ffmpeg failed to decode '{path}': {error_msg or 'unknown error'}")

        if len(stdout) == 0:
            raise AudioError(
                f"ffmpeg produced no output for '{path}'. The file may be empty or corrupted."
            )

        audio = np.frombuffer(stdout, dtype=np.float32).copy()
        return audio, sample_rate

    except FileNotFoundError:
        raise FfmpegNotFoundError("ffmpeg is required but was not found on your PATH.")
    except subprocess.TimeoutExpired:
        raise AudioError(f"ffmpeg timed out decoding '{path}'.")
