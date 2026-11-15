"""Application settings — loaded from config.toml and environment.

This module owns the :class:`Settings` dataclass along with the helpers and
defaults it needs: config-file discovery, ``.env`` creation and loading, ``COVEY_*``
environment overrides and the token-persistence helpers.

:class:`Settings` is a :class:`~PySide6.QtCore.QObject` so it can expose an
``updated`` signal, emitted after :meth:`Settings.save` successfully persists
the configuration. The GUI can connect to it to react to preference changes.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomlkit
from PySide6.QtCore import QObject, Signal

from covey.utils.exceptions import ConfigError

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore[no-redef]

# ---------------------------------------------------------------------------
# LLM (OpenAI-compatible) defaults
# ---------------------------------------------------------------------------

DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
DEFAULT_LLM_MODEL = "gpt-4o-mini"

DEFAULT_SUMMARY_PROMPTS: dict[str, str] = {
    "Topical outline": (
        "Create a topical outline of the transcript. Group the discussion into "
        "clear topics, and under each topic list the key points, decisions, and "
        "conclusions that were reached."
    ),
    "Timeline": (
        "Create a chronological timeline of the meeting. List the main events, "
        "topics, and decisions in the order they occurred, with a short "
        "description and the approximate time for each entry."
    ),
    "Meeting notes": (
        "Write concise meeting notes from the transcript. Include the key topics "
        "discussed, decisions made, action items with owners where identifiable, "
        "and any open questions or follow-ups."
    ),
    "Lecture notes": (
        "Write detailed lecture notes from the transcript. Capture the main "
        "concepts, definitions, examples, and the structure of the presentation "
        "so the notes can be studied on their own."
    ),
}


def _find_config() -> Path:
    """Locate config.toml in the current working directory."""
    path = Path.cwd() / "config.toml"
    if path.is_file():
        return path
    raise ConfigError("config.toml not found. Place it in the current working directory.")


# Fallback contents for an auto-created .env. The values stay blank so the file
# never looks like it holds a usable credential.
_DEFAULT_ENV_CONTENT = "COVEY_HF_TOKEN=\nCOVEY_LLM_API_KEY=\n"


def _ensure_env_file() -> Path:
    """Create .env from .env.example when it is missing.

    Returns the path to the .env file. Creation is best-effort: a missing
    template or a read-only working directory must not prevent startup.
    """
    env_path = Path.cwd() / ".env"
    if env_path.is_file():
        return env_path

    example_path = Path.cwd() / ".env.example"
    try:
        content = (
            example_path.read_text(encoding="utf-8")
            if example_path.is_file()
            else _DEFAULT_ENV_CONTENT
        )
    except (OSError, UnicodeError):
        content = _DEFAULT_ENV_CONTENT

    try:
        # "x" avoids clobbering a file another process may have just created.
        with env_path.open("x", encoding="utf-8") as env_file:
            env_file.write(content)
    except OSError:
        pass
    return env_path


def _load_dotenv() -> None:
    """Load .env from the current working directory, creating it if needed."""
    env_path = _ensure_env_file()
    try:
        from dotenv import load_dotenv as _load

        _load(dotenv_path=env_path, override=False)
    except ImportError:
        pass


def _env_override(key: str, default: object) -> object:
    """Return the env-var value if set, otherwise the default.

    Environment variables follow the pattern COVEY_<SECTION>_<KEY> (upper case).
    """
    env_val = os.getenv(f"COVEY_{key.upper()}")
    if env_val is not None:
        return env_val
    return default


def _env_override_int(key: str, default: int) -> int:
    val = _env_override(key, str(default))
    try:
        return int(str(val))
    except ValueError:
        raise ConfigError(f"COVEY_{key.upper()} must be an integer, got: {val}")


def _env_override_bool(key: str, default: bool) -> bool:
    val = _env_override(key, str(default).lower())
    if val in ("true", "1", "yes"):
        return True
    if val in ("false", "0", "no"):
        return False
    raise ConfigError(f"COVEY_{key.upper()} must be a boolean, got: {val}")


def _env_override_str(key: str, default: str) -> str:
    return str(_env_override(key, default))


@dataclass
class Settings(QObject):
    """Application settings loaded from config.toml with env-var overrides.

    Emits :attr:`updated` after :meth:`save` successfully persists the settings,
    so the GUI can refresh anything that depends on them (model/device badges,
    LLM configuration, ...).
    """

    # Signals (unannotated so the dataclass machinery ignores them as fields).
    updated = Signal()

    # Model settings
    model_size: str = "large-v3"
    device: str = "auto"
    compute_type: str = "auto"

    # Audio settings
    sample_rate: int = 16000
    vad_filter: bool = True

    # Transcription settings
    language: str = "auto"
    beam_size: int = 5

    # HuggingFace
    hf_token: str | None = None

    # LLM (OpenAI-compatible) summarization
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_api_key: str | None = None
    llm_model: str = DEFAULT_LLM_MODEL
    llm_summary_prompts: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_SUMMARY_PROMPTS)
    )

    # Non-config fields
    config_path: Path | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Initialise the underlying QObject so signals work.

        ``@dataclass`` generates ``__init__`` and does not call ``super()``, so
        the QObject is initialised here.
        """
        super().__init__()

    @classmethod
    def load(cls) -> Settings:
        """Load settings from config.toml, overriding with COVEY_* env vars.

        Ensures .env exists (creating it from .env.example when missing) before
        environment overrides are read. Returns a Settings instance. Raises
        ConfigError on validation failure.
        """
        config_path = _find_config()
        _load_dotenv()

        with open(config_path, "rb") as f:
            raw = tomllib.load(f)

        model = raw.get("model", {})
        audio = raw.get("audio", {})
        transcription = raw.get("transcription", {})
        llm = raw.get("llm", {})

        settings = cls(
            model_size=_env_override_str("model_size", model.get("size", "large-v3")),
            device=_env_override_str("model_device", model.get("device", "auto")),
            compute_type=_env_override_str("model_compute_type", model.get("compute_type", "auto")),
            sample_rate=_env_override_int("audio_sample_rate", audio.get("sample_rate", 16000)),
            vad_filter=_env_override_bool("audio_vad_filter", audio.get("vad_filter", True)),
            language=_env_override_str(
                "transcription_language", transcription.get("language", "auto")
            ),
            beam_size=_env_override_int(
                "transcription_beam_size", transcription.get("beam_size", 5)
            ),
            hf_token=os.getenv("COVEY_HF_TOKEN") or None,
            llm_base_url=_env_override_str(
                "llm_base_url", llm.get("base_url", DEFAULT_LLM_BASE_URL)
            ),
            llm_api_key=os.getenv("COVEY_LLM_API_KEY") or None,
            llm_model=_env_override_str("llm_model", llm.get("model", DEFAULT_LLM_MODEL)),
            llm_summary_prompts={
                **DEFAULT_SUMMARY_PROMPTS,
                **llm.get("summary_prompts", {}),
            },
            config_path=config_path,
        )

        settings.validate()
        return settings

    def save(self) -> None:
        """Persist the current settings back to config.toml.

        Uses tomlkit so existing comments and any keys not managed by the app
        are preserved. Raises ConfigError if the config file cannot be located
        (and none is set), or OSError if it cannot be written. On success the
        :attr:`updated` signal is emitted.
        """
        self.validate()

        path = self.config_path or _find_config()
        try:
            with open(path, "rb") as f:
                doc: Any = tomlkit.parse(f.read().decode("utf-8"))
        except FileNotFoundError:
            # File was deleted after load — recreate it from scratch.
            doc = tomlkit.document()

        def _section(name: str) -> Any:
            """Return the named table, creating it if it doesn't exist."""
            section = doc.get(name)
            if section is None:
                section = tomlkit.table()
                doc[name] = section
            return section

        model = _section("model")
        model["size"] = self.model_size
        model["device"] = self.device
        model["compute_type"] = self.compute_type

        audio = _section("audio")
        audio["sample_rate"] = self.sample_rate
        audio["vad_filter"] = self.vad_filter

        transcription = _section("transcription")
        transcription["language"] = self.language
        transcription["beam_size"] = self.beam_size

        llm = _section("llm")
        llm["base_url"] = self.llm_base_url
        llm["model"] = self.llm_model
        prompts = llm.get("summary_prompts")
        if prompts is None:
            prompts = tomlkit.table()
            llm["summary_prompts"] = prompts
        for name, prompt in self.llm_summary_prompts.items():
            prompts[name] = prompt

        # Write atomically so a crash mid-write cannot corrupt config.toml.
        tmp_path = path.with_name(path.name + ".tmp")
        tmp_path.write_text(tomlkit.dumps(doc), encoding="utf-8")
        os.replace(tmp_path, path)

        # Notify listeners that the persisted settings have changed.
        self.updated.emit()

    def validate(self) -> None:
        """Validate settings values. Raises ConfigError on invalid configuration."""
        valid_sizes = {"tiny", "base", "small", "medium", "large-v3"}
        if self.model_size not in valid_sizes:
            raise ConfigError(
                f"Invalid model_size '{self.model_size}'. Must be one of: {valid_sizes}"
            )

        valid_devices = {"auto", "cpu", "cuda"}
        if self.device not in valid_devices:
            raise ConfigError(f"Invalid device '{self.device}'. Must be one of: {valid_devices}")

        if self.sample_rate < 8000 or self.sample_rate > 48000:
            raise ConfigError("sample_rate must be between 8000 and 48000 Hz")

        if self.beam_size < 1 or self.beam_size > 10:
            raise ConfigError("beam_size must be between 1 and 10")

        if not self.llm_base_url.startswith(("http://", "https://")):
            raise ConfigError("llm_base_url must start with http:// or https://")

        if not self.llm_model.strip():
            raise ConfigError("llm_model must not be empty")


def _save_token_to_env(env_name: str, token: str | None) -> None:
    """Persist a token to the .env file in the current working directory.

    Reads the existing .env, updates or appends the ``<env_name>=`` line, and
    writes it back. Creates the .env file if it doesn't exist.
    """
    env_path = Path.cwd() / ".env"
    token_value = token.strip() if token else ""

    # Read existing lines, dropping any existing entry for this token
    lines: list[str] = []
    if env_path.is_file():
        lines = [
            line
            for line in env_path.read_text(encoding="utf-8").splitlines()
            if not line.startswith(f"{env_name}=")
        ]

    # Append the new token line
    lines.append(f"{env_name}={token_value}")

    # Write back, preserving trailing newline
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_hf_token_to_env(token: str | None) -> None:
    """Persist the HF token to the .env file (``COVEY_HF_TOKEN``)."""
    _save_token_to_env("COVEY_HF_TOKEN", token)


def save_llm_api_key_to_env(api_key: str | None) -> None:
    """Persist the LLM API key to the .env file (``COVEY_LLM_API_KEY``).

    The API key is kept out of config.toml (which may be committed to version
    control); it lives only in the git-ignored .env file.
    """
    _save_token_to_env("COVEY_LLM_API_KEY", api_key)
