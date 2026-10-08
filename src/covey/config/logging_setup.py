"""Logging configuration for the covey application.

The application-wide setup is defined entirely in ``logging.yml`` — a
``logging.config.dictConfig`` document in the current working directory, next to
``config.toml`` / ``.env``.

Python's :mod:`logging` cannot read YAML on its own (``fileConfig`` only reads
INI files), so the YAML is parsed with PyYAML into a plain ``dict`` and handed to
:func:`logging.config.dictConfig`, which builds and installs the handlers,
formatters and loggers. :func:`configure_logging` does exactly that at startup.
"""

from __future__ import annotations

import logging
import logging.config
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML is a declared dependency
    yaml = None  # type: ignore[assignment]

LOG_CONFIG_NAME = "logging.yml"
LOG_DIR_NAME = "logs"


def configure_logging() -> None:
    """Apply the logging configuration defined in ``logging.yml``.

    The YAML file is resolved from the current working directory (next to
    ``config.toml`` / ``.env``) and applied via
    :func:`logging.config.dictConfig`. The file is the single source of truth:
    levels, handlers, formatters and loggers all come from it and are not
    overridden here.

    If the file is missing or cannot be applied, a minimal stderr fallback is
    installed so the application still starts with usable logging.
    """
    config_path = Path.cwd() / LOG_CONFIG_NAME

    if yaml is not None and config_path.is_file():
        try:
            with open(config_path, encoding="utf-8") as f:
                config: dict[str, Any] = yaml.safe_load(f) or {}
            # FileHandler does not create missing directories.
            _log_dir().mkdir(parents=True, exist_ok=True)
            logging.config.dictConfig(config)
            return
        except Exception as exc:  # noqa: BLE001 - never let logging break startup
            print(f"Warning: could not apply {config_path}: {exc}.", file=sys.stderr)

    # Last-resort fallback so the app stays runnable. Real configuration belongs
    # in logging.yml, not here.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)


def _log_dir() -> Path:
    """Return the logs/ directory in the current working directory (next to .env)."""
    return Path.cwd() / LOG_DIR_NAME


def get_logger(name: str) -> logging.Logger:
    """Get a logger for the given module name."""
    return logging.getLogger(f"covey.{name}")
