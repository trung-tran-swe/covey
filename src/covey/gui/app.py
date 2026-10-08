"""Application factory — creates and configures the QApplication."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

STYLESHEET_PATH = Path(__file__).with_name("styles.qss")


def _load_stylesheet() -> str:
    """Read the app-wide QSS stylesheet from the package directory."""
    try:
        return STYLESHEET_PATH.read_text(encoding="utf-8")
    except OSError as e:
        raise RuntimeError(f"Could not read stylesheet: {STYLESHEET_PATH}") from e


def create_app() -> QApplication:
    """Create and configure the QApplication with app-wide settings."""
    app = QApplication(sys.argv)
    app.setApplicationName("Covey")
    app.setOrganizationName("Covey")
    app.setStyle("Fusion")
    app.setStyleSheet(_load_stylesheet())
    return app
