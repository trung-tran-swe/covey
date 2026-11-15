"""Entry point for `python -m covey`."""

from __future__ import annotations

import glob
import os
import sys


def _setup_cuda_libs() -> None:
    """Add NVIDIA CUDA wheel libraries to the library search path.

    ctranslate2 on Linux expects system CUDA libraries. If the user installed
    nvidia-cublas-cu12 and friends via pip, their .so files live under the venv
    but are not on the default linker path.  Add them here before any CUDA import.
    """
    try:
        import site

        packages = site.getsitepackages()
    except Exception:
        packages = []

    for base in packages:
        pattern = os.path.join(base, "nvidia", "*", "lib")
        for lib_dir in sorted(glob.glob(pattern)):
            if lib_dir not in os.environ.get("LD_LIBRARY_PATH", ""):
                os.environ["LD_LIBRARY_PATH"] = (
                    os.environ.get("LD_LIBRARY_PATH", "") + os.pathsep + lib_dir
                )


def main() -> None:
    """Launch the Covey application."""
    # 0. Ensure CUDA libraries from pip wheels are discoverable
    _setup_cuda_libs()

    # 0b. Force the X11 (XWayland) Qt platform only on Linux so the window
    # size and position can be persisted. On native Wayland Qt cannot know or
    # set window positions (they read as 0,0), so restoring saved geometry
    # would only keep the size. Windows/macOS use their native platform
    # plugins (windows/cocoa) — the xcb plugin does not exist there. An
    # explicitly set QT_QPA_PLATFORM is respected either way.
    if sys.platform.startswith("linux"):
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

    # 1. Load settings (also loads .env from the current working directory,
    #    creating it from .env.example when missing)
    from covey.config.logging_setup import configure_logging
    from covey.config.settings import Settings

    try:
        settings = Settings.load()
    except Exception as e:
        print(f"Error loading configuration: {e}", file=sys.stderr)
        sys.exit(1)

    # 2. Configure logging
    configure_logging()

    # 3. Launch GUI
    from covey.gui.app import create_app
    from covey.gui.main_window import MainWindow

    app = create_app()
    window = MainWindow(settings)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
