#!/usr/bin/env bash
#
# Covey launcher.
#
# Runs the Covey desktop app from this checkout, using its virtual environment
# and the configuration in this directory (config.toml + .env). Safe to run
# from anywhere:
#
#   ./covey.sh
#   COVEY_VENV=/path/to/venv ./covey.sh
#
set -euo pipefail

# --- Helpers ---------------------------------------------------------------
err() { printf 'covey: %s\n' "$*" >&2; }
warn() { printf 'covey: warning: %s\n' "$*" >&2; }
die() {
    err "$*"
    exit 1
}

# Change to the directory containing this script. Settings.load() and
# _load_dotenv() resolve config.toml / .env relative to the working directory,
# so the app must run from the project root.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# --- Virtual environment ---------------------------------------------------
VENV_DIR="${COVEY_VENV:-$SCRIPT_DIR/.venv}"
if [ ! -d "$VENV_DIR" ]; then
    die "virtual environment not found at $VENV_DIR
  Create it and install Covey with:
    python3 -m venv \"$SCRIPT_DIR/.venv\"
    \"$SCRIPT_DIR/.venv/bin/python\" -m pip install -e \".[dev]\"
  Or point COVEY_VENV at an existing environment."
fi

PYTHON="$VENV_DIR/bin/python"
if [ ! -x "$PYTHON" ]; then
    die "no Python interpreter at $PYTHON
  Recreate the environment:
    rm -rf \"$VENV_DIR\"
    python3 -m venv \"$VENV_DIR\"
    \"$VENV_DIR/bin/python\" -m pip install -e \".[dev]\""
fi

# Activate the environment so child processes and shell helpers see the right
# PATH. The app itself is launched via the interpreter path below, so this is
# only a convenience.
if [ -f "$VENV_DIR/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
fi

# --- Source tree -----------------------------------------------------------
if [ ! -d "$SCRIPT_DIR/src/covey" ]; then
    die "source package not found at $SCRIPT_DIR/src/covey — is this a complete checkout?"
fi

# The project uses a src/ layout. Put it on PYTHONPATH so `python -m covey`
# works even when the package is not installed, or when an old editable
# install still points at a previous checkout location (e.g. after a move).
export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

# --- Configuration files ---------------------------------------------------
if [ ! -f "$SCRIPT_DIR/config.toml" ]; then
    die "config.toml not found in $SCRIPT_DIR — the app cannot start without it."
fi
if [ ! -f "$SCRIPT_DIR/.env" ]; then
    warn ".env not found in $SCRIPT_DIR — the app will create it from .env.example at startup.
  Set COVEY_HF_TOKEN and COVEY_LLM_API_KEY in .env to enable speaker diarization and LLM summarization."
fi


# --- Launch ----------------------------------------------------------------
exec "$PYTHON" -m covey "$@"
