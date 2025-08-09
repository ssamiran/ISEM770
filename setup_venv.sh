#!/usr/bin/env bash

set -euo pipefail

# Determine the directory of this script (project root)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")" && pwd)"

DEFAULT_VENV_DIR=".venv"
DEFAULT_REQUIREMENTS_FILE="requirements.txt"

PYTHON_BIN="${PYTHON_BIN:-python3}"
REQUIREMENTS_PATH="${REQUIREMENTS_PATH:-}"
VENV_DIR="${VENV_DIR:-$DEFAULT_VENV_DIR}"
FORCE_RECREATE=0

show_help() {
  cat <<'EOF'
Usage: ./setup_venv.sh [options]

Creates a Python virtual environment, installs requirements, and activates the venv.

Options:
  -p, --python PATH_OR_CMD    Python interpreter to use (default: python3)
  -r, --requirements PATH     Path to requirements.txt (default: requirements.txt in repo root)
  -v, --venv DIR              Virtual environment directory (default: .venv)
  -f, --force                 Recreate the virtual environment if it already exists
  -h, --help                  Show this help and exit

Environment variables (alternatives to flags):
  PYTHON_BIN, REQUIREMENTS_PATH, VENV_DIR

Note: If you run this script directly (./setup_venv.sh), activation only applies to the
      script process. To keep the venv active in your current shell, run:
        source ./setup_venv.sh
EOF
}

# Parse arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    -p|--python)
      [[ $# -ge 2 ]] || { echo "Missing value for $1"; exit 1; }
      PYTHON_BIN="$2"; shift 2;;
    -r|--requirements)
      [[ $# -ge 2 ]] || { echo "Missing value for $1"; exit 1; }
      REQUIREMENTS_PATH="$2"; shift 2;;
    -v|--venv)
      [[ $# -ge 2 ]] || { echo "Missing value for $1"; exit 1; }
      VENV_DIR="$2"; shift 2;;
    -f|--force)
      FORCE_RECREATE=1; shift;;
    -h|--help)
      show_help; exit 0;;
    *)
      echo "Unknown option: $1" >&2
      show_help
      exit 1;;
  esac
done

# Resolve defaults relative to project root
VENV_PATH="$SCRIPT_DIR/$VENV_DIR"
if [[ -z "${REQUIREMENTS_PATH}" ]]; then
  REQUIREMENTS_PATH="$SCRIPT_DIR/$DEFAULT_REQUIREMENTS_FILE"
fi

# Validate Python
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python not found: $PYTHON_BIN" >&2
  exit 1
fi

# Ensure Python version >= 3.10
PY_VERSION_RAW="$($PYTHON_BIN -c 'import sys; print("%d.%d" % (sys.version_info[0], sys.version_info[1]))')"
PY_MAJOR="${PY_VERSION_RAW%%.*}"
PY_MINOR="${PY_VERSION_RAW##*.}"
if (( PY_MAJOR < 3 || (PY_MAJOR == 3 && PY_MINOR < 10) )); then
  echo "Python >= 3.10 required, found $PY_VERSION_RAW at $PYTHON_BIN" >&2
  exit 1
fi

# Validate requirements file
if [[ ! -f "$REQUIREMENTS_PATH" ]]; then
  echo "Requirements file not found: $REQUIREMENTS_PATH" >&2
  exit 1
fi

echo "Project root: $SCRIPT_DIR"
echo "Python:       $PYTHON_BIN ($PY_VERSION_RAW)"
echo "Venv dir:     $VENV_PATH"
echo "Requirements: $REQUIREMENTS_PATH"

if [[ -d "$VENV_PATH" && $FORCE_RECREATE -eq 1 ]]; then
  echo "Removing existing virtual environment: $VENV_PATH"
  rm -rf "$VENV_PATH"
fi

if [[ ! -d "$VENV_PATH" ]]; then
  echo "Creating virtual environment..."
  "$PYTHON_BIN" -m venv "$VENV_PATH"
else
  echo "Virtual environment already exists. Skipping creation."
fi

# Activate the environment in this shell process
# shellcheck disable=SC1090
source "$VENV_PATH/bin/activate"

echo "Upgrading pip tooling..."
python -m pip install --upgrade pip setuptools wheel

echo "Installing requirements..."
pip install -r "$REQUIREMENTS_PATH"

echo
echo "✔ Virtual environment ready: $VENV_PATH"
echo "✔ Requirements installed from: $REQUIREMENTS_PATH"

# If sourced, keep it active; if executed, print instructions to activate in caller shell
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  echo "Virtual environment is now ACTIVE in your current shell."
else
  echo
  echo "To activate this environment in your current shell, run:"
  echo "  source \"$VENV_PATH/bin/activate\""
  echo
fi

