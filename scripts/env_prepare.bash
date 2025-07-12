#!/usr/bin/env bash
# ------------------------------------------------------------
#  Ubuntu Python project bootstrapper
#  - Installs system packages (Python, build tools)
#  - Creates / recreates a virtual-env inside the project
#  - Installs dependencies from requirements.txt
#
#  Usage:
#      chmod +x setup_env.sh
#      ./setup_env.sh /absolute/path/to/project 3.12
#
#      Arg 1 (optional): project directory   (default: $PWD)
#      Arg 2 (optional): Python minor version (default: 3.10)
# ------------------------------------------------------------

set -euo pipefail

PROJECT_DIR="${1:-$PWD}"      # Project root (default: current directory)
PY_VERSION="${2:-3.10}"       # E.g. 3.12; falls back to 3.10 if omitted
VENV_DIR=".venv"              # Change if you prefer another name

echo "==> Python $PY_VERSION will be used"
echo "==> Project directory: $PROJECT_DIR"
echo "==> Virtual-env path: $PROJECT_DIR/$VENV_DIR"

###############################################################################
# 1. System packages
###############################################################################
echo "==> Updating apt & installing Python and build essentials..."
sudo apt update -y
sudo apt install -y \
     "python$PY_VERSION" "python$PY_VERSION-venv" "python$PY_VERSION-dev" \
     python3-pip build-essential git

###############################################################################
# 2. Create & activate the virtual environment
###############################################################################
cd "$PROJECT_DIR"

if [[ -d "$VENV_DIR" ]]; then
    echo "==> Existing $VENV_DIR detected – removing it first"
    rm -rf "$VENV_DIR"
fi

echo "==> Creating virtual environment..."
"python$PY_VERSION" -m venv "$VENV_DIR"

echo "==> Activating virtual environment..."
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

###############################################################################
# 3. Upgrade pip & install project requirements
###############################################################################
echo "==> Upgrading pip / setuptools / wheel..."
python -m pip install --upgrade pip setuptools wheel

if [[ -f requirements.txt ]]; then
    echo "==> Installing dependencies from requirements.txt..."
    python -m pip install -r requirements.txt
else
    echo "==> No requirements.txt found – install your packages manually."
fi

###############################################################################
# 4. Final check
###############################################################################
echo
echo "🎉  Environment ready!"
python -m pip --version
echo "Interpreter location: $(which python)"
echo "To activate later, run:"
echo "  source \"$PROJECT_DIR/$VENV_DIR/bin/activate\""
