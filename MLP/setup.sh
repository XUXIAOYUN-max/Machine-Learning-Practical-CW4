#!/usr/bin/env bash
set -euo pipefail

# =========================
# MLP one-shot environment setup
# Target dir: current project directory (or $PROJECT_DIR if provided)
# Includes: venv + requirements + torch cu121 + ipykernel registration
# =========================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$SCRIPT_DIR}"
VENV_DIR="${PROJECT_DIR}/.venv"
REQ_FILE="${PROJECT_DIR}/requirements.txt"

# ---- helpers ----
info() { echo -e "\n[INFO] $*\n"; }
warn() { echo -e "\n[WARN] $*\n" >&2; }
die()  { echo -e "\n[ERROR] $*\n" >&2; exit 1; }

# ---- sanity checks ----
cd "${PROJECT_DIR}" || die "Cannot cd to ${PROJECT_DIR}. Does it exist?"
command -v python >/dev/null 2>&1 || die "python not found in PATH."

PY_VER="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
PY_MM="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"

info "Using python: $(python -c 'import sys; print(sys.executable)')"
info "Python version: ${PY_VER}"

if [[ "${PY_MM}" != "3.11" ]]; then
  die "This script expects Python 3.11.x (got ${PY_VER}). Run: pyenv shell 3.11.1 (or your 3.11.x) then rerun."
fi

if [[ ! -f "${REQ_FILE}" ]]; then
  die "requirements.txt not found at: ${REQ_FILE}"
fi

# Guard: requirements.txt must not contain 'python -m pip install ...'
if grep -Eqi '^\s*python\s+-m\s+pip\s+install' "${REQ_FILE}"; then
  die "requirements.txt contains a shell command ('python -m pip install ...'). Remove that line; requirements.txt should list packages only."
fi

# ---- create venv ----
if [[ -d "${VENV_DIR}" ]]; then
  warn "Venv already exists at ${VENV_DIR}. Reusing it."
else
  info "Creating venv at ${VENV_DIR}"
  python -m venv "${VENV_DIR}"
fi

# ---- activate venv ----
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

info "Upgrading pip / setuptools / wheel"
python -m pip install --upgrade pip setuptools wheel

# ---- install base requirements ----
info "Installing requirements from ${REQ_FILE}"
python -m pip install -r "${REQ_FILE}"

# ---- install PyTorch (CUDA 12.1 wheels) ----
info "Installing PyTorch (cu121): torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1"
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121

# ---- register ipykernel ----
KERNEL_NAME="mlp-py${PY_MM}"
KERNEL_DISPLAY="MLP (py${PY_MM} + cu121)"

info "Registering Jupyter kernel: name='${KERNEL_NAME}', display='${KERNEL_DISPLAY}'"
python -m ipykernel install --user --name "${KERNEL_NAME}" --display-name "${KERNEL_DISPLAY}"

# ---- quick verification ----
info "Verification"
python - <<'PY'
import sys
print("Python:", sys.executable)
print("Version:", sys.version)
import numpy as np, pandas as pd
print("numpy:", np.__version__, "pandas:", pd.__version__)
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda device:", torch.cuda.get_device_name(0))
PY

info "Done"
echo "Next:"
echo "  1) In VS Code: Ctrl+Shift+P -> Python: Select Interpreter -> choose ${PROJECT_DIR}/.venv/bin/python"
echo "  2) In notebook kernel selector: choose '${KERNEL_DISPLAY}'"
