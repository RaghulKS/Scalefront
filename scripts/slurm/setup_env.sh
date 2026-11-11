#!/bin/bash
# One-time environment setup on a SLURM cluster login node (light I/O only, no GPU work).
# Usage: bash scripts/slurm/setup_env.sh [VENV_DIR]
set -euo pipefail
VENV=${1:-${SCALEFRONT_VENV:-$PWD/.venv}}
UV=${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}
[ -x "$UV" ] || { echo "uv not found: python3 -m pip install --user uv" >&2; exit 1; }
"$UV" venv -q --python 3.11 "$VENV"
# --compile-bytecode: avoids minutes of first-import .pyc compilation on parallel filesystems (GPFS).
# Default PyPI torch wheels for Linux bundle the CUDA runtime + NCCL; only a recent driver is required.
"$UV" pip install -q --compile-bytecode --python "$VENV" "torch==${TORCH_VERSION:-2.15.0}"
"$UV" pip install -q --compile-bytecode --python "$VENV" -e ".[dev,data,report,gpu]"
"$VENV/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'nccl', torch.cuda.nccl.version() if torch.cuda.is_available() else 'n/a (login node)')"
