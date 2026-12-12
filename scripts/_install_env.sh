#!/usr/bin/env bash
# Run from the repository root inside the intended Python 3.10 GPU environment.
set -euo pipefail

if [[ ! -f requirements.txt ]]; then
  echo "Run this script from the repository root (requirements.txt is missing)." >&2
  exit 2
fi

python -m pip install -r requirements.txt

# Select the wheel index for the actual GPU driver before running. The college
# environment used CUDA 12.1 wheels; another host may need a different build.
torch_index="${SENTINEL_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
python -m pip install --index-url "$torch_index" torch==2.5.1 torchvision==0.20.1
python -m pip check
python - <<'PY'
import torch
import torchvision
print("torch:", torch.__version__, "torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; check the GPU driver and wheel index")
PY
