#!/usr/bin/env bash
# Cài worker G2 riêng; không thay đổi Python hoặc thư viện của DriveStudio.
set -euo pipefail
DEPTH_ROOT="${D2S_DEPTH_DIR:-$HOME/.cache/drive2sim/depth}"
command -v uv >/dev/null || { echo "Cần uv để tạo môi trường depth" >&2; exit 1; }
uv venv --python 3.11 "$DEPTH_ROOT/.venv"
uv pip install --python "$DEPTH_ROOT/.venv/bin/python" \
  'torch==2.4.1' 'torchvision==0.19.1' 'transformers==4.45.2' \
  'numpy==1.26.4' 'pillow>=10,<12' 'pydantic>=2.5,<3' 'pyyaml>=6,<7'
"$DEPTH_ROOT/.venv/bin/python" -c 'import torch, transformers; from transformers import AutoModelForDepthEstimation; print(torch.__version__, transformers.__version__)'
