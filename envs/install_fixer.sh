#!/usr/bin/env bash
# Cài Fixer (NVIDIA) cho train.nurec_refine (fixer: true): mã nguồn, venv riêng, weights (~5,5 GB).
#   bash envs/install_fixer.sh        # vào $D2S_FIXER_HOME, mặc định ~/.cache/drive2sim/fixer
# Cần Linux, GPU NVIDIA (driver hỗ trợ CUDA 12.6), uv. Không cần Docker: Transformer Engine được
# thay bằng drive2sim/external/fixer/te_shim. Chạy lại được: bước đã xong thì bỏ qua.
set -euo pipefail
FIXER_HOME="${D2S_FIXER_HOME:-$HOME/.cache/drive2sim/fixer}"
COMMIT=b39dfca  # nv-tlabs/Fixer, bản đã thử với drive2sim
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"

step() { echo "=== $(date +%H:%M:%S) $1/4 $2"; }  # dòng tiến độ cho InstallFlow (Studio)

step 1 "mã nguồn Fixer ($COMMIT)"
mkdir -p "$FIXER_HOME"
if [ ! -d "$FIXER_HOME/src/.git" ]; then
  git clone -q https://github.com/nv-tlabs/Fixer.git "$FIXER_HOME/src"
fi
git -C "$FIXER_HOME/src" checkout -q "$COMMIT"

step 2 "venv Python 3.10, torch 2.6 + CUDA 12.6"
[ -x "$FIXER_HOME/venv/bin/python" ] || "$UV" venv -q -p 3.10 "$FIXER_HOME/venv"
export VIRTUAL_ENV="$FIXER_HOME/venv" UV_HTTP_TIMEOUT=900
TORCH=(torch==2.6.0 torchvision==0.21.0)
INDEX=(--index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu126)
"$UV" pip install -q "${TORCH[@]}" "${INDEX[@]}"
"$UV" pip install -q --no-deps cosmos-predict2==1.0.9
# phụ thuộc của cosmos-predict2 mà Fixer cần; giữ torch 2.6 (gói khác kéo torch mới hơn)
"$UV" pip install -q "${TORCH[@]}" "${INDEX[@]}" diffusers==0.33.1 transformers==4.51.3 \
  einops==0.8.1 omegaconf==2.3.0 hydra-core==1.3.2 loguru==0.7.2 attrs==25.1.0 iopath==0.1.10 \
  fvcore megatron-core==0.10.0 safetensors peft==0.14.0 natsort lpips "imageio[ffmpeg]" \
  termcolor pyyaml numpy==1.26.4 opencv-python-headless==4.10.0.84 tqdm boto3 mediapy pynvml \
  pandas==2.2.3 ftfy webdataset nltk==3.9.1 sentencepiece scikit-image qwen-vl-utils==0.0.11

step 3 "weights nvidia/Fixer (~5,5 GB)"
if [ ! -s "$FIXER_HOME/src/models/pretrained/pretrained_fixer.pkl" ]; then
  "$UV" tool run --from "huggingface_hub[cli]" hf download nvidia/Fixer \
    --local-dir "$FIXER_HOME/src/models"
fi
step 4 "kiểm tra GPU"
"$FIXER_HOME/venv/bin/python" -c "import torch; assert torch.cuda.is_available(); print('Fixer OK, torch', torch.__version__)"
