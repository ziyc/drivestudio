#!/usr/bin/env bash
# Cài NuRec của NVIDIA (tối ưu đầy đủ, cho phương pháp Hybrid "Instant NuRec + NuRec"), theo
# docs.nvidia.com/nurec mục Software: mã nguồn nhánh release/26.10, Docker image nurec_dev:local,
# build //:run và //apps:nurec_tools. Cần Docker 23.0.1+ có Buildx, driver NVIDIA R580+, NVIDIA
# Container Toolkit 1.13.5+, GPU > 24 GB khi train. Build lần đầu khoảng 25 phút (16 nhân).
# Dùng: bash envs/install_nurec_full.sh [--from 2]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${D2S_NUREC_FULL_DIR:-$HOME/.cache/drive2sim/nurec}"
BRANCH="release/26.10"
DEPS_IMAGE="ghcr.io/nvidia/nurec/nurec_dev_deps:26.10"
FROM=1
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --python) shift 2 ;;  # Studio truyền Python của nó; NuRec chạy trong Docker nên bỏ qua
    *) echo "không hiểu tham số $1" >&2; exit 2 ;;
  esac
done
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }
echo "NuRec vào $DIR (đặt D2S_NUREC_FULL_DIR để đổi)"

if [ "$FROM" -le 1 ]; then
  step "1/3 mã nguồn NuRec ($BRANCH)"
  if [ -d "$DIR/.git" ]; then
    git -C "$DIR" fetch --depth 1 origin "$BRANCH" && git -C "$DIR" checkout -q FETCH_HEAD
  else
    git clone --depth 1 --branch "$BRANCH" https://github.com/NVIDIA/NuRec.git "$DIR"
  fi
fi
if [ "$FROM" -le 2 ]; then
  step "2/3 Docker image nurec_dev:local"
  docker buildx build --network=host \
    --build-arg BASE_IMAGE="$DEPS_IMAGE" \
    -t nurec_dev:local \
    -f "$DIR/deps/docker/Dockerfile-dev.build" \
    --load "$DIR/deps/docker"
fi
if [ "$FROM" -le 3 ]; then
  step "3/3 build //:run //apps:nurec_tools"
  NUREC_SRC="$DIR" bash "$REPO/drive2sim/external/nurec/tools/nurec_dev.sh" \
    bazelisk build //:run //apps:nurec_tools
fi
step "xong: NuRec sẵn sàng ($DIR)"
