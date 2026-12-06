#!/usr/bin/env bash
# Chạy một lệnh trong container NuRec (bản script của hàm nurec_dev trong docs.nvidia.com/nurec,
# mục Software). Dùng: NUREC_SRC=<mã nguồn> [NUREC_MOUNTS=a:b] bash nurec_dev.sh bazelisk ...
# NUREC_MOUNTS: các thư mục (cách nhau bởi ":") gắn vào container ở cùng đường dẫn, để NuRec đọc
# clip NCore, PLY khởi tạo và ghi kết quả vào thư mục stage của drive2sim.
set -euo pipefail
: "${NUREC_SRC:?đặt NUREC_SRC là thư mục mã nguồn NuRec}"
NUREC_IMAGE="${NUREC_IMAGE:-nurec_dev:local}"
NUREC_OUTPUT_BASE="${NUREC_OUTPUT_BASE:-$HOME/.cache/nurec-bazel}"
NUREC_BUILD_HOME="${NUREC_BUILD_HOME:-$NUREC_OUTPUT_BASE/build-home}"
CCACHE_DIR="${CCACHE_DIR:-$NUREC_OUTPUT_BASE/ccache}"
mkdir -p "$NUREC_BUILD_HOME" "$CCACHE_DIR" "$NUREC_SRC/outputs"
touch "$NUREC_OUTPUT_BASE/nurec.bazelrc"

mounts=(-v "$NUREC_SRC:$NUREC_SRC" -v "$NUREC_OUTPUT_BASE:$NUREC_OUTPUT_BASE")
IFS=":" read -r -a extra <<< "${NUREC_MOUNTS:-}"
for dir in "${extra[@]}"; do
  [ -n "$dir" ] && mounts+=(-v "$dir:$dir")
done

cmd=("$@")
if [ "${cmd[0]:-}" = "bazelisk" ]; then
  cmd=(bazelisk --output_base="$NUREC_OUTPUT_BASE" --bazelrc="$NUREC_OUTPUT_BASE/nurec.bazelrc" "${cmd[@]:1}")
fi

exec docker run --rm -i --gpus all --shm-size=64g --network host \
  --user "$(id -u):$(id -g)" -e HOME="$NUREC_BUILD_HOME" \
  -e CCACHE_DIR -e HF_TOKEN -e CUDA_VISIBLE_DEVICES \
  "${mounts[@]}" --workdir "$NUREC_SRC" "$NUREC_IMAGE" "${cmd[@]}"
