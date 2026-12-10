#!/usr/bin/env bash
# Chạy một lệnh trong container NuRec (bản script của hàm nurec_dev trong docs.nvidia.com/nurec,
# mục Software, và skills/nurec/scripts/nurec_dev.sh của NuRec).
# Dùng: NUREC_SRC=<mã nguồn> [NUREC_MOUNTS=a:b] [NUREC_RUNTIME=docker|apptainer] bash nurec_dev.sh bazelisk ...
# NUREC_MOUNTS: các thư mục (cách nhau bởi ":") gắn vào container ở cùng đường dẫn, để NuRec đọc
# clip NCore, PLY khởi tạo và ghi kết quả vào thư mục stage của drive2sim.
# NUREC_RUNTIME: docker (mặc định, image nurec_dev:local) hoặc apptainer (file NUREC_SIF, cho tài
# khoản không vào được Docker daemon; ARCHITECTURE mục 2.23). full.py chọn và truyền vào.
set -euo pipefail
: "${NUREC_SRC:?đặt NUREC_SRC là thư mục mã nguồn NuRec}"
NUREC_RUNTIME="${NUREC_RUNTIME:-docker}"
NUREC_IMAGE="${NUREC_IMAGE:-nurec_dev:local}"
NUREC_OUTPUT_BASE="${NUREC_OUTPUT_BASE:-$HOME/.cache/nurec-bazel}"
NUREC_BUILD_HOME="${NUREC_BUILD_HOME:-$NUREC_OUTPUT_BASE/build-home}"
CCACHE_DIR="${CCACHE_DIR:-$NUREC_OUTPUT_BASE/ccache}"
export CCACHE_DIR
mkdir -p "$NUREC_BUILD_HOME" "$CCACHE_DIR" "$NUREC_SRC/outputs"

# Như nurec_dev.sh của NVIDIA: bazel chạy mỗi bước build trong sandbox chỉ ghi được vài thư mục, nên
# phải mở thư mục ccache và HOME build cho sandbox. Thiếu dòng sandbox_writable_path thì CMake của
# gsplat dừng ở "ccache: error: Read-only file system" (đã gặp khi build bằng Apptainer 07/12/2026).
{
  printf 'build --action_env="HOME=%s"\n' "$NUREC_BUILD_HOME"
  printf 'build --host_action_env="HOME=%s"\n' "$NUREC_BUILD_HOME"
  printf 'build --host_action_env="CCACHE_DIR=%s"\n' "$CCACHE_DIR"
  printf 'test --test_env=USER\n'
  printf 'build --sandbox_writable_path="%s"\n' "$NUREC_BUILD_HOME" "$CCACHE_DIR"
} > "$NUREC_OUTPUT_BASE/nurec.bazelrc"

mounts=("$NUREC_SRC" "$NUREC_OUTPUT_BASE")
IFS=":" read -r -a extra <<< "${NUREC_MOUNTS:-}"
for dir in "${extra[@]}"; do
  [ -n "$dir" ] && mounts+=("$dir")
done
# Apptainer không gắn được thư mục chưa có ("mount hook function failure"), còn Docker tự tạo nhưng
# thuộc root. Thư mục ra của stage (outputs/) chỉ có sau khi NuRec chạy, nên tạo trước.
mkdir -p "${mounts[@]}"

cmd=("$@")
if [ "${cmd[0]:-}" = "bazelisk" ]; then
  startup=(--output_base="$NUREC_OUTPUT_BASE" --bazelrc="$NUREC_OUTPUT_BASE/nurec.bazelrc")
  # Apptainer không tách không gian tiến trình: server bazel sống tiếp sau khi container tắt nhưng
  # mất hệ file của container, lần chạy sau lỗi "posix_spawn ... Transport endpoint is not
  # connected". Cho server tự tắt ngay sau lệnh. Docker --rm tắt server cùng container nên không cần.
  if [ "$NUREC_RUNTIME" = "apptainer" ]; then
    startup+=(--max_idle_secs=10)
  fi
  cmd=(bazelisk "${startup[@]}" "${cmd[@]:1}")
fi

if [ "$NUREC_RUNTIME" = "apptainer" ]; then
  : "${NUREC_SIF:?đặt NUREC_SIF là file nurec_dev.sif (bash envs/install_nurec_full.sh)}"
  binds=()
  for dir in "${mounts[@]}"; do
    binds+=(--bind "$dir")
  done
  # --nv gắn thư viện driver của máy vào container. Máy chỉ cài phần tính toán của driver thì thiếu
  # libnvidia-encode (NVENC), mà nurec_tools nạp PyNvVideoCodec ngay khi khởi động; bộ cài lấy
  # thư viện này từ gói driver cùng phiên bản vào NUREC_NVENC.
  libs="/.singularity.d/libs"
  if [ -n "${NUREC_NVENC:-}" ] && [ -d "$NUREC_NVENC" ]; then
    binds+=(--bind "$NUREC_NVENC")
    libs="$NUREC_NVENC:$libs"
  fi
  # HOME của máy được Apptainer tự gắn và giữ nguyên (không đổi được HOME qua --env); bazel đọc
  # HOME build từ nurec.bazelrc. LC_ALL=C: image không có locale en_US, perl cảnh báo mỗi lệnh.
  exec "${NUREC_APPTAINER:-apptainer}" exec --nv "${binds[@]}" --pwd "$NUREC_SRC" \
    --env "CCACHE_DIR=$CCACHE_DIR,LD_LIBRARY_PATH=$libs,LC_ALL=C" \
    "$NUREC_SIF" "${cmd[@]}"
fi

docker_mounts=()
for dir in "${mounts[@]}"; do
  docker_mounts+=(-v "$dir:$dir")
done
exec docker run --rm -i --gpus all --shm-size=64g --network host \
  --user "$(id -u):$(id -g)" -e HOME="$NUREC_BUILD_HOME" \
  -e CCACHE_DIR -e HF_TOKEN -e CUDA_VISIBLE_DEVICES \
  "${docker_mounts[@]}" --workdir "$NUREC_SRC" "$NUREC_IMAGE" "${cmd[@]}"
