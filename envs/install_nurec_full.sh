#!/usr/bin/env bash
# Cài NuRec của NVIDIA (tối ưu đầy đủ, cho phương pháp Hybrid "Instant NuRec + NuRec"), theo
# docs.nvidia.com/nurec mục Software: mã nguồn nhánh release/26.10, container nurec_dev, build
# //:run và //apps:nurec_tools. Cần driver NVIDIA R580+, GPU > 24 GB khi train.
# Container (bước 2), chọn tự động:
# - Docker 23.0.1+ có Buildx và NVIDIA Container Toolkit, tài khoản vào được Docker daemon: image
#   nurec_dev:local như tài liệu NVIDIA.
# - Không thì Apptainer, không cần root (ARCHITECTURE mục 2.23): cài Apptainer vào thư mục người
#   dùng nếu chưa có, tải image nền (khoảng 11 GB), dựng nurec_dev.sif, lấy thư viện NVENC từ gói
#   driver cùng phiên bản nếu máy thiếu. Cần khoảng 40 GB trống khi dựng, giữ lại khoảng 12 GB.
# Build lần đầu khoảng 25 phút (16 nhân).
# Dùng: bash envs/install_nurec_full.sh [--from 2]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$REPO/drive2sim/external/nurec/tools"
DIR="${D2S_NUREC_FULL_DIR:-$HOME/.cache/drive2sim/nurec}"
DIR="${DIR%/}"
ADIR="$DIR-apptainer"  # full.apptainer_dir()
BRANCH="release/26.10"
DEPS_IMAGE="ghcr.io/nvidia/nurec/nurec_dev_deps:26.10"
APPTAINER_INSTALLER="https://raw.githubusercontent.com/apptainer/apptainer/main/tools/install-unprivileged.sh"
FROM=1
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --python) shift 2 ;;  # Studio truyền Python của nó; NuRec chạy trong container nên bỏ qua
    *) echo "không hiểu tham số $1" >&2; exit 2 ;;
  esac
done
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }
echo "NuRec vào $DIR (đặt D2S_NUREC_FULL_DIR để đổi)"

if docker version --format '{{.Server.Version}}' >/dev/null 2>&1; then
  RUNTIME=docker
else
  RUNTIME=apptainer
  echo "không dùng được Docker daemon: dựng bằng Apptainer, không cần root, vào $ADIR"
fi

apptainer_bin() {
  if command -v apptainer >/dev/null 2>&1; then
    command -v apptainer
  else
    echo "$ADIR/apptainer/bin/apptainer"
  fi
}

if [ "$FROM" -le 1 ]; then
  step "1/3 mã nguồn NuRec ($BRANCH)"
  if [ -d "$DIR/.git" ]; then
    git -C "$DIR" fetch --depth 1 origin "$BRANCH" && git -C "$DIR" checkout -q FETCH_HEAD
  else
    git clone --depth 1 --branch "$BRANCH" https://github.com/NVIDIA/NuRec.git "$DIR"
  fi
fi

if [ "$FROM" -le 2 ] && [ "$RUNTIME" = docker ]; then
  step "2/3 Docker image nurec_dev:local"
  docker buildx build --network=host \
    --build-arg BASE_IMAGE="$DEPS_IMAGE" \
    -t nurec_dev:local \
    -f "$DIR/deps/docker/Dockerfile-dev.build" \
    --load "$DIR/deps/docker"
fi

if [ "$FROM" -le 2 ] && [ "$RUNTIME" = apptainer ]; then
  mkdir -p "$ADIR"
  if ! command -v apptainer >/dev/null 2>&1 && [ ! -x "$ADIR/apptainer/bin/apptainer" ]; then
    step "2/3 cài Apptainer không cần root vào $ADIR/apptainer"
    shim="$ADIR/shim"
    mkdir -p "$shim"
    # install-unprivileged.sh giải nén gói RPM bằng rpm2cpio; máy Ubuntu thường không có.
    if ! command -v rpm2cpio >/dev/null 2>&1; then
      install -m 755 "$TOOLS/rpm2cpio.py" "$shim/rpm2cpio"
    fi
    curl -fsSL "$APPTAINER_INSTALLER" -o "$ADIR/install-unprivileged.sh"
    # Lấy bản mới nhất của EPEL 8, như lần chạy thật trên máy lab (07/12/2026, được 1.5.5). Không
    # chốt bằng -v: cờ đó tải từ Fedora koji, chưa thử.
    PATH="$shim:$PATH" bash "$ADIR/install-unprivileged.sh" -d el8 "$ADIR/apptainer"
  fi
  APPTAINER="$(apptainer_bin)"
  "$APPTAINER" --version
  if [ ! -f "$ADIR/nurec_dev.sif" ]; then
    if [ ! -f "$ADIR/nurec_deps.sif" ]; then
      step "2/3 tải image nền $DEPS_IMAGE (khoảng 11 GB, tải tiếp được khi bị ngắt)"
      python3 "$TOOLS/fetch_oci.py" "$DEPS_IMAGE" "$ADIR/oci"
      "$APPTAINER" build "$ADIR/nurec_deps.sif" "oci:$ADIR/oci"
      rm -rf "$ADIR/oci"
    fi
    step "2/3 dựng $ADIR/nurec_dev.sif"
    "$APPTAINER" build --fakeroot --ignore-subuid --build-arg DEPS_SIF="$ADIR/nurec_deps.sif" \
      "$ADIR/nurec_dev.sif.partial" "$TOOLS/nurec_dev.def"
    mv "$ADIR/nurec_dev.sif.partial" "$ADIR/nurec_dev.sif"
    rm -f "$ADIR/nurec_deps.sif"
  fi
  # nurec_tools nạp PyNvVideoCodec ngay khi khởi động, cần libnvidia-encode của driver. Máy chỉ
  # cài phần tính toán của driver thì thiếu; lấy từ gói driver cùng phiên bản (giải nén, không cài).
  if ! ldconfig -p | grep -q "libnvidia-encode.so.1 " && [ ! -e "$ADIR/nvenc/libnvidia-encode.so.1" ]; then
    version="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')"
    step "2/3 máy thiếu libnvidia-encode: lấy từ gói driver $version (khoảng 400 MB)"
    run="NVIDIA-Linux-x86_64-$version.run"
    tmp="$ADIR/driver-tmp"
    rm -rf "$tmp"
    mkdir -p "$tmp" "$ADIR/nvenc"
    for base in https://us.download.nvidia.com/tesla https://us.download.nvidia.com/XFree86/Linux-x86_64; do
      curl -fL -C - -o "$tmp/$run" "$base/$version/$run" && break || rm -f "$tmp/$run"
    done
    [ -f "$tmp/$run" ] || { echo "không tải được $run" >&2; exit 1; }
    sh "$tmp/$run" --extract-only --target "$tmp/x" >/dev/null
    cp "$tmp/x/libnvidia-encode.so.$version" "$ADIR/nvenc/"
    ln -sf "libnvidia-encode.so.$version" "$ADIR/nvenc/libnvidia-encode.so.1"
    ln -sf libnvidia-encode.so.1 "$ADIR/nvenc/libnvidia-encode.so"
    rm -rf "$tmp"
  fi
fi

if [ "$FROM" -le 3 ]; then
  step "3/3 build //:run //apps:nurec_tools ($RUNTIME)"
  NUREC_SRC="$DIR" NUREC_RUNTIME="$RUNTIME" NUREC_SIF="$ADIR/nurec_dev.sif" \
    NUREC_APPTAINER="$(apptainer_bin)" NUREC_NVENC="$ADIR/nvenc" \
    bash "$TOOLS/nurec_dev.sh" bazelisk build //:run //apps:nurec_tools
fi
step "xong: NuRec sẵn sàng ($DIR, $RUNTIME)"
