#!/usr/bin/env bash
# Cài CARLA 1.0 cho stage render.carla và trang Lái thử của Studio: gói Linux + venv có gói carla.
#   bash envs/install_carla.sh [--python <Python của môi trường chính>]
# CARLA vào $D2S_CARLA_ROOT (mặc định ~/opt/carla/Carla-1.0-Linux-Shipping), venv ở
# $D2S_CARLA_PYTHON (mặc định ~/venvs/carla/bin/python). Có môi trường chính (torch, gsplat) thì
# venv dùng chung gói của nó để lái được run OmniRe, Street GS. Cần Linux, GPU NVIDIA, uv, curl,
# git và khoảng 30 GB trống lúc cài (gói 14 GB, giải nén 15 GB; gói nén xoá sau khi giải nén, đặt
# D2S_CARLA_KEEP_TARBALL=1 để giữ). Không cần sudo hay Docker. Chạy lại được: bước đã xong thì bỏ
# qua, tải dở thì tải tiếp.
set -euo pipefail
MAIN_PY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --python) MAIN_PY="$2"; shift 2 ;;
    --from) shift 2 ;;  # InstallFlow truyền; các bước tự bỏ qua phần đã xong
    *) echo "tham số lạ: $1" >&2; exit 2 ;;
  esac
done
MAIN_PY="${D2S_MAIN_PYTHON:-${MAIN_PY:-$(command -v python3 || true)}}"
URL="${D2S_CARLA_URL:-https://downloads.carlasim.com/Linux/CARLA_1.0/CARLA_1.0.tar.gz}"
CARLA_TAG="${D2S_CARLA_TAG:-1.0}"  # tag mã nguồn để lấy PythonAPI/examples/nvidia (ví dụ NuRec)
ROOT="${D2S_CARLA_ROOT:-$HOME/opt/carla/Carla-1.0-Linux-Shipping}"
PY="${D2S_CARLA_PYTHON:-$HOME/venvs/carla/bin/python}"
VENV="$(dirname "$(dirname "$PY")")"
PARENT="$(dirname "$ROOT")"
TARBALL="$PARENT/$(basename "$URL")"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"

step() { echo "=== $(date +%H:%M:%S) $1/4 $2"; }  # dòng tiến độ cho InstallFlow (Studio)
launcher() { ls "$ROOT/CarlaUnreal.sh" "$ROOT/Linux/CarlaUnreal.sh" 2>/dev/null | head -1; }

mkdir -p "$PARENT"
step 1 "tải gói CARLA 1.0 (~14 GB)"
if [ -z "$(launcher)" ] && [ ! -s "$TARBALL" ]; then
  # tải vào .part rồi đổi tên: đứt giữa chừng thì tải tiếp từ chỗ dở (cả ở lần chạy sau).
  # HTTP/1.1 vì máy chủ tải của CARLA hay cắt luồng HTTP/2 (curl lỗi 92, --retry không bắt).
  for try in 1 2 3 4 5; do
    curl -fL --http1.1 -C - --retry 10 --retry-delay 5 -o "$TARBALL.part" "$URL" && break
    [ "$try" -lt 5 ] || { echo "tải CARLA lỗi 5 lần, chạy lại để tải tiếp" >&2; exit 1; }
    echo "tải đứt (lần $try), tải tiếp sau 10 giây"; sleep 10
  done
  mv "$TARBALL.part" "$TARBALL"
fi

step 2 "giải nén vào $ROOT"
if [ -z "$(launcher)" ]; then
  TMP="$PARENT/.carla-extract"
  rm -rf "$TMP" && mkdir -p "$TMP"
  tar -xzf "$TARBALL" -C "$TMP"
  TOP="$(find "$TMP" -mindepth 1 -maxdepth 1)"
  if [ "$(echo "$TOP" | wc -l)" -eq 1 ] && [ -d "$TOP" ]; then
    mv "$TOP" "$ROOT"  # gói có một thư mục gốc (Carla-<bản>-Linux-Shipping)
    rmdir "$TMP"
  else
    mv "$TMP" "$ROOT"
  fi
  [ -n "$(launcher)" ] || { echo "không thấy CarlaUnreal.sh trong gói" >&2; exit 1; }
fi
[ "${D2S_CARLA_KEEP_TARBALL:-0}" = 1 ] || rm -f "$TARBALL"
# Gói nhị phân không kèm ví dụ NuRec (stub gRPC nre/ mà server render cần): lấy từ mã nguồn
# CARLA cùng tag, chỉ thư mục PythonAPI/examples/nvidia.
NUREC="$ROOT/PythonAPI/examples/nvidia/nurec"
if [ ! -d "$NUREC/nre" ]; then
  SRC="$PARENT/.carla-src"
  rm -rf "$SRC"
  git clone -q --depth 1 --branch "$CARLA_TAG" --filter=blob:none --sparse \
    https://github.com/carla-simulator/carla.git "$SRC"
  git -C "$SRC" sparse-checkout set PythonAPI/examples/nvidia
  mkdir -p "$ROOT/PythonAPI/examples"
  rm -rf "$ROOT/PythonAPI/examples/nvidia"
  mv "$SRC/PythonAPI/examples/nvidia" "$ROOT/PythonAPI/examples/nvidia"
  rm -rf "$SRC"
fi

step 3 "venv $VENV: gói carla, grpcio, protobuf 5"
# wheel của gói carla đi kèm CARLA, mỗi bản Python một wheel: chọn bản của môi trường chính nếu có,
# không thì 3.10
MAIN_OK=0
if [ -n "$MAIN_PY" ] && "$MAIN_PY" -c "import torch, gsplat" 2>/dev/null; then MAIN_OK=1; fi
WANT="cp310"
[ "$MAIN_OK" = 0 ] || WANT="$("$MAIN_PY" -c 'import sys; print(f"cp{sys.version_info[0]}{sys.version_info[1]}")')"
WHEELS="$(ls "$ROOT"/PythonAPI/carla/dist/carla-*-cp3*-*linux*.whl)"
WHEEL="$(echo "$WHEELS" | grep -m1 -- "-$WANT-" || true)"
if [ -z "$WHEEL" ]; then
  [ "$MAIN_OK" = 0 ] || { echo "CARLA không có wheel $WANT cho Python của môi trường chính" >&2; exit 1; }
  WHEEL="$(echo "$WHEELS" | head -1)"
fi
TAG="$(basename "$WHEEL" | grep -o -- '-cp3[0-9]*-' | head -1 | tr -d '-')"
PYVER="3.${TAG#cp3}"
# venv do script này tạo (có file đánh dấu) thì dựng lại cho sạch; venv có sẵn của người dùng giữ nguyên
[ ! -f "$VENV/.drive2sim-carla" ] || rm -rf "$VENV"
if [ ! -x "$PY" ]; then
  "$UV" venv -q -p "$PYVER" "$VENV"
  touch "$VENV/.drive2sim-carla"
fi
export VIRTUAL_ENV="$VENV" UV_HTTP_TIMEOUT=900
if [ "$MAIN_OK" = 1 ]; then
  # Server render của run OmniRe, Street GS cần torch, gsplat... của môi trường chính, nhưng stub NuRec
  # cần protobuf 5 (môi trường chính giữ protobuf 3). Venv này chỉ cài carla, grpcio, protobuf 5,
  # pygame; file .pth nối site-packages của môi trường chính vào sau, nên protobuf 5 ở đây được ưu tiên.
  "$UV" pip install -q --no-deps "$WHEEL" grpcio "protobuf>=5.29,<6" pygame
  SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  "$MAIN_PY" -c 'import site; print("\n".join(site.getsitepackages()))' > "$SITE/drive2sim_main_env.pth"
else
  # chưa có môi trường chính: đủ cho cảnh Instant NuRec (PLY), chưa lái được run DriveStudio
  "$UV" pip install -q "$WHEEL" grpcio "protobuf>=5.29,<6" pygame numpy scipy pyyaml pillow \
    opencv-python-headless pydantic
fi

step 4 "kiểm tra"
"$PY" - "$NUREC" "$MAIN_OK" <<'EOF'
import sys

import carla
import google.protobuf
import grpc  # noqa: F401

sys.path.insert(0, sys.argv[1])
import nre.grpc.protos.sensorsim_pb2_grpc  # noqa: F401,E402

extra = ""
if sys.argv[2] == "1":
    import gsplat  # noqa: F401
    import torch

    extra = f", torch {torch.__version__} (môi trường chính)"
print(f"CARLA OK, protobuf {google.protobuf.__version__}{extra}, stub NuRec OK")
EOF
echo "CarlaUnreal.sh: $(launcher)"
