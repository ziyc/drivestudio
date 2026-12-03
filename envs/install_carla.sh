#!/usr/bin/env bash
# Cài CARLA 1.0 cho stage render.carla và trang Lái thử của Studio: gói Linux + venv có gói carla.
#   bash envs/install_carla.sh   # vào $D2S_CARLA_ROOT, mặc định ~/opt/carla/Carla-1.0-Linux-Shipping
# Venv ở $D2S_CARLA_PYTHON (mặc định ~/venvs/carla/bin/python). Cần Linux, GPU NVIDIA, uv, curl và
# khoảng 55 GB trống lúc cài (gói 14 GB, giải nén ~40 GB; gói nén xoá sau khi giải nén, đặt
# D2S_CARLA_KEEP_TARBALL=1 để giữ). Không cần sudo hay Docker. Chạy lại được: bước đã xong thì bỏ
# qua, tải dở thì tải tiếp.
set -euo pipefail
URL="${D2S_CARLA_URL:-https://downloads.carlasim.com/Linux/CARLA_1.0/CARLA_1.0.tar.gz}"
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
  # tải vào .part rồi đổi tên: lần chạy sau thấy file .part thì tải tiếp từ chỗ dở
  curl -fL -C - --retry 10 --retry-delay 5 -o "$TARBALL.part" "$URL"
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

step 3 "venv $VENV: gói carla, grpcio, protobuf 5"
# wheel của gói carla đi kèm CARLA, mỗi bản Python một wheel: chọn 3.10 nếu có
WHEELS="$(ls "$ROOT"/PythonAPI/carla/dist/carla-*-cp3*-*linux*.whl)"
WHEEL="$(echo "$WHEELS" | grep -m1 -- '-cp310-' || echo "$WHEELS" | head -1)"
TAG="$(basename "$WHEEL" | grep -o -- '-cp3[0-9]*-' | head -1 | tr -d '-')"
PYVER="3.${TAG#cp3}"
[ -x "$PY" ] || "$UV" venv -q -p "$PYVER" "$VENV"
export VIRTUAL_ENV="$VENV" UV_HTTP_TIMEOUT=900
"$UV" pip install -q "$WHEEL" grpcio "protobuf>=5,<6" numpy opencv-python-headless pyyaml pydantic
REQ="$ROOT/PythonAPI/examples/nvidia/nurec/requirements.txt"
[ ! -f "$REQ" ] || "$UV" pip install -q -r "$REQ" grpcio "protobuf>=5,<6"

step 4 "kiểm tra"
"$PY" -c "import carla, grpc; print('CARLA OK, gói carla', carla.__file__)"
echo "CarlaUnreal.sh: $(launcher)"
