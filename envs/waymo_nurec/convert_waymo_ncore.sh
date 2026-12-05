#!/bin/bash
# Chuyển một tfrecord Waymo sang clip NCore V4 bằng converter chính thức của NVIDIA (NCore v18.7.0),
# để chạy Instant NuRec trên cảnh Waymo (thí nghiệm 04/12/2026, chưa nối vào stage prep.ncore).
#
# Dùng: convert_waymo_ncore.sh <thư mục chỉ chứa tfrecord> <thư mục ra> <thư mục làm việc>
#
# Ghi chú môi trường (đã kiểm): converter là module Bazel và cần TensorFlow + waymo_open_dataset,
# nên dựng venv Python 3.11 riêng ở <thư mục làm việc>/wvenv: tensorflow-cpu 2.12.1,
# nvidia-ncore 18.7.0, waymo-open-dataset-tf-2-12-0 cài --no-deps (gói đó ghim numpy 1.23 và pandas
# xung đột với nvidia-ncore), tqdm, debugpy. Mã converter lấy từ tag v18.7.0 của repo NVIDIA/ncore
# (thư mục tools/); phải khớp bản ncore đã cài, bản HEAD đòi API mới hơn.
# Một chỗ phải sửa trong bản sao của converter: converter.py dòng
# `frame.ParseFromString(bytearray(data.numpy()))` đổi thành `bytes(...)`, vì protobuf mới từ chối
# bytearray (script dưới làm bằng sed). `tools.debug` của converter import debugpy nên cần cài nó.
set -euo pipefail
IN=$1; OUT=$2; WORK=$3
[ -d "$WORK/wvenv" ] || {
  uv venv --python 3.11 "$WORK/wvenv"
  uv pip install --python "$WORK/wvenv/bin/python" tensorflow-cpu==2.12.1 nvidia-ncore==18.7.0 \
    click universal_pathlib tqdm debugpy
  uv pip install --python "$WORK/wvenv/bin/python" --no-deps waymo-open-dataset-tf-2-12-0
}
[ -d "$WORK/ncore_v187" ] || {
  git clone --depth 1 --branch v18.7.0 https://github.com/NVIDIA/ncore.git "$WORK/ncore_v187"
  mkdir -p "$WORK/tools_only" && cp -r "$WORK/ncore_v187/tools" "$WORK/tools_only/tools"
  sed -i 's/ParseFromString(bytearray(\(.*\)))$/ParseFromString(bytes(\1))/' \
    "$WORK/tools_only/tools/data_converter/waymo/converter.py"
}
cd /tmp
PYTHONPATH="$WORK/tools_only" TF_CPP_MIN_LOG_LEVEL=3 CUDA_VISIBLE_DEVICES= \
  "$WORK/wvenv/bin/python" -m tools.data_converter.waymo.converter \
  --root-dir "$IN" --output-dir "$OUT" waymo-v4
