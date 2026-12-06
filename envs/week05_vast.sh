#!/usr/bin/env bash
# Đợt chạy tuần 05 trên vast.ai, chạy trên máy mình. Một lệnh làm hết phần dựng máy:
#
#   bash envs/week05_vast.sh up <offer_id> <thư mục file KITTI-360 chính thức>
#   bash envs/week05_vast.sh status      # tiến độ trên máy thuê và bộ canh
#   bash envs/week05_vast.sh archive /media/usb/d2s_week05   # bản đầy đủ (có checkpoint) ra ổ ngoài
#   bash envs/week05_vast.sh destroy     # huỷ máy (hỏi lại); chạy archive trước
#
# Thứ tự (song song chỗ được, để ít giờ máy nhất):
#   1. thuê máy (đĩa VAST_DISK_GB, mặc định 120 GB: tiền lưu trữ tính theo dung lượng kể cả khi dừng)
#   2. bootstrap (apt, uv; bỏ gcloud, không cần cho đợt này)
#   3. chép code + SMPL (envs/vast.sh setup), chép file KITTI-360 nhỏ và ba script tải
#   4. trên máy thuê, chạy nền (envs/week05_remote.sh chain):
#        cài env chính (gsplat... ~40-60 phút) ‖ tải drive 0003 (~10 GB) ‖ cài Instant NuRec + 2 checkpoint
#        -> ingest cảnh dài -> week05_experiments.sh all (NuRec trước, OmniRe chunk sau)
#   5. bộ canh trên máy mình (envs/vast_watchdog.sh): kéo bản nhẹ từng run ngay khi xong, dừng máy
#      khi xong đợt, treo, hỏng lúc chuẩn bị, hoặc chạm trần tiền.
#
# Biến: BUDGET_USD (mặc định 5), WARN_USD (4), VAST_DISK_GB (120), STEPS (xem week05_experiments.sh).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$REPO/.vast.env"
OFFICIAL_FILES=(calibration.zip data_poses.zip data_3d_bboxes.zip
  download_2d_perspective.sh download_2d_fisheye.sh download_3d_velodyne.sh)
export VAST_DISK_GB="${VAST_DISK_GB:-120}"

w4() { bash "$REPO/envs/week04_vast.sh" "$@"; }
vast() { bash "$REPO/envs/vast.sh" "$@"; }

check_official() {  # trước khi thuê: đủ file chưa (thiếu thì không tốn tiền)
  local dir="$1" f missing=0
  for f in "${OFFICIAL_FILES[@]}"; do
    [ -f "$dir/$f" ] || { echo "thiếu $dir/$f" >&2; missing=1; }
  done
  [ "$missing" = 0 ] || exit 2
}

cmd_up() {
  local offer="${1:?cần offer id}" official="${2:?cần thư mục file KITTI-360 chính thức}"
  check_official "$official"
  [ -f "$ENV_FILE" ] && { echo "đã có .vast.env (máy đang thuê?): xoá nó nếu máy cũ đã huỷ" >&2; exit 2; }
  w4 rent "$offer"
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  export VAST_HOST VAST_PORT
  NO_GCLOUD=1 w4 bootstrap
  vast setup  # chép code (gồm smpl_models/), cài env chính ở nền
  local f
  vast exec "mkdir -p kitti360_official"
  for f in "${OFFICIAL_FILES[@]}"; do
    scp -q -P "$VAST_PORT" -o StrictHostKeyChecking=accept-new "$official/$f" \
      "$VAST_HOST:${VAST_DIR:-/workspace/d2s}/kitti360_official/"
  done
  vast exec "STEPS='${STEPS:-}' nohup bash envs/week05_remote.sh chain > logs/week05_prep.log 2>&1 &
             echo 'đã chạy nền: logs/week05_prep.log'"
  mkdir -p "$REPO/logs"
  BUDGET_USD="${BUDGET_USD:-5}" WARN_USD="${WARN_USD:-4}" \
    nohup bash "$REPO/envs/vast_watchdog.sh" > "$REPO/logs/watchdog.log" 2>&1 &
  echo "bộ canh chạy nền (pid $!), log: logs/watchdog.log; tiến độ: bash envs/week05_vast.sh status"
}

cmd_status() {
  vast exec 'tail -n 3 setup.log 2>/dev/null; echo "--- chuẩn bị"; tail -n 8 logs/week05_prep.log 2>/dev/null;
    test -f logs/week05.failed && echo "HỎNG: $(cat logs/week05.failed)";
    echo "--- thực nghiệm"; tail -n 5 logs/week05.log 2>/dev/null; bash envs/week05_experiments.sh status 2>/dev/null;
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader' || true
  echo "--- bộ canh"; tail -n 3 "$REPO/logs/watchdog.log" 2>/dev/null || echo "chưa chạy"
}

cmd_archive() {  # mọi run của đợt, bản đầy đủ, vào <dir>/runs/... (cùng bố cục với workdir)
  local dest="${1:?cần thư mục đích, ví dụ /media/usb/d2s_week05}" run_id n=0
  mkdir -p "$dest"
  for run_id in $(vast exec "cut -f2 logs/week05_runs.txt" | sort -u); do
    D2S_WORKDIR="$dest" bash "$REPO/envs/vast.sh" pull-run "$run_id" && n=$((n + 1))
  done
  echo "đã chép $n run vào $dest/runs ($(du -sh "$dest" | cut -f1))"
}

case "${1:-}" in
  archive) shift; cmd_archive "$@" ;;
  up) shift; cmd_up "$@" ;;
  status) cmd_status ;;
  destroy) w4 destroy ;;
  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
