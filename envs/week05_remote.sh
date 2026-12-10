#!/usr/bin/env bash
# Phía máy thuê của đợt chạy tuần 05 (envs/week05_vast.sh gọi; không cần chạy tay).
#
#   bash envs/week05_remote.sh chain     # toàn bộ, chạy nền: tải dữ liệu ‖ cài Instant NuRec ‖
#                                        # chờ env chính -> ingest -> week05_experiments.sh all
#   bash envs/week05_remote.sh fetch     # chỉ tải KITTI-360 drive 0003 từ nguồn chính thức
#   bash envs/week05_remote.sh ingest    # chỉ dựng cảnh kitti360_0003_long
#
# Dữ liệu chính thức: các file người dùng tải ở cvlibs.net (đã đăng nhập) nằm ở kitti360_official/
# (week05_vast.sh chép lên): calibration.zip, data_poses.zip, data_3d_bboxes.zip và ba script tải
# download_2d_perspective.sh, download_2d_fisheye.sh, download_3d_velodyne.sh. Ba script chạy y
# nguyên trừ danh sách chuỗi, chỉ còn 2013_05_28_drive_0003_sync.
#
# Mốc trong logs/: week05_prep.log (FETCH_DONE, NUREC_ENV_DONE, INGEST_DONE); hỏng thì ghi
# logs/week05.failed để envs/vast_watchdog.sh dừng máy ngay thay vì chờ phát hiện treo.
set -euo pipefail

SEQ=2013_05_28_drive_0003_sync
SCENE="${SCENE:-kitti360_0003_long}"
OFFICIAL="${OFFICIAL:-kitti360_official}"
RAW="${RAW:-/workspace/raw/kitti360}"
EXPECTED_FRAMES=864  # cảnh dài của tuần 04 (khung gốc 167 trở đi)
mkdir -p logs

log() { echo "[$(date +%H:%M:%S)] $*"; }
fail() { log "LỖI: $*"; echo "$*" > logs/week05.failed; exit 1; }

fetch() {  # ba script chính thức tải vào $RAW/KITTI-360 (data_2d_raw/, data_3d_raw/); thêm calib, pose, box
  local root="$RAW/KITTI-360" name
  [ -f "$root/.fetch_done" ] && { log "dữ liệu đã có ở $root"; return 0; }
  [ -d "$OFFICIAL" ] || fail "thiếu $OFFICIAL/ (file tải từ cvlibs.net)"
  mkdir -p "$root"
  for name in calibration.zip data_3d_bboxes.zip; do
    [ -f "$OFFICIAL/$name" ] || fail "thiếu $OFFICIAL/$name"
    unzip -q -o "$OFFICIAL/$name" -d "$root"
  done
  [ -f "$OFFICIAL/data_poses.zip" ] || fail "thiếu $OFFICIAL/data_poses.zip"
  cp "$OFFICIAL/data_poses.zip" "$root/"  # ingest và prep.ncore đọc thẳng file zip
  # Script chính thức: train_list chín chuỗi, vòng "for sequence in ${train_list[@]}", tải zip từ
  # S3 của KITTI-360 bằng wget rồi giải nén vào KITTI-360/data_2d_raw|data_3d_raw. Chỉ đổi vòng lặp
  # thành một chuỗi; cả ba chạy ở $RAW nên ghi chung một gốc KITTI-360/.
  for name in download_2d_perspective.sh download_2d_fisheye.sh download_3d_velodyne.sh; do
    [ -f "$OFFICIAL/$name" ] || fail "thiếu $OFFICIAL/$name"
    sed -E "s/^([[:space:]]*for[[:space:]]+[a-z_]+[[:space:]]+in[[:space:]]+)\\$\\{train_list\\[@\\]\\}/\\1$SEQ/" \
      "$OFFICIAL/$name" > "$RAW/$name"
    grep -q "in $SEQ" "$RAW/$name" || fail "$name: không thấy vòng lặp theo danh sách chuỗi để thu về $SEQ"
    log "chạy $name (chỉ $SEQ)"
    (cd "$RAW" && bash "$name") || fail "$name lỗi"
  done
  local cam
  for cam in image_00 image_01; do
    [ -n "$(ls "$root/data_2d_raw/$SEQ/$cam/data_rect" 2>/dev/null | head -1)" ] || fail "thiếu ảnh $cam"
  done
  for cam in image_02 image_03; do
    [ -n "$(ls "$root/data_2d_raw/$SEQ/$cam/data_rgb" 2>/dev/null | head -1)" ] || fail "thiếu ảnh $cam"
  done
  [ -n "$(ls "$root/data_3d_raw/$SEQ/velodyne_points/data" 2>/dev/null | head -1)" ] || fail "thiếu Velodyne"
  pack_tars "$root"
  touch "$root/.fetch_done"
  log "FETCH_DONE ($(du -sh "$root" | cut -f1); image_00: $(ls "$root/data_2d_raw/$SEQ/image_00/data_rect" | wc -l) ảnh)"
}

pack_tars() {  # prep.ncore (converter NCore) đọc data_2d_raw/<seq>_image_0X.tar, data_3d_raw/<seq>.tar
  # (định dạng bản tải cũ); tar không nén của thư mục đã giải nén, converter tìm file theo tên
  local root="$1" cam
  for cam in image_00 image_01 image_02 image_03; do
    [ -f "$root/data_2d_raw/${SEQ}_$cam.tar" ] ||
      tar -cf "$root/data_2d_raw/${SEQ}_$cam.tar" -C "$root/data_2d_raw/$SEQ" "$cam"
  done
  [ -f "$root/data_3d_raw/$SEQ.tar" ] || tar -cf "$root/data_3d_raw/$SEQ.tar" -C "$root/data_3d_raw" "$SEQ"
  log "đã đóng tar cho prep.ncore"
}

ingest() {
  if [ -f "data/$SCENE/manifest.yaml" ]; then log "cảnh $SCENE đã có"; return 0; fi
  d2s scene ingest "$RAW/KITTI-360" --sequence "$SEQ" --start-frame 167 --scene "$SCENE" || fail "ingest lỗi"
  local n
  n="$(wc -l < "data/$SCENE/frame_ids.txt")"
  [ "$n" = "$EXPECTED_FRAMES" ] || log "CHÚ Ý: cảnh có $n khung, tuần 04 là $EXPECTED_FRAMES (vẫn chạy tiếp)"
  log "INGEST_DONE ($n khung)"
}

wait_setup() {  # env chính do envs/vast.sh setup cài ở nền, ghi SETUP_DONE vào setup.log
  local i
  for i in $(seq 1 180); do  # tối đa 3 giờ
    grep -q SETUP_DONE setup.log 2>/dev/null && return 0
    if ! pgrep -f "install_main.sh|conda env create" > /dev/null && [ "$i" -gt 3 ]; then
      fail "cài env chính dừng mà không có SETUP_DONE (xem setup.log)"
    fi
    sleep 60
  done
  fail "cài env chính quá 3 giờ"
}

chain() {
  rm -f logs/week05.failed
  log "bắt đầu: tải dữ liệu và cài Instant NuRec song song với env chính"
  (fetch > logs/week05_fetch.log 2>&1) &
  local fetch_pid=$!
  # Instant NuRec dùng venv uv riêng, không cần conda env chính: cài song song
  bash envs/install_nurec.sh --models pa-multiview,pa-front > logs/week05_nurec_env.log 2>&1 \
    || fail "cài Instant NuRec lỗi (logs/week05_nurec_env.log)"
  log "NUREC_ENV_DONE"
  wait "$fetch_pid" || fail "tải dữ liệu lỗi (logs/week05_fetch.log)"
  log "FETCH_DONE"
  wait_setup
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate drive2sim
  ingest
  log "chạy thực nghiệm (logs/week05.log)"
  bash envs/week05_experiments.sh all > logs/week05.log 2>&1 || log "có bước lỗi, xem logs/week05.log"
}

case "${1:-}" in
  chain) chain ;;
  fetch) fetch ;;
  pack) pack_tars "$RAW/KITTI-360" ;;
  ingest) ingest ;;
  *) sed -n '2,16p' "$0"; exit 2 ;;
esac
