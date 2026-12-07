#!/usr/bin/env bash
# Thực nghiệm tuần 05 trên máy GPU thuê, chạy tuần tự, mỗi bước bỏ qua nếu đã xong.
#
# Hai cách dùng camera (biến thể), cùng cảnh kitti360_0003_long, image_01 luôn chỉ để chấm (R2):
#   A  stereo: train image_00 (pinhole);                        NuRec model pa-front
#   B  4 cam:  train image_00 (pinhole), image_02, image_03 (mắt cá); NuRec model pa-multiview
#
# Bước (viết <biến thể>:<bước>, ví dụ A:instant):
#   instant    Instant NuRec                     (nurec)
#   refine     Instant NuRec + Refinement 30k    (nurec_hybrid)
#   dynamic    Instant NuRec có vật chuyển động  (include_dynamic): mẫu để viết scene graph sau
#   full       Instant NuRec + NuRec             (nurec_hybrid_full; cần Docker, GPU > 24 GB)
#   chunks     OmniRe chia chunk, khung 0–463 (0–175, 144–319, 288–463, như c1–c3 cũ)
#   fixer      Instant NuRec + Refinement 30k + vòng Fixer khi train (fixer=true, Difix3D+), kèm video
#              chase có Fixer                                     [cần envs/install_fixer.sh]
#   fixvideo   video chase có Fixer (vá từng khung, không train lại) cho run của bước refine
#   refine81k  như refine, 81.000 bước (như N2 cũ)            [tuỳ chọn, không trong mặc định]
#   refine2m   Instant NuRec 2 triệu Gaussian + Refinement 81.000 bước (mặc định chỉ 500 nghìn)
#   long       OmniRe cả cảnh, lịch dài 81.000 bước (như F1)  [tuỳ chọn, không trong mặc định]
#
# Chạy TRÊN MÁY THUÊ, ở gốc repo, env drive2sim đã bật (envs/vast.sh exec bật sẵn):
#   bash envs/week05_experiments.sh all                  # các bước trong STEPS
#   bash envs/week05_experiments.sh A:instant            # một bước
#   bash envs/week05_experiments.sh status
#   STEPS="A:full B:full" bash envs/week05_experiments.sh all     # đợt 2, máy có Docker
# Từ máy mình:
#   bash envs/vast.sh exec 'nohup bash envs/week05_experiments.sh all > logs/week05.log 2>&1 &'
#   bash envs/vast.sh pull                               # kéo runs/, cache/ về đúng chỗ
#
# Kết quả nằm ở chỗ thường của run (runs/<scene>/<approach>/<run_id>/d2s/...), giống chạy trên máy
# mình: Studio thấy ngay sau khi pull. Mỗi run có thêm d2s/repro.json (manifest tái lập); run
# Instant NuRec có video chase có trời. Nhóm chunk ở chunk_groups/. Danh sách run của đợt:
# logs/week05_runs.txt (bước<TAB>run_id).
#
# Cần trước: cảnh kitti360_0003_long trên máy thuê, môi trường Instant NuRec với cả hai checkpoint
# (envs/install_nurec.sh --models pa-multiview,pa-front), với bước full: NuRec của NVIDIA
# (envs/install_nurec_full.sh). Runbook: docs/experiments/remote_validation_runbook.md.
set -euo pipefail

SCENE="${SCENE:-kitti360_0003_long}"
CHUNK_RANGE="${CHUNK_RANGE:-0,463}"
OMNIRE_SETS=(--set renderer=3dgeer --set fastgs=true)  # cấu hình c1, c2 cũ
LOGS="${LOGS:-logs}"
# Mặc định đợt 1 (máy không Docker): NuRec trước (nhanh, có kết quả sớm), OmniRe chunk sau cùng.
STEPS="${STEPS:-A:instant A:refine A:dynamic B:instant B:refine B:dynamic A:chunks B:chunks}"
# Giới hạn giờ mỗi bước: chốt cuối khi một bước treo mà vẫn ghi file (bộ canh envs/vast_watchdog.sh
# bắt treo thật: không file nào đổi và GPU rảnh). Khoảng 3 lần ước tính trên RTX 4090, để không
# cắt bước chạy chậm hợp lệ. Bước bị cắt chạy tiếp được: chạy lại script, stage đã xong giữ nguyên,
# train.drivestudio train tiếp từ checkpoint_resume.pth.
hours_of() {
  case "$1" in
    instant|dynamic) echo 3 ;;
    refine) echo 4 ;;
    refine81k|refine2m) echo 8 ;;
    fixer) echo 5 ;;
    fixvideo) echo 2 ;;
    full) echo 10 ;;
    chunks) echo 12 ;;
    long) echo 8 ;;
  esac
}
RUNS_FILE="$LOGS/week05_runs.txt"
mkdir -p "$LOGS"
touch "$RUNS_FILE"

use_variant() {  # đặt split và model theo biến thể A hoặc B
  VARIANT="$1"
  case "$1" in
    A)
      CAMERAS=image_00,image_01
      SPLIT="every8_stereo_long"; CHUNK_BASE="every8_stereo_t464"
      # Chỉ image_00 làm context: model một camera pa-front, như N0–N2 cũ
      NUREC_SETS=(--set model=pa-front) ;;
    B)
      CAMERAS=image_00,image_01,image_02,image_03
      SPLIT="every8_mixed4_long"; CHUNK_BASE="every8_mixed4_t464"
      # Context image_00, image_02, image_03; mắt cá resample về F-theta 120° (rectify120)
      NUREC_SETS=(--set model=pa-multiview) ;;
    *) echo "biến thể $1 không có (A hoặc B)" >&2; exit 2 ;;
  esac
}

ensure_split() {  # <split_id> [<đoạn khung>]: tạo nếu chưa có, image_01 chỉ để chấm
  local split="$1" range="${2:-}"
  [ -f "data/$SCENE/splits/$split.json" ] && return 0
  d2s split create "$SCENE" --strategy every_nth_frame:8 --cameras "$CAMERAS" \
    --test-only-cameras image_01 ${range:+--frame-range "$range"} --split "$split" --quiet
}

log() { echo "[$(date +%H:%M:%S)] $*"; }
run_of() { awk -F'\t' -v s="$1" '$1 == s {print $2}' "$RUNS_FILE" | tail -1; }
record() { printf '%s\t%s\n' "$1" "$2" >> "$RUNS_FILE"; }
json_field() { python -c "import json,sys; print(json.load(sys.stdin)$1)"; }

status_of() {  # trạng thái run, hoặc rỗng
  d2s run status "$1" --json 2>/dev/null | json_field "['status']" 2>/dev/null || true
}

finish_run() {  # manifest tái lập vào thư mục run
  local run_id="$1" run_dir
  run_dir="$(python -c "from drive2sim.engine.workdir import Workdir; print(Workdir.from_env(None).find_run('$run_id'))")"
  python -m drive2sim.scripts.repro_manifest "$run_id" --out "$run_dir/d2s/repro.json" || true
}

start_or_resume() {  # <khoá> <đối số d2s run start...>: chạy mới, hoặc chạy tiếp run đã ghi của khoá
  local key="$1"; shift
  local run_id
  run_id="$(run_of "$key")"
  if [ -n "$run_id" ]; then
    if [ "$(status_of "$run_id")" = succeeded ]; then log "$key: $run_id đã xong"; return 0; fi
    log "$key: chạy tiếp $run_id"
    d2s run resume "$run_id" || return 1
  else
    log "$key: d2s run start $*"
    local out
    out="$(d2s run start "$@" --executor local --json --quiet)" || true  # JSON nhiều dòng
    run_id="$(echo "$out" | json_field "['run_id']" 2>/dev/null || true)"
    if [ -z "$run_id" ]; then log "$key: không tạo được run: $(echo "$out" | tail -n 20)"; return 1; fi
    record "$key" "$run_id"
    [ "$(status_of "$run_id")" = succeeded ] || { log "$key: $run_id lỗi"; return 1; }
  fi
  finish_run "$run_id"
}

chase_sky() {  # <khoá> [keep_frames=true|false]: video chase có trời cho run NuRec, một lần
  local run_id
  run_id="$(run_of "$1")"
  [ -n "$run_id" ] && [ "$(status_of "$run_id")" = succeeded ] || return 0
  local marker="$LOGS/week05_chase_$run_id.done"
  [ -f "$marker" ] && return 0
  d2s export video "$run_id" --set preset=chase --set sky=true --set "keep_frames=${2:-true}" \
    && touch "$marker" || log "$1: video chase lỗi"
}

fixer_video() {  # <khoá>: video chase có trời và có Fixer (novel_fixer.mp4) cho run của khoá, một lần
  local run_id
  run_id="$(run_of "$1")"
  [ -n "$run_id" ] && [ "$(status_of "$run_id")" = succeeded ] || { log "$1: chưa có run xong để vá"; return 1; }
  local marker="$LOGS/week05_fixvideo_$run_id.done"
  [ -f "$marker" ] && return 0
  d2s export video "$run_id" --set preset=chase --set sky=true --set fixer=true --set keep_frames=true \
    && touch "$marker" || { log "$1: video Fixer lỗi"; return 1; }
}

nurec_step() {  # <khoá> <approach> [--set ...]: một run NuRec trên split của biến thể
  local key="$1" approach="$2"; shift 2
  ensure_split "$SPLIT"
  start_or_resume "$key" "$approach" --scene "$SCENE" --split "$SPLIT" "${NUREC_SETS[@]}" "$@"
}

step_chunks() {
  local key="$VARIANT:chunk" run_id out i=1
  ensure_split "$CHUNK_BASE" "$CHUNK_RANGE"
  if [ -z "$(awk -F'\t' -v k="$key" 'index($1, k) == 1' "$RUNS_FILE")" ]; then
    log "$key: d2s run chunks omnire --split $CHUNK_BASE"
    out="$(d2s run chunks omnire --scene "$SCENE" --split "$CHUNK_BASE" "${OMNIRE_SETS[@]}" \
      --json --no-run --quiet)"
    for run_id in $(echo "$out" | python -c "import json,sys; [print(c['run_id']) for c in json.load(sys.stdin)['chunks']]"); do
      record "$key$i" "$run_id"; i=$((i + 1))
    done
  fi
  local failed=0
  for run_id in $(awk -F'\t' -v k="$key" 'index($1, k) == 1 {print $2}' "$RUNS_FILE"); do
    if [ "$(status_of "$run_id")" != succeeded ]; then
      d2s run resume "$run_id" || { log "$key: $run_id lỗi, chạy tiếp chunk sau"; failed=1; }
    fi
    finish_run "$run_id"
  done
  return "$failed"
}

run_step() {  # <biến thể>:<bước>
  use_variant "${1%%:*}"
  local key="$1"
  case "${1#*:}" in
    instant) nurec_step "$key" nurec && chase_sky "$key" ;;
    refine) nurec_step "$key" nurec_hybrid && chase_sky "$key" ;;
    refine81k) nurec_step "$key" nurec_hybrid --set train.nurec_refine.iters=81000 && chase_sky "$key" ;;
    refine2m)
      nurec_step "$key" nurec_hybrid --set n_gaussians=2000000 --set refine_iters=81000 \
        && chase_sky "$key" false ;;  # khung rời ~3,5 GB mỗi run
    dynamic) nurec_step "$key" nurec --set include_dynamic=true ;;
    fixer) nurec_step "$key" nurec_hybrid --set fixer=true && fixer_video "$key" ;;
    fixvideo) fixer_video "${key%%:*}:refine" ;;
    full) nurec_step "$key" nurec_hybrid_full ;;
    chunks) step_chunks ;;
    long)
      ensure_split "$SPLIT"
      start_or_resume "$key" omnire --scene "$SCENE" --split "$SPLIT" "${OMNIRE_SETS[@]}" \
        --set schedule=long ;;
    *) echo "bước ${1#*:} không có" >&2; return 2 ;;
  esac
}

status() {
  local key run_id
  while IFS=$'\t' read -r key run_id; do
    printf '%-12s %-40s %s\n' "$key" "$run_id" "$(status_of "$run_id")"
  done < "$RUNS_FILE"
}

case "${1:-}" in
  [AB]:*) run_step "$1" ;;
  all)
    # Mỗi bước chạy dưới timeout; bước lỗi không chặn bước sau. Xong (kể cả có bước lỗi) thì ghi
    # logs/week05.done: envs/vast_watchdog.sh kéo run về và dừng máy.
    failed=0
    rm -f "$LOGS/week05.done"
    for step in $STEPS; do
      hours="$(hours_of "${step#*:}")"
      timeout --signal=INT --kill-after=300 "${hours:-4}h" bash "$0" "$step" \
        || { log "$step: LỖI hoặc quá ${hours:-4} giờ"; failed=1; }
    done
    status | tee "$LOGS/week05.done"
    exit "$failed"
    ;;
  status) status ;;
  *) sed -n '2,34p' "$0"; exit 2 ;;
esac
