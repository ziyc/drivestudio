#!/usr/bin/env bash
# Bốn thực nghiệm tuần 05 trên máy GPU thuê, chạy tuần tự, mỗi bước bỏ qua nếu đã xong:
#   chunks   OmniRe cảnh dài chia chunk (khung 0–463: 0–175, 144–319, 288–463, như c1–c3 cũ)
#   instant  Instant NuRec                  (nurec)
#   refine   Instant NuRec + Refinement     (nurec_hybrid)
#   full     Instant NuRec + NuRec          (nurec_hybrid_full; cần Docker, GPU > 24 GB)
#   dynamic  Instant NuRec có vật chuyển động (include_dynamic): mẫu để viết scene graph sau
#
# Chạy TRÊN MÁY THUÊ, ở gốc repo, env drive2sim đã bật (envs/vast.sh exec bật sẵn):
#   bash envs/week05_experiments.sh all            # hoặc một bước: chunks | instant | refine | full | dynamic
#   bash envs/week05_experiments.sh status
#   STEPS="instant refine dynamic chunks" bash envs/week05_experiments.sh all   # bỏ bước full (máy không Docker)
# Từ máy mình:
#   bash envs/vast.sh exec 'nohup bash envs/week05_experiments.sh all > logs/week05.log 2>&1 &'
#   bash envs/vast.sh pull                         # kéo runs/, cache/ về đúng chỗ ở máy mình
#
# Kết quả nằm ở chỗ thường của run (runs/<scene>/<approach>/<run_id>/d2s/...), giống chạy trên máy
# mình: Studio thấy ngay sau khi pull. Mỗi run có thêm d2s/repro.json (manifest tái lập) và video
# chase có trời (run NuRec). Nhóm chunk ghi ở chunk_groups/. Danh sách run của đợt này:
# logs/week05_runs.txt (bước<TAB>run_id).
#
# Cần trước: cảnh kitti360_0003_long và split every8_stereo_long trên máy thuê
# (envs/vast.sh push-scene, hoặc envs/fetch_week05_scenes.sh kitti), môi trường Instant NuRec
# (envs/install_nurec.sh), với bước full: NuRec của NVIDIA (envs/install_nurec_full.sh).
# Runbook: docs/experiments/remote_validation_runbook.md (A, B, E).
set -euo pipefail

SCENE="${SCENE:-kitti360_0003_long}"
SPLIT="${SPLIT:-every8_stereo_long}"           # ba run NuRec: cùng cảnh, cùng split
CHUNK_BASE="${CHUNK_BASE:-every8_stereo_t464}"  # split gốc của nhóm chunk, khung 0–463
CHUNK_RANGE="${CHUNK_RANGE:-0,463}"
OMNIRE_SETS=(--set renderer=3dgeer --set fastgs=true)  # cấu hình c1, c2 cũ
LOGS="${LOGS:-logs}"
# Giới hạn giờ mỗi bước: chốt cuối khi một bước treo mà vẫn ghi file (bộ canh envs/vast_watchdog.sh
# bắt treo thật: không file nào đổi và GPU rảnh). Đặt khoảng 3 lần ước tính trên RTX 3090 để không
# cắt bước chạy chậm hợp lệ. Bước bị cắt chạy tiếp được: chạy lại script, stage đã xong giữ nguyên,
# train.drivestudio train tiếp từ checkpoint_resume.pth.
STEP_HOURS_instant="${STEP_HOURS_instant:-3}"
STEP_HOURS_refine="${STEP_HOURS_refine:-4}"
STEP_HOURS_dynamic="${STEP_HOURS_dynamic:-3}"
STEP_HOURS_full="${STEP_HOURS_full:-10}"
STEP_HOURS_chunks="${STEP_HOURS_chunks:-15}"
# Split stereo (image_00, image_01 chỉ test): chỉ image_00 làm context, nên dùng model một camera
# pa-front như các run N0–N2 cũ (mặc định pa-multiview cần image_00, 02, 03).
NUREC_SETS=(--set model=pa-front)
RUNS_FILE="$LOGS/week05_runs.txt"
mkdir -p "$LOGS"
touch "$RUNS_FILE"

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

start_or_resume() {  # <bước> <đối số d2s run start...>: chạy mới, hoặc chạy tiếp run đã ghi của bước
  local step="$1"; shift
  local run_id
  run_id="$(run_of "$step")"
  if [ -n "$run_id" ]; then
    if [ "$(status_of "$run_id")" = succeeded ]; then log "$step: $run_id đã xong"; return 0; fi
    log "$step: chạy tiếp $run_id"
    d2s run resume "$run_id" || return 1
  else
    log "$step: d2s run start $*"
    local out
    out="$(d2s run start "$@" --executor local --json --quiet | tail -1)" || true
    run_id="$(echo "$out" | json_field "['run_id']" 2>/dev/null || true)"
    if [ -z "$run_id" ]; then log "$step: không tạo được run: $out"; return 1; fi
    record "$step" "$run_id"
    [ "$(status_of "$run_id")" = succeeded ] || { log "$step: $run_id lỗi"; return 1; }
  fi
  finish_run "$run_id"
}

chase_sky() {  # video chase có trời cho run Instant NuRec / + Refinement
  local run_id
  run_id="$(run_of "$1")"
  [ -n "$run_id" ] && [ "$(status_of "$run_id")" = succeeded ] || return 0
  local marker="$LOGS/week05_chase_$run_id.done"  # chạy lại script không xuất lại video
  [ -f "$marker" ] && return 0
  d2s export video "$run_id" --set preset=chase --set sky=true --set keep_frames=true \
    && touch "$marker" || log "$1: video chase lỗi"
}

step_chunks() {
  if [ ! -f "data/$SCENE/splits/$CHUNK_BASE.json" ]; then
    d2s split create "$SCENE" --strategy every_nth_frame:8 --cameras image_00,image_01 \
      --test-only-cameras image_01 --frame-range "$CHUNK_RANGE" --split "$CHUNK_BASE" --quiet
  fi
  local done_runs=() run_id
  for run_id in $(awk -F'\t' '$1 ~ /^chunk/ {print $2}' "$RUNS_FILE"); do done_runs+=("$run_id"); done
  if [ "${#done_runs[@]}" -gt 0 ]; then
    for run_id in "${done_runs[@]}"; do
      [ "$(status_of "$run_id")" = succeeded ] || d2s run resume "$run_id" || true
      finish_run "$run_id"
    done
    return 0
  fi
  log "chunks: d2s run chunks omnire --split $CHUNK_BASE"
  local out
  out="$(d2s run chunks omnire --scene "$SCENE" --split "$CHUNK_BASE" "${OMNIRE_SETS[@]}" \
    --json --no-run --quiet | tail -1)"
  local i=1
  for run_id in $(echo "$out" | python -c "import json,sys; [print(c['run_id']) for c in json.load(sys.stdin)['chunks']]"); do
    record "chunk$i" "$run_id"; i=$((i + 1))
  done
  for run_id in $(awk -F'\t' '$1 ~ /^chunk/ {print $2}' "$RUNS_FILE"); do
    d2s run resume "$run_id" || log "chunks: $run_id lỗi, chạy tiếp chunk sau"
    finish_run "$run_id"
  done
}

step_instant() {
  start_or_resume instant nurec --scene "$SCENE" --split "$SPLIT" "${NUREC_SETS[@]}" && chase_sky instant
}
step_refine() {
  start_or_resume refine nurec_hybrid --scene "$SCENE" --split "$SPLIT" "${NUREC_SETS[@]}" \
    && chase_sky refine
}
step_full() { start_or_resume full nurec_hybrid_full --scene "$SCENE" --split "$SPLIT" "${NUREC_SETS[@]}"; }
step_dynamic() {
  start_or_resume dynamic nurec --scene "$SCENE" --split "$SPLIT" "${NUREC_SETS[@]}" \
    --set include_dynamic=true
}

status() {
  local step run_id
  while IFS=$'\t' read -r step run_id; do
    printf '%-9s %-36s %s\n' "$step" "$run_id" "$(status_of "$run_id")"
  done < "$RUNS_FILE"
}

case "${1:-}" in
  chunks|instant|refine|full|dynamic) "step_$1" ;;
  all)
    # NuRec trước (nhanh, có kết quả sớm), OmniRe chunk sau cùng (lâu nhất). Bước lỗi không chặn
    # bước sau; mã thoát 1 nếu có bước lỗi.
    # Mỗi bước có giới hạn giờ (STEP_HOURS_<bước>): bước treo bị dừng thay vì giữ máy tính tiền.
    # Xong (kể cả có bước lỗi) thì ghi logs/week05.done: envs/vast_watchdog.sh kéo run về và dừng máy.
    failed=0
    rm -f "$LOGS/week05.done"
    for step in ${STEPS:-instant refine dynamic full chunks}; do
      hours_var="STEP_HOURS_$step"
      hours="${!hours_var:-}"
      timeout --signal=INT --kill-after=300 "${hours:-4}h" bash "$0" "$step" \
        || { log "$step: LỖI hoặc quá ${hours:-4} giờ"; failed=1; }
    done
    status | tee "$LOGS/week05.done"
    exit "$failed"
    ;;
  status) status ;;
  *) sed -n '2,25p' "$0"; exit 2 ;;
esac
