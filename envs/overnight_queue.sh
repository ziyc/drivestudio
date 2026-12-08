#!/usr/bin/env bash
# Hàng đợi chạy đêm 06–07/12/2026 trên máy vast.ai (docs/experiments/overnight_rerun_vast.md mục 4).
# Chạy trên máy thuê, trong thư mục làm việc (/workspace/d2s), conda env drive2sim đã bật:
#
#   bash envs/overnight_queue.sh [bước ...]     # không đối số: chạy hết theo thứ tự ưu tiên
#   nohup bash envs/overnight_queue.sh > logs/overnight.log 2>&1 &
#
# Mỗi bước là một hàm. Bước xong ghi STEP_<tên>_DONE, lỗi ghi STEP_<tên>_FAIL vào $STATE; bước lỗi
# không dừng cả hàng. Run id của mỗi bước nằm ở $STATE/ids/<tên> (bước sau đọc từ đó). Một bước
# chỉ được coi là DONE khi run.json của nó có status succeeded (lần trước một stage `fail` bị coi
# là xong). Bước cần dữ liệu chưa có (cảnh Waymo, checkpoint) ghi FAIL kèm lý do rồi đi tiếp.
#
# Thứ tự: Q1 NuRec KITTI (R0 R1 R2 B0 B1), Q2 Reality View + Fixer của R0, Q4 Waymo seed 1,
# Q5 fine-tune bằng ảnh Fixer, Q3 chấm chung (cần checkpoint, đẩy chậm từ máy K nên đặt sau),
# rồi Q7 (tuỳ chọn). Q6 (NuRec Waymo) chưa có hàm: chỉ làm tay nếu còn dư giờ và tiền.
set -uo pipefail

STATE="${OVERNIGHT_STATE:-/workspace/overnight}"
KITTI=kitti360_0003_long
WAYMO=waymo_segment-11839652018869852123_2565_000_2585_000_with_camera_labels
SPLIT_KITTI=every8_stereo_long
SPLIT_WAYMO=every8_5cams
mkdir -p "$STATE/ids" "$STATE/logs" logs
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh" 2> /dev/null || true
conda activate drive2sim 2> /dev/null || true
export D2S_WORKDIR="$PWD"

now() { date +%H:%M:%S; }
note() { echo "$(now) $*" | tee -a "$STATE/progress.log"; }
mark_done() { echo "$(now)" > "$STATE/STEP_$1_DONE"; note "STEP_$1_DONE"; }
mark_fail() { echo "$(now) $2" > "$STATE/STEP_$1_FAIL"; note "STEP_$1_FAIL: $2"; }
is_done() { [ -f "$STATE/STEP_$1_DONE" ]; }
run_id_of() { cat "$STATE/ids/$1" 2> /dev/null; }

# Tên run_id (YYYYMMDD-HHMMSS-<approach>-<4 hex>) lấy từ JSON stdout của d2s --json.
json_field() { python -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$@"; }

d2s_run() {  # d2s_run <bước> <approach> <đối số của d2s run start...>
  local step="$1"; shift
  is_done "$step" && { note "bỏ qua $step (đã xong)"; return 0; }
  rm -f "$STATE/STEP_${step}_FAIL"
  note "bắt đầu $step: d2s run start $*"
  d2s run start "$@" --json > "$STATE/logs/$step.json" 2> "$STATE/logs/$step.log"
  local code=$?
  local rid status
  rid="$(json_field "$STATE/logs/$step.json" run_id 2> /dev/null || true)"
  [ -n "$rid" ] && echo "$rid" > "$STATE/ids/$step"
  status="$(json_field "$STATE/logs/$step.json" status 2> /dev/null || echo unknown)"
  if [ "$code" = 0 ] && [ "$status" = succeeded ]; then mark_done "$step"; else
    mark_fail "$step" "mã thoát $code, status $status, run ${rid:-?} (log: $STATE/logs/$step.log)"
    return 1
  fi
}

d2s_export_video() {  # d2s_export_video <bước> <bước của run nguồn> <đối số của d2s export video...>
  local step="$1" source_step="$2"; shift 2
  is_done "$step" && { note "bỏ qua $step (đã xong)"; return 0; }
  local rid
  rid="$(run_id_of "$source_step")"
  [ -n "$rid" ] && is_done "$source_step" || { mark_fail "$step" "run nguồn $source_step chưa xong"; return 1; }
  note "bắt đầu $step: d2s export video $rid $*"
  if d2s export video "$rid" "$@" > "$STATE/logs/$step.log" 2>&1; then mark_done "$step"; else
    mark_fail "$step" "export video lỗi (log: $STATE/logs/$step.log)"
    return 1
  fi
}

# ---------------------------------------------------------------------------------- Q1
NUREC_COMMON=(--scene "$KITTI" --split "$SPLIT_KITTI" --set model=pa-front --set n_gaussians=2000000
  --set refine_iters=30000)

q1_r0() { d2s_run q1_r0 nurec "${NUREC_COMMON[@]}" --set rectify_front=true; }
q1_r1() { d2s_run q1_r1 nurec "${NUREC_COMMON[@]}" --set rectify_front=true; }
q1_r2() { d2s_run q1_r2 nurec "${NUREC_COMMON[@]}" --set rectify_front=true; }
# Từ train.nurec 0.5.0 rectify_front mặc định True; 92e8 chạy khi mặc định còn False, nên B đặt tắt rõ.
q1_b0() { d2s_run q1_b0 nurec "${NUREC_COMMON[@]}" --set rectify_front=false; }
q1_b1() { d2s_run q1_b1 nurec "${NUREC_COMMON[@]}" --set rectify_front=false; }

# ---------------------------------------------------------------------------------- Q2
# Reality View của R0 (rig mặc định, rig chưa thấy), Fixer mode full, giữ khung để đo.
# Mỗi lần `d2s export video` ghi đè thư mục render.nurec_video của run (chase_def mất khi xuất
# chase_unseen) và thừa hưởng tham số của lần xuất trước (xuất def sau unseen vẫn dùng rig unseen,
# nên def đặt rõ distance_m, elevation_deg, shift_right_m về mặc định), nên sau mỗi lần xuất chép thư mục rig sang $STATE/q2/<hậu tố>_<rig>.
q2_keep() {  # q2_keep <bước nguồn> <hậu tố> <rig>
  local rid
  rid="$(run_id_of "$1")"
  mkdir -p "$STATE/q2"
  cp -r runs/*/nurec/"$rid"/d2s/stages/render.nurec_video/chase_"$3" "$STATE/q2/${2}_$3"
}
q2_chase() {  # q2_chase <bước nguồn> <hậu tố>
  local src="$1" tag="$2"
  d2s_export_video "q2_${tag}_def" "$src" --set preset=chase --set name=chase_def \
    --set 'frames=[0,463]' --set fixer=true --set keep_frames=true \
    --set distance_m=null --set elevation_deg=null --set shift_right_m=0 && q2_keep "$src" "$tag" def
  d2s_export_video "q2_${tag}_unseen" "$src" --set preset=chase --set name=chase_unseen \
    --set 'frames=[0,463]' --set fixer=true --set keep_frames=true \
    --set distance_m=12 --set elevation_deg=24 --set shift_right_m=1.5 && q2_keep "$src" "$tag" unseen
}
q2_metrics() {  # q2_metrics <bước nguồn> <hậu tố>
  local tag="$2" dir
  for rig in def unseen; do
    dir="$STATE/q2/${tag}_$rig/fixer_frames"
    [ -d "$dir" ] || { note "không thấy fixer_frames của $tag $rig"; continue; }
    python -m drive2sim.scripts.novel_metrics "$dir" --out "$STATE/novel_metrics_${tag}_$rig.json" \
      > "$STATE/logs/novel_metrics_${tag}_$rig.log" 2>&1 || note "novel_metrics $tag $rig lỗi"
  done
}
q2() { q2_chase q1_r0 r0; q2_metrics q1_r0 r0; }
q2_b0() { q2_chase q1_b0 b0; q2_metrics q1_b0 b0; }

# ---------------------------------------------------------------------------------- Q4
has_waymo() { [ -f "data/$WAYMO/manifest.yaml" ] && [ -f "data/$WAYMO/splits/$SPLIT_WAYMO.json" ]; }
need_waymo() {
  has_waymo && return 0
  mark_fail "$1" "chưa có cảnh Waymo 83 trên máy (cần gcloud đăng nhập để tải; xem log)"
  return 1
}
q4_omnire() { need_waymo q4_omnire && d2s_run q4_omnire omnire --scene "$WAYMO" --split "$SPLIT_WAYMO" \
  --set fastgs=true --set smpl=none --set train.drivestudio.seed=1; }
q4_pvg() { need_waymo q4_pvg && d2s_run q4_pvg pvg --scene "$WAYMO" --split "$SPLIT_WAYMO" \
  --set train.drivestudio.seed=1; }
q4_pvg_nolidar() { need_waymo q4_pvg_nolidar && d2s_run q4_pvg_nolidar pvg --scene "$WAYMO" \
  --split "$SPLIT_WAYMO" --set train.drivestudio.lidar=false --set train.drivestudio.seed=1; }

# ---------------------------------------------------------------------------------- Q5
q5() {
  local step=q5_finetune rid train out
  is_done "$step" && return 0
  rid="$(run_id_of q4_omnire)"
  { is_done q4_omnire && [ -n "$rid" ]; } || { mark_fail "$step" "q4_omnire chưa xong, không có checkpoint"; return 1; }
  train="$(ls -d runs/*/omnire/"$rid"/d2s/stages/train.drivestudio | head -1)"
  out="$STATE/q5"
  note "bắt đầu $step từ $train"
  {
    python -m drive2sim.scripts.pseudoview_finetune prep --run "$train" --out "$out" &&
      python -m drive2sim.scripts.pseudoview_finetune fixer --out "$out" &&
      python -m drive2sim.scripts.pseudoview_finetune finetune --run "$train" --out "$out" \
        --variants control,fixer --steps 4000
  } > "$STATE/logs/$step.log" 2>&1 && mark_done "$step" || mark_fail "$step" "xem $STATE/logs/$step.log"
}

# ---------------------------------------------------------------------------------- Q3
# Cần checkpoint F1 và c1–c3 (đẩy chậm từ máy K, mỗi run xong ghi cờ $STATE/CKPT_<4 hex>).
q3() {
  local step=q3_export out="$STATE/q3" ckpt
  is_done "$step" && return 0
  for ckpt in aed6 3e21 8229 038c; do
    [ -f "$STATE/CKPT_$ckpt" ] || { mark_fail "$step" "checkpoint $ckpt chưa lên máy"; return 1; }
  done
  note "bắt đầu $step"
  # Đoạn khung mỗi chunk sở hữu: engine.chunked.owner_ranges (cắt giữa đoạn chồng).
  local owned
  owned="$(python -c "from drive2sim.engine.chunked import owner_ranges; \
print(*(f'{a} {b}' for a, b in owner_ranges([(0, 175), (144, 319), (288, 463)])), sep=';')")"
  IFS=';' read -r own1 own2 own3 <<< "$owned"
  {
    python -m drive2sim.scripts.export_test_frames --run-id 20261204-110055-omnire-aed6 \
      --out "$out/f1" --gt &&
    python -m drive2sim.scripts.export_test_frames --run-id 20261204-054607-omnire-3e21 \
      --out "$out/c3" --owned $own1 &&
    python -m drive2sim.scripts.export_test_frames --run-id 20261204-062956-omnire-8229 \
      --out "$out/c3" --owned $own2 &&
    python -m drive2sim.scripts.export_test_frames --run-id 20261204-043430-omnire-038c \
      --out "$out/c3" --owned $own3 &&
    python -m drive2sim.scripts.compare_long --scene "$KITTI" --split "$SPLIT_KITTI" \
      --model "F1=$out/f1" --model "C3=$out/c3" --gt-dir "$out/f1/gt" \
      --sky-masks "$out/f1/sky" --box-masks "$out/f1/dynamic" --out "$out/compare_long.json"
  } > "$STATE/logs/$step.log" 2>&1 && mark_done "$step" || mark_fail "$step" "xem $STATE/logs/$step.log"
}

# ---------------------------------------------------------------------------------- Q7
q7() {
  local step=q7_f1_864
  is_done "$step" && return 0
  [ -f "$STATE/CKPT_aed6" ] || { mark_fail "$step" "checkpoint F1 (aed6) chưa lên máy"; return 1; }
  local f1="${F1_RUN:-20261204-110055-omnire-aed6}"
  for rig in def unseen; do
    local extra=()
    [ "$rig" = unseen ] && extra=(--chase-distance 12 --chase-elevation 24 --chase-shift-right 1.5)
    d2s render novel "$f1" --preset chase --fixer --keep-frames --frames 0,863 --name "f1_864_$rig" \
      "${extra[@]}" >> "$STATE/logs/$step.log" 2>&1 || { mark_fail "$step" "render $rig lỗi"; return 1; }
  done
  mark_done "$step"
}

ORDER=(q1_r0 q2 q1_r1 q1_r2 q1_b0 q1_b1 q4_omnire q5 q4_pvg q4_pvg_nolidar q3 q7 q2_b0)
if [ $# -gt 0 ]; then ORDER=("$@"); fi
for step in "${ORDER[@]}"; do
  note "== $step"
  "$step" || true
done
note "QUEUE_FINISHED"
