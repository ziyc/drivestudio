#!/usr/bin/env bash
# Chuẩn bị máy thuê cho envs/overnight_queue.sh, chạy nền trên máy thuê ngay sau envs/vast.sh setup:
#   nohup bash envs/overnight_prepare.sh > logs/prepare.log 2>&1 &
#
# Đường upload từ máy K chỉ ~50 KB/s nên không đẩy được cảnh (KITTI cần raw 8 GB, Waymo 2 GB) và
# envs/vast.sh push-scene: máy thuê tự tải. Bước KITTI dùng token Kaggle đã chép bằng
# `envs/week04_vast.sh creds`; bước Waymo cần gcloud đã đăng nhập (`envs/week04_vast.sh waymo-auth`),
# nếu chưa thì bỏ qua và để queue ghi FAIL cho các khối Waymo.
# Ghi mốc vào /workspace/overnight: PREP_KITTI_DONE, PREP_FIXER_DONE, PREP_WAYMO_DONE hoặc *_FAIL.
set -uo pipefail
STATE=/workspace/overnight
mkdir -p "$STATE" logs
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh" 2> /dev/null || true
conda activate drive2sim 2> /dev/null || true
export PATH="$HOME/.local/bin:/opt/google-cloud-sdk/bin:$PATH"

until grep -q SETUP_DONE setup.log 2> /dev/null; do sleep 30; done
echo "$(date +%T) SETUP_DONE thấy"

make_splits() {  # split của benchmark tuần 04 và chunk c3 (bước finish của week04_remote.sh)
  python -m drive2sim.scripts.setup_benchmark_week04 splits >> logs/data-splits.log 2>&1
  python -m drive2sim.scripts.setup_long_fullopt splits >> logs/data-splits.log 2>&1
}

if bash envs/week04_remote.sh kitti > logs/data-kitti.log 2>&1 && make_splits; then
  date +%T > "$STATE/PREP_KITTI_DONE"
else
  date +%T > "$STATE/PREP_KITTI_FAIL"
fi
if bash envs/install_fixer.sh > logs/fixer.log 2>&1; then
  date +%T > "$STATE/PREP_FIXER_DONE"
else
  date +%T > "$STATE/PREP_FIXER_FAIL"
fi
# Waymo 83 (chỉ khi gcloud đã đăng nhập): đợi venv Waymo của bước extras rồi tải và ingest.
if gcloud auth list --filter=status:ACTIVE --format='value(account)' 2> /dev/null | grep -q .; then
  until grep -q EXTRAS_DONE logs/setup-extras.log 2> /dev/null; do sleep 30; done
  if W1_CANDIDATES=83 D2S_W1_INDEX=83 bash envs/week04_remote.sh waymo > logs/data-waymo.log 2>&1 \
    && make_splits; then
    date +%T > "$STATE/PREP_WAYMO_DONE"
  else
    date +%T > "$STATE/PREP_WAYMO_FAIL"
  fi
else
  echo "gcloud chưa đăng nhập: bỏ qua Waymo" | tee "$STATE/PREP_WAYMO_SKIPPED"
fi
echo PREPARE_FINISHED
