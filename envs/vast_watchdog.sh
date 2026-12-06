#!/usr/bin/env bash
# Canh máy vast.ai đang thuê, chạy trên máy mình (không cần phiên Claude mở). Cứ INTERVAL giây:
#   - xong đợt (logs/week05.done trên máy thuê): kéo run về rồi DỪNG máy, thoát
#   - treo: không file nào trong runs/, cache/, logs/, data/, setup.log đổi trong STALL_MIN phút
#     và GPU dưới 5% (cả lúc đang cài đặt): DỪNG máy, thoát
#   - tiền: (giờ đã chạy x giá) vượt BUDGET_USD: DỪNG máy, thoát; vượt WARN_USD: ghi cảnh báo
#   - SSH hỏng 3 lần liền: ghi lại và thoát (không dừng máy: có thể chỉ mạng ở máy mình)
#
# "Dừng" là vastai stop instance: hết tính tiền GPU, đĩa và dữ liệu còn nguyên (chỉ tính tiền
# lưu trữ, vài cent/ngày); bật lại bằng vastai start instance <id>. Không bao giờ huỷ (destroy).
#
#   nohup bash envs/vast_watchdog.sh > logs/watchdog.log 2>&1 &
#   BUDGET_USD=4 WARN_USD=3 STALL_MIN=45 INTERVAL=600   # mặc định
#
# Đọc VAST_INSTANCE_ID, VAST_HOST, VAST_PORT ở .vast.env (envs/week04_vast.sh rent ghi).
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$REPO/.vast.env"
: "${VAST_INSTANCE_ID:?thiếu VAST_INSTANCE_ID trong .vast.env}"
BUDGET_USD="${BUDGET_USD:-4}"
WARN_USD="${WARN_USD:-3}"
STALL_MIN="${STALL_MIN:-45}"
INTERVAL="${INTERVAL:-600}"
STATE="$REPO/logs/watchdog.state"   # một dòng tóm tắt mới nhất, để đọc nhanh
mkdir -p "$REPO/logs"

log() { echo "[$(date '+%m-%d %H:%M')] $*"; echo "[$(date '+%m-%d %H:%M')] $*" > "$STATE"; }
remote() { bash "$REPO/envs/vast.sh" exec "$1" 2> /dev/null; }

spent() {  # tiền đã tốn: (bây giờ - lúc bắt đầu) x giá/giờ, theo vastai
  # Không có start_date thì lấy lúc thuê (lúc rent ghi .vast.env); không có giá thì báo lỗi (?)
  vastai show instance "$VAST_INSTANCE_ID" --raw 2> /dev/null | RENTED="$(stat -c %Y "$REPO/.vast.env")" python3 -c "
import json, os, sys, time
d = json.load(sys.stdin)
start = float(d.get('start_date') or os.environ['RENTED'])
print(round((time.time() - start) / 3600 * float(d['dph_total']), 2))"
}

stop_machine() {
  log "DỪNG máy $VAST_INSTANCE_ID: $1"
  vastai stop instance "$VAST_INSTANCE_ID" > /dev/null 2>&1 \
    && log "đã dừng máy ($1); dữ liệu còn, bật lại: vastai start instance $VAST_INSTANCE_ID" \
    || log "LỖI: không dừng được máy, dừng tay ở console.vast.ai ($1)"
}

ssh_fail=0
while true; do
  cost="$(spent || echo '?')"
  # một lần SSH: đã xong?, số phút từ lần cuối có file đổi trong runs/, % GPU
  probe="$(remote 'test -f logs/week05.done && echo DONE;
    n=$(find runs cache logs data setup.log -type f -mmin -'"$STALL_MIN"' 2>/dev/null | head -1 | wc -l); echo "FRESH=$n";
    echo "GPU=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)"')"
  if [ -z "$probe" ]; then
    ssh_fail=$((ssh_fail + 1))
    log "không SSH được ($ssh_fail/3), đã tốn ~$cost USD"
    if [ "$ssh_fail" -ge 3 ]; then log "thoát: SSH hỏng 3 lần liền, kiểm tay (máy chưa dừng)"; exit 2; fi
    sleep "$INTERVAL"; continue
  fi
  ssh_fail=0
  fresh="$(sed -n 's/^FRESH=//p' <<< "$probe")"
  gpu="$(sed -n 's/^GPU=//p' <<< "$probe")"
  log "đã tốn ~$cost USD; GPU ${gpu:-?}%; file đổi trong $STALL_MIN phút: ${fresh:-?}"
  if grep -q '^DONE' <<< "$probe"; then
    log "đợt chạy xong: kéo run về"
    bash "$REPO/envs/vast.sh" pull > "$REPO/logs/watchdog_pull.log" 2>&1 || log "pull lỗi, xem logs/watchdog_pull.log"
    stop_machine "xong đợt"; exit 0
  fi
  if [ "$cost" != '?' ] && python3 -c "import sys; sys.exit(0 if $cost >= $BUDGET_USD else 1)"; then
    stop_machine "chạm trần $BUDGET_USD USD"; exit 3
  fi
  if [ "$cost" != '?' ] && python3 -c "import sys; sys.exit(0 if $cost >= $WARN_USD else 1)"; then
    log "CẢNH BÁO: đã tốn ~$cost USD (trần $BUDGET_USD)"
  fi
  if [ "${fresh:-1}" = 0 ] && [ "${gpu:-100}" -lt 5 ] 2> /dev/null; then
    stop_machine "treo: không file nào đổi trong $STALL_MIN phút, GPU ${gpu}%"; exit 4
  fi
  sleep "$INTERVAL"
done
