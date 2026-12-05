#!/usr/bin/env bash
# Dựng lại trên máy này ba cảnh của benchmark tuần 05 mà máy vast (đã trả) từng giữ trong data/:
#   kitti360_0003_long                       KITTI-360 0003 từ khung gốc 167 (864 khung): A3, B2, #15, #16
#   waymo_segment-11839652018869852123_...   W1 (chỉ số 83 trong waymo_train_list.txt)
#   waymo_segment-10455472356147194054_...   W1 cũ (chỉ số 23), cho bốn run tham khảo
# rồi tạo lại đúng các split mà run trong benchmarks/week05.yaml đã dùng.
#
# Chạy ở gốc repo, env drive2sim đã bật (có lệnh d2s):
#   bash envs/fetch_week05_scenes.sh kitti    # ingest trên Kaggle (CPU), kéo file nhỏ của cảnh về; cần token Kaggle
#   bash envs/fetch_week05_scenes.sh waymo    # tải tfrecord bằng gsutil, ingest trên máy này (venv TF 2.11)
#   bash envs/fetch_week05_scenes.sh splits   # tạo split của cả ba cảnh
#   bash envs/fetch_week05_scenes.sh check    # d2s benchmark week05 không cờ --allow-missing
#   bash envs/fetch_week05_scenes.sh all      # cả bốn bước
#
# Waymo: tài khoản Google đã chấp nhận license Waymo Open Dataset, đã chạy `gcloud auth login`.
# Dữ liệu Waymo chỉ nằm trên máy này (tfrecord ở D2S_RAW_DIR, cảnh ở data/), không đưa lên Kaggle.
# Mỗi bước bỏ qua phần đã có, chạy lại được.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export D2S_WORKDIR="${D2S_WORKDIR:-$REPO}"
RAW="${D2S_RAW_DIR:-$HOME/d2s_raw}"
WAYMO_VENV="${WAYMO_VENV:-$REPO/.venv-waymo}"
KITTI_SOURCE="${KITTI_SOURCE:-kascnte/d2s-raw-kitti360-0003}"
SEQUENCE="2013_05_28_drive_0003_sync"
LONG_SCENE="kitti360_0003_long"
W1_INDEX=83
W1_OLD_INDEX=23
STRATEGY="every_nth_frame:8"
WAYMO_CAMERAS="FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT"

step="${1:-}"
fail() { echo "${step^^}_FAILED: $*" >&2; exit 1; }
has_scene() { [ -f "$D2S_WORKDIR/data/$1/manifest.yaml" ]; }
has_split() { [ -f "$D2S_WORKDIR/data/$1/splits/$2.json" ]; }
segment() { sed -n "$(( $1 + 1 ))p" drive2sim/assets/scene_lists/waymo_train_list.txt | tr -d '[:space:]'; }

kitti() {
  command -v d2s > /dev/null || fail "không thấy lệnh d2s: bật env drive2sim trước"
  if ! has_scene "$LONG_SCENE"; then
    # Cùng lệnh đã tạo cảnh này cho tuần 04 (setup_benchmark_week04.LONG_SCENE_INGEST)
    d2s kaggle ingest "$KITTI_SOURCE" --sequence "$SEQUENCE" --start-frame 167 --scene "$LONG_SCENE"
  fi
  local n
  n="$(wc -l < "$D2S_WORKDIR/data/$LONG_SCENE/frame_ids.txt")"
  [ "$n" = 864 ] || fail "$LONG_SCENE có $n khung, run tuần 04 dùng 864: cảnh khác, đừng dùng"
  echo "KITTI_DONE: $LONG_SCENE 864 khung"
}

waymo_venv() {
  [ -x "$WAYMO_VENV/bin/d2s" ] && return 0
  command -v uv > /dev/null || fail "cần uv (https://docs.astral.sh/uv/)"
  # Như envs/week04_remote.sh extras: Python 3.10, TF 2.11 + waymo-open-dataset tách khỏi env chính
  uv venv --quiet --clear --seed --python 3.10 "$WAYMO_VENV"
  uv pip install --quiet --python "$WAYMO_VENV/bin/python" \
    --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    -e . "torch==2.4.1" "waymo-open-dataset-tf-2-11-0==1.6.0" \
    "opencv-python-headless==4.11.0.86" "pyquaternion==0.9.9" "matplotlib<3.9" tqdm pillow omegaconf
  "$WAYMO_VENV/bin/python" -c "import tensorflow, waymo_open_dataset; print('waymo venv ok, tf', tensorflow.__version__)"
}

waymo() {
  command -v gsutil > /dev/null || fail "cần gsutil (Google Cloud SDK) và gcloud auth login"
  gcloud auth list --filter=status:ACTIVE --format='value(account)' | grep -q . ||
    fail "gcloud chưa đăng nhập: gcloud auth login (tài khoản đã đăng ký Waymo Open Dataset)"
  waymo_venv
  local dest="$RAW/waymo" index seg
  mkdir -p "$dest"
  for index in "$W1_INDEX" "$W1_OLD_INDEX"; do
    seg="$(segment "$index")"
    if has_scene "waymo_$seg"; then
      echo "đã có waymo_$seg"
      d2s scene validate "waymo_$seg" || echo "CẢNH BÁO: waymo_$seg còn lỗi kiểm tra"
      continue
    fi
    if [ ! -f "$dest/$seg.tfrecord" ]; then
      "$WAYMO_VENV/bin/python" -m drive2sim.recon.preprocess.waymo.download --scene_ids "$index" --target_dir "$dest"
    fi
    [ -f "$dest/$seg.tfrecord" ] || fail "không thấy $dest/$seg.tfrecord sau khi tải"
    # d2s của venv Waymo: ingest gọi script tiền xử lý bằng chính Python đó (cần tensorflow)
    # Thoát khác 0 khi báo cáo kiểm tra có lỗi; cảnh vẫn được ghi, nên đi tiếp segment sau
    "$WAYMO_VENV/bin/d2s" scene ingest "$dest" --sequence "$seg" --workdir "$D2S_WORKDIR" ||
      echo "CẢNH BÁO: ingest waymo_$seg báo lỗi kiểm tra, xem data/waymo_$seg/reports/validation.json"
    has_scene "waymo_$seg" || fail "ingest waymo_$seg không ghi được manifest.yaml"
    # Kiểm lại và ghi đè reports/validation.json (cảnh đã ingest trước khi sửa validate.py)
    d2s scene validate "waymo_$seg" || echo "CẢNH BÁO: waymo_$seg còn lỗi kiểm tra"
  done
  echo "WAYMO_DONE (tfrecord ở $dest; xoá được khi không cần ingest lại)"
}

splits() {
  local w1 w1_old status=0
  w1="waymo_$(segment "$W1_INDEX")"
  w1_old="waymo_$(segment "$W1_OLD_INDEX")"
  # Split hiện tại của ma trận tuần 04: W1 every8_5cams (cả cảnh), A3, B2, #15, #16.
  # Thoát khác 0 khi có cảnh của ma trận chưa ingest; các split còn lại vẫn được tạo.
  D2S_W1_INDEX="$W1_INDEX" python -m drive2sim.scripts.setup_benchmark_week04 splits || status=1
  # Hai split đã bỏ khỏi setup_benchmark_week04 nhưng run trong week05.yaml còn dùng
  # (định nghĩa cũ ở 41ea2cd8^:drive2sim/scripts/setup_benchmark_week04.py):
  if has_scene "$w1_old" && ! has_split "$w1_old" every8_5cams; then
    # W1 cũ, đợt 1, 2: khung 0–149
    d2s split create "$w1_old" --strategy "$STRATEGY" --cameras "$WAYMO_CAMERAS" \
      --frame-range 0,149 --split every8_5cams || status=1
  fi
  if has_scene "$LONG_SCENE" && ! has_split "$LONG_SCENE" every8_pinhole2; then
    # #8 MCGS-SLAM cũ (3902): hai camera pinhole, không có camera chỉ test
    d2s split create "$LONG_SCENE" --strategy "$STRATEGY" --cameras image_00,image_01 \
      --split every8_pinhole2 || status=1
  fi
  for pair in "$w1:every8_5cams" "$w1_old:every8_5cams" "$LONG_SCENE:every8_stereo_a3" \
      "$LONG_SCENE:every8_stereo_long" "$LONG_SCENE:every8_stereo_t320" \
      "$LONG_SCENE:every8_stereo_t320_c1" "$LONG_SCENE:every8_stereo_t320_c2" \
      "$LONG_SCENE:every8_pinhole2"; do
    has_split "${pair%%:*}" "${pair##*:}" && echo "có   $pair" || { echo "THIẾU $pair"; status=1; }
  done
  [ "$status" = 0 ] && echo SPLITS_DONE || fail "còn split thiếu (xem trên)"
}

check() {
  # Không --allow-missing: lỗi ngay nếu còn thiếu cảnh, split hay run. So với benchmarks/week05.txt
  # (bản --allow-missing): PSNR tổng và người thắng phải trùng; cột pinhole của KITTI-360 dài trở
  # lại như tuần 04 (67b7: 27.45); mục chunked #16 có số.
  d2s benchmark week05 --out benchmarks/week05.json | tee benchmarks/week05.txt
  echo CHECK_DONE
}

case "$step" in
  kitti) kitti ;;
  waymo) waymo ;;
  splits) splits ;;
  check) check ;;
  all) kitti; waymo; splits; check ;;
  *) sed -n 2,19p "${BASH_SOURCE[0]}"; exit 2 ;;
esac
