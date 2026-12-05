#!/usr/bin/env bash
# Cài worker G3 riêng; cần CUDA toolkit 11.8 và Python 3.9, không sửa môi trường chính.
set -euo pipefail
worker_dir="${D2S_AUTOLABEL_DIR:-$HOME/.cache/drive2sim/autolabel}"
worker_python="${D2S_AUTOLABEL_PYTHON:-$worker_dir/.venv/bin/python}"
openpcdet_dir="${D2S_OPENPCDET_DIR:-$worker_dir/OpenPCDet}"
if [[ ! -x "$worker_python" ]]; then
  python3.9 -m venv "$worker_dir/.venv"
fi
"$worker_python" -m pip install 'pip<25' wheel setuptools 'numpy<2' pyyaml pydantic easydict \
  scikit-image tqdm tensorboardX SharedArray nuscenes-devkit spconv-cu118 filterpy shapely numba
"$worker_python" -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
if [[ ! -d "$openpcdet_dir/.git" ]]; then
  git clone https://github.com/open-mmlab/OpenPCDet.git "$openpcdet_dir"
  git -C "$openpcdet_dir" checkout 233f849829b6ac19afb8af8837a0246890908755
fi
# Chỉ build mã đã chọn ở trên; không checkout đè thay đổi của bản cài có sẵn.
"$worker_python" -m pip install --no-build-isolation --no-deps "$openpcdet_dir"
simpletrack_dir="${D2S_SIMPLETRACK_DIR:-$worker_dir/SimpleTrack}"
if [[ ! -d "$simpletrack_dir/.git" ]]; then
  git clone https://github.com/tusen-ai/SimpleTrack.git "$simpletrack_dir"
  git -C "$simpletrack_dir" checkout 05c96bb7ed98fc179856f327544612a66c839b5e
fi
mkdir -p "$worker_dir/checkpoints"
cat <<MESSAGE
Worker Python: $worker_python
OpenPCDet: $openpcdet_dir
Đặt checkpoint nuScenes CenterPoint cbgs_voxel0075_centerpoint_nds_6648.pth vào:
$worker_dir/checkpoints/
Nguồn model zoo: https://github.com/open-mmlab/OpenPCDet/blob/master/docs/MODEL_ZOO.md
Đặt D2S_OPENPCDET_DIR=$openpcdet_dir khi chạy Studio hoặc d2s scene prepare.
Bản cài và suy luận GPU chưa được kiểm chứng bởi test CPU của drive2sim.
MESSAGE
