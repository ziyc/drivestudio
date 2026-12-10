#!/bin/bash
# Usage: full.sh <mv3|mv5> <n_gaussians> <refine_iters>
# Full data: context và refine dùng mọi khung trừ khung cuối; khung cuối là test.
set -e
V=$1; NG=${2:-2000000}; IT=${3:-30000}
N=$HOME/.cache/drive2sim/instant-nurec; PY=$N/.venv/bin/python
D=/workspace/d2s; W=/workspace/waymo_exp; EC=/opt/conda/envs/drive2sim/bin/python
CLIP=$(ls /workspace/waymo_ncore/*/*.json)
OUT=$W/full-$V-$NG-r$IT
rm -rf $OUT; mkdir -p $OUT/raw
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True INSTANT_NUREC_FULL_PT=$N/checkpoints/pth/instant_nurec_pa_multiview_1.1.0.pth HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VIRTUAL_ENV=$N/.venv PATH=$N/.venv/bin:$PATH
CAMS=camera_front_50fov,camera_front_left_50fov,camera_front_right_50fov,camera_side_left_50fov,camera_side_right_50fov
cd $N
$PY -u $D/drive2sim/external/nurec/tools/nurec_predict.py --model pa-multiview --ncore-path $CLIP --output-dir $OUT/raw --merge --max-chunks 2 --n-gaussians $NG $(cat $W/ctx/cams_$V.txt) --context-frames $W/ctx/ctx_${V}_all.json > $OUT/predict.log 2>&1
PLY=$(ls $OUT/raw/*/ply/*/*_part*.ply | head -1); SKY=$(find $OUT/raw -name "*.sky.npz" | head -1)
echo "ply $PLY sky $SKY" > $OUT/files.txt
cd $D
# view train (mọi khung trừ khung cuối) và view test (khung cuối)
$PY -u drive2sim/external/nurec/tools/ncore_eval_export.py $CLIP --out $OUT/train_views.npz --frame-indices $(cat $W/ctx/train_frames_all.txt) --cameras $CAMS > $OUT/export_train.log 2>&1
$PY -u drive2sim/external/nurec/tools/ncore_eval_export.py $CLIP --out $OUT/views.npz --frame-indices $(cat $W/ctx/test_frames_all.txt) --cameras $CAMS > $OUT/export.log 2>&1
$PY -u drive2sim/external/nurec/tools/ncore_sky_views.py $OUT/views.npz $SKY --out $OUT/sky_views.npz > $OUT/sky.log 2>&1
$EC -u drive2sim/external/nurec/tools/ncore_refine.py $PLY $OUT/train_views.npz --out $OUT/refined.ply --iters $IT --strategy none --max-side 1408 > $OUT/refine.log 2>&1
$EC - <<PY
import json, numpy as np
z = np.load("$OUT/views.npz", allow_pickle=True)
views = {}
for c, f in zip(z["camera"], z["frame"]):
    views.setdefault(str(c), {})[str(int(f))] = f"{int(f):06d}"
json.dump({"views": views, "masks_dir": None, "protocol_version": "waymo-fullimage-1"}, open("$OUT/plan.json", "w"))
PY
for P in "raw:$PLY" "refined:$OUT/refined.ply"; do
  T=${P%%:*}; F=${P#*:}
  $EC -u drive2sim/external/nurec/tools/ncore_eval_render.py $F $OUT/views.npz --out $OUT/${T}_nosky --views-json $OUT/plan.json > $OUT/${T}_nosky.log 2>&1
  $EC -u drive2sim/external/nurec/tools/ncore_eval_render.py $F $OUT/views.npz --out $OUT/${T}_sky --views-json $OUT/plan.json --sky-views $OUT/sky_views.npz > $OUT/${T}_sky.log 2>&1
done
echo DONE > $OUT/done
