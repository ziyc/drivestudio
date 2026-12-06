#!/bin/bash
# Usage: run.sh <variant: front|mv3|mv5> <n_gaussians>
set -e
V=$1; NG=${2:-500000}
N=$HOME/.cache/drive2sim/instant-nurec
PY=$N/.venv/bin/python
D=/workspace/d2s
W=/workspace/waymo_exp
CLIP=$(ls /workspace/waymo_ncore/*/*.json)
case $V in front) M=pa-front; CK=pa_front;; *) M=pa-multiview; CK=pa_multiview;; esac
OUT=$W/$V-$NG
rm -rf $OUT; mkdir -p $OUT/raw
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True INSTANT_NUREC_FULL_PT=$N/checkpoints/pth/instant_nurec_${CK}_1.1.0.pth HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VIRTUAL_ENV=$N/.venv PATH=$N/.venv/bin:$PATH
NG_ARGS="--n-gaussians $NG"; [ "$NG" = 0 ] && NG_ARGS="--no-voxelize"
cd $N
$PY -u $D/drive2sim/external/nurec/tools/nurec_predict.py --model $M --ncore-path $CLIP --output-dir $OUT/raw --merge --max-chunks 2 $NG_ARGS $(cat $W/ctx/cams_$V.txt) --context-frames $W/ctx/ctx_$V.json > $OUT/predict.log 2>&1
PLY=$(ls $OUT/raw/*/ply/*/*_part*.ply 2>/dev/null | head -1)
[ -z "$PLY" ] && PLY=$(find $OUT/raw -name "*.ply" | head -1)
SKY=$(find $OUT/raw -name "*.sky.npz" | head -1)
echo "ply $PLY sky $SKY" > $OUT/files.txt
cd $D
EC=/opt/conda/envs/drive2sim/bin/python
CAMS=camera_front_50fov,camera_front_left_50fov,camera_front_right_50fov,camera_side_left_50fov,camera_side_right_50fov
$PY -u drive2sim/external/nurec/tools/ncore_eval_export.py $CLIP --out $OUT/views.npz --frame-indices $(cat $W/ctx/test_frames.txt) --cameras $CAMS > $OUT/export.log 2>&1
$PY -u drive2sim/external/nurec/tools/ncore_sky_views.py $OUT/views.npz $SKY --out $OUT/sky_views.npz > $OUT/sky.log 2>&1
$EC -u drive2sim/external/nurec/tools/ncore_eval_render.py $PLY $OUT/views.npz --out $OUT/nosky > $OUT/eval_nosky.log 2>&1
$EC -u drive2sim/external/nurec/tools/ncore_eval_render.py $PLY $OUT/views.npz --out $OUT/sky --sky-views $OUT/sky_views.npz > $OUT/eval_sky.log 2>&1
echo DONE > $OUT/done
