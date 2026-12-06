#!/bin/bash
# Chấm toàn ảnh (plan mode, như eval.standard) cho mọi run Waymo; có và không ghép trời.
cd /workspace/d2s
EC=/opt/conda/envs/drive2sim/bin/python
for d in /workspace/waymo_exp/*-[0-9]*00; do
  [ -f $d/done ] || continue
  PLY=$(awk '{print $2}' $d/files.txt)
  $EC - <<PY
import json, numpy as np
z = np.load("$d/views.npz", allow_pickle=True)
views = {}
for c, f in zip(z["camera"], z["frame"]):
    views.setdefault(str(c), {})[str(int(f))] = f"{int(f):06d}"
json.dump({"views": views, "masks_dir": None, "protocol_version": "waymo-fullimage-1"}, open("$d/plan.json", "w"))
PY
  $EC -u drive2sim/external/nurec/tools/ncore_eval_render.py $PLY $d/views.npz --out $d/full_nosky --views-json $d/plan.json > $d/full_nosky.log 2>&1
  $EC -u drive2sim/external/nurec/tools/ncore_eval_render.py $PLY $d/views.npz --out $d/full_sky --views-json $d/plan.json --sky-views $d/sky_views.npz > $d/full_sky.log 2>&1
done
echo FAIR_DONE
