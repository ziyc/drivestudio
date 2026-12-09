# gsrepair

Iterative 3D Gaussian Splatting novel-view repair for DriveStudio / Street Gaussians, combining a LiDAR-conditioned finetuned **Difix** teacher (`models/difix`) with a gradient-guided 3D **ENet** enhancer (`models/enet`).

DriveStudio is imported read-only (`DRIVESTUDIO_ROOT`, default `~/projects/drivestudio`).

## Layout

```text
gsrepair/
├── models/
│   ├── difix/          # Finetuned multi-view Difix (model, UNet, pair export, train, infer)
│   └── enet/           # 3D Gaussian enhancer (plain + sparse SpUNet, rollout, prep, train, eval, infer)
├── weights/
│   ├── manifest.json   # SHA-256 hashes, step tags, and sizes of saved checkpoints
│   ├── difix/          # model.pt (3.3 GB, hosted on Hugging Face) + run.json
│   └── enet/           # Unpacked single-arm .pt weights (sB_12.pt, sB_3.pt, sI_12.pt, ...)
└── results/
    ├── protocol.json   # Frozen 48-scene split (34 train / 6 val / 8 sealed test)
    ├── difix_val.json  # Difix validation curve
    ├── enet_val.json   # Val (258, 724, 775) PSNR / LPIPS / FID / KID summary
    ├── previews/       # Val 258 side-by-side preview sheet & video metrics
    └── videos/         # Stage-22 side-by-side MP4s + PNG previews (hosted on Hugging Face)
```

## Setup

Two Python environments are used:
- **ENet / DriveStudio:** `~/miniforge3/envs/drivestudio/bin/python` (PyTorch + DriveStudio + `spconv` via `SPCONV_SITE`)
- **Difix:** `~/aris_experiments/.venv_difix/bin/python` (`diffusers==0.25.1`, `peft==0.9.0`)

Optional environment overrides (defaults match the lab server layout):

```bash
export DRIVESTUDIO_ROOT=~/projects/drivestudio
export GSREPAIR_DATA=~/aris_experiments/gsrepair
export DIFIX3D_ROOT=~/aris_experiments/Difix3D
export SPCONV_SITE=~/aris_experiments/.venv_sp/lib/python3.9/site-packages
export HF_HOME=~/aris_experiments/hf_cache
export HF_HUB_OFFLINE=1
```

> **Note on weights:** Checkpoint `.pt` files are gitignored because `weights/difix/model.pt` is `3.3 GB` (above GitHub's 100 MB limit; checkpoints and rendered videos are hosted on Hugging Face, see [Artifacts](#artifacts-hugging-face)). See `weights/manifest.json` for exact hashes and training steps (currently **step 2,000** for all sparse ENet arms `s*`, **step 990–1,080** for plain arms `p*`, and **step 3,000** for Difix). When the remaining plain-arm step-2,000 checkpoints finish, drop them into `weights/enet/<arm>.pt` with no code changes.

---

## Artifacts (Hugging Face)

`weights/` and `results/videos/` are kept out of git (3.3 GB checkpoint + 1.2 GB of rendered videos) and live in the private dataset [`MacDonalds123/gsrepair-artifacts`](https://huggingface.co/datasets/MacDonalds123/gsrepair-artifacts):

| Path in the dataset | Contents |
| --- | --- |
| `weights/difix/model.pt` | DifixFT teacher @ step 3,000 (3.3 GB) |
| `weights/enet/*.pt` | Unpacked single-arm ENet checkpoints |
| `weights/manifest.json` | SHA-256, step tags and sizes for every checkpoint |
| `results/videos/stage22_step2000/` | Side-by-side MP4s, preview PNGs and per-video JSON |

```bash
hf download MacDonalds123/gsrepair-artifacts --repo-type dataset --local-dir .
```

The dataset is private, so the account needs access first. `--local-dir .` restores the `weights/` and `results/videos/` paths the scripts above expect.

---

## Inference (Using Saved Weights)

### 1. Repair a 3D scene with ENet (+ optional side-by-side video)

Runs the full-fix protocol (clean EnvLight sky + unified `Background` & `RigidNodes` edits) on any prepared scene:

```bash
# Score clean_base vs edited scene (example: Val 258 with sB_12 @ step 2000)
~/miniforge3/envs/drivestudio/bin/python models/enet/infer.py \
  --weights weights/enet/sB_12.pt \
  --scene 258

# Also render 100-frame (10 fps) side-by-side MP4 videos at -3 m, +3 m, and 0 m
~/miniforge3/envs/drivestudio/bin/python models/enet/infer.py \
  --weights weights/enet/sB_12.pt \
  --scene 258 \
  --video --shifts=-3.0,3.0,0.0 \
  --save-delta \
  --out results/infer
```

Switch arms by changing `--weights` (e.g. `weights/enet/sB_3.pt`, `weights/enet/sI_12.pt`, `weights/enet/pB_12.pt`); the arm ID is inferred from the filename or passed via `--arm`.

### 2. Repair a single shifted view with finetuned Difix

```bash
~/aris_experiments/.venv_difix/bin/python models/difix/infer.py \
  --weights weights/difix/model.pt \
  --views 4 \
  --render path/to/render.png \
  --ref path/to/front_ref.png \
  --lidar path/to/lidar.png \
  --depth path/to/depth.png \
  --out fixed.png
```

---

## Training Pipeline

### Stage A — Finetune Difix (4-view: render + ref + LiDAR RGB + LiDAR depth)

```bash
# 1. Export LiDAR RGB + depth conditioning views (CPU)
python models/difix/export.py --tag v2_src0_ds2_f0-100

# 2. Train DifixFT (3,000 steps, mixed side + front pairs)
~/aris_experiments/.venv_difix/bin/python models/difix/train.py \
  --views 4 --steps 3000 --accum 4 --lr 5e-6 --warmup 500 \
  --gram_after 1000000 --save_at 2000 \
  --data data/pairs.json --front data/front_pairs.json \
  --out runs/difix_lidar
```

### Stage B — Prepare Scenes & Train ENet

```bash
# 1. Prepare one scene's shifted renders, Difix targets, and 5-window feature caches
~/miniforge3/envs/drivestudio/bin/python models/enet/prep.py prep <scene>
~/aris_experiments/.venv_difix/bin/python models/enet/prep.py fix <scene>
~/miniforge3/envs/drivestudio/bin/python models/enet/prep.py feat <scene>
~/miniforge3/envs/drivestudio/bin/python models/enet/prep.py verify <scene>

# 2. Train ENet arm(s) (arch: p=plain, s=sparse; mode: A/I/C/B; depth: 1/3/12)
~/miniforge3/envs/drivestudio/bin/python models/enet/train.py \
  --arch s --modes C,B --depths 1,3,12 --tag s_CB
```

### Stage C — Locked Full Evaluation (once step 2,000 finishes)

```bash
~/miniforge3/envs/drivestudio/bin/python models/enet/eval.py lock
~/miniforge3/envs/drivestudio/bin/python models/enet/eval.py 258
~/miniforge3/envs/drivestudio/bin/python models/enet/eval.py summary val
```

---

## Current Validation Results (Val `258, 724, 775` @ Step 1,500)

From [`results/enet_val.json`](results/enet_val.json):

| Method | Held PSNR (dB) | Held LPIPS ↓ | Unseen ±3 m LPIPS ↓ | Held FID ↓ | Dense ±3 m FID ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `clean_base` | 29.44 | 0.1793 | 0.2506 | 21.47 | 58.21 |
| `sB_1` (1-edit) | 29.43 | 0.1752 | 0.2326 | 20.13 | 52.19 |
| `sB_3` (3-edit) | **29.47** | **0.1722** | **0.2271** | **19.87** | 51.99 |
| `sI_12` (12-edit, +VGG) | 29.38 | 0.1723 | 0.2272 | 21.06 | **50.67** |
| `sB_12` (12-edit, +VGG+Cam) | 29.30 | 0.1742 | 0.2292 | 21.35 | 51.40 |
| *Run-2 Difix Teacher (2D)* | — | — | 0.0000 | — | *45.32* |
