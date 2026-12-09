"""Standalone inference CLI for finetuned multi-view Difix (DifixFT).

Usage (.venv_difix):
  python models/difix/infer.py \
      --weights weights/difix/model.pt \
      --render path/to/render.png \
      --ref path/to/ref.png \
      --lidar path/to/lidar.png \
      --depth path/to/depth.png \
      --out fixed.png
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import difix as D  # noqa: E402


def default_weights() -> str:
    env = os.environ.get("DIFIX_WEIGHTS")
    if env:
        return os.path.expanduser(env)
    repo_w = HERE.parents[1] / "weights" / "difix" / "model.pt"
    if repo_w.exists():
        return str(repo_w)
    return os.path.expanduser("~/aris_experiments/difix_lidar/runs/lidar2d_ng_mix/model.pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=default_weights(), help="Path to finetuned Difix model.pt")
    ap.add_argument("--views", type=int, default=4, choices=(2, 3, 4))
    ap.add_argument("--render", required=True, help="Novel-view render PNG to repair")
    ap.add_argument("--ref", required=True, help="Reference recorded front photo PNG")
    ap.add_argument("--lidar", default="", help="LiDAR RGB condition PNG (required when --views >= 3)")
    ap.add_argument("--depth", default="", help="LiDAR depth condition PNG (required when --views == 4)")
    ap.add_argument("--out", required=True, help="Output PNG path")
    args = ap.parse_args()

    if args.views >= 3 and not args.lidar:
        raise ValueError("--lidar is required for --views >= 3")
    if args.views == 4 and not args.depth:
        raise ValueError("--depth is required for --views == 4")

    net = D.DifixFT(views=args.views).cuda().eval()
    net.load_saved(args.weights)

    item = dict(
        image=args.render,
        ref_image=args.ref,
        target_image=args.ref,
        lidar_image=args.lidar,
        depth_image=args.depth,
    )
    x = D.Pairs([item], args.views)[0]["x"][None].cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(x, sample=False)[0].float()
    assert torch.isfinite(out).all(), "Non-finite Difix output"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = ((out / 2 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(img).save(out_path)
    print(f"Saved repaired view to {out_path} ({img.shape[1]}x{img.shape[0]})")


if __name__ == "__main__":
    main()
