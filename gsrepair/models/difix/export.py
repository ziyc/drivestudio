"""v2 LiDAR views for the Difix pairs (2026-11-29), from lidar_condition_v2.py's images, written at the model size
(512x768, difix_ft.SIZE) so the loader resamples nothing. Per (scene, frame, camera 1-2), into data/<scene>/:
  <f>_<c>_lidar2.png  RGB in the v1 encoding (coloured point = its colour, point without colour = magenta, none = black),
                      but area-weighted from the 640x960 source instead of v1's nearest-neighbour at load time (which
                      dropped 36% of the source pixels and kept one sample's colour): a pixel is occupied if >= half of
                      its footprint has a point; occupied pixels are coloured if their coloured share >= their
                      uncoloured share, with the mean colour of the footprint's coloured source pixels.
  <f>_<c>_depth2.png  grey depth view (near = bright): occupied pixels 0.1 + 0.9 * clip(1 - ln(z / 1 m) / ln(80), 0, 1),
                      z = 1 / (footprint mean of the points' inverse depth); empty = 0. Loaded as 3 equal channels.
  <f>_<c>_class2.png  uint8 class map: 0 empty, 1 point without colour, 2 coloured (scoring only, never a model input).
Source: <scene>/lidar_cond/<tag>/ (--tag; v2 images of the runs' own frames 0-99, see lidar_condition_v2.py).
Then data/pairs_v2.json = data/pairs.json (same split, items, order) with lidar_image -> _lidar2.png, the v1 path kept as
lidar_image_v1, plus depth_image and class_image. Renders, photos, references and static masks are untouched.
python export_v2.py --tag v2_src0_ds2_f0-100[_dt...]   (any env with numpy, cv2, PIL; CPU)
"""
import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = f"{HERE}/data"
DS = os.path.expanduser(os.environ.get("DRIVESTUDIO_ROOT", "~/projects/drivestudio"))
LID = f"{DS}/data/waymo/processed/training"
H, W = 512, 768  # difix_ft.SIZE
Z_FAR = 80.0  # lidar_condition*.py --range


def convert(png, depth_png):
    """One v2 RGBA + depth image (640x960) -> (lidar RGB uint8, depth grey uint8, class uint8) at 512x768."""
    x = np.array(Image.open(png))
    z = cv2.imread(depth_png, cv2.IMREAD_UNCHANGED).astype(np.float32) / 100  # m
    assert x.shape[2] == 4 and x.shape[:2] == z.shape, (png, x.shape, z.shape)
    al = x[..., 3]
    assert ((al > 0) == (z > 0)).all(), f"depth and alpha disagree: {png}"
    mc, mu = (al > 200).astype(np.float32), ((al > 64) & (al <= 200)).astype(np.float32)
    area = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    wc, wu = area(mc), area(mu)
    col = area(x[..., :3].astype(np.float32) * mc[..., None]) / np.maximum(wc, 1e-6)[..., None]
    occ = (wc + wu) >= 0.5
    coloured = occ & (wc >= wu)
    uncol = occ & ~coloured
    rgb = np.zeros((H, W, 3), np.float32)
    rgb[coloured] = col[coloured]
    rgb[uncol] = (255, 0, 255)
    inv = area(np.where(al > 0, 1 / np.maximum(z, 1e-3), 0).astype(np.float32)) / np.maximum(wc + wu, 1e-6)
    zz = 1 / np.maximum(inv, 1e-6)
    code = 0.1 + 0.9 * np.clip(1 - np.log(np.maximum(zz, 1.0)) / np.log(Z_FAR), 0, 1)
    dep = np.where(occ, code, 0.0)
    cls = np.where(coloured, 2, np.where(uncol, 1, 0)).astype(np.uint8)
    return np.clip(rgb, 0, 255).round().astype(np.uint8), (dep * 255).round().astype(np.uint8), cls


def scene(args):
    s, tag = args
    src = f"{LID}/{s}/lidar_cond/{tag}"
    meta = json.load(open(f"{src}/meta.json"))
    m = json.load(open(f"{DATA}/{s}/meta.json"))
    assert meta["frames"] == [0, m["frames"]], (s, meta["frames"], m["frames"])  # exactly the runs' window
    n, share = 0, np.zeros(3)
    for f in range(m["frames"]):
        for c in m["cams"]:
            rgb, dep, cls = convert(f"{src}/{f:03d}_{c}.png", f"{src}/{f:03d}_{c}_depth.png")
            b = f"{DATA}/{s}/{f:03d}_{c}"
            Image.fromarray(rgb).save(f"{b}_lidar2.png")
            Image.fromarray(dep).save(f"{b}_depth2.png")
            Image.fromarray(cls).save(f"{b}_class2.png")
            share += np.bincount(cls.ravel(), minlength=3) / cls.size
            n += 1
    print(f"{s}: {n} images; empty / no colour / coloured {np.round(share / n, 3).tolist()}", flush=True)
    return s, (share / n).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    d = json.load(open(f"{DATA}/pairs.json"))
    scenes = sorted(s for v in d["scenes"].values() for s in v)
    with Pool(a.workers) as pool:
        shares = dict(pool.map(scene, [(s, a.tag) for s in scenes]))
    for k in ("train", "val", "test"):
        for it in d[k]:
            b = f"{DATA}/{it['scene']}/{it['frame']:03d}_{it['cam']}"
            it["lidar_image_v1"], it["lidar_image"] = it["lidar_image"], f"{b}_lidar2.png"
            it["depth_image"], it["class_image"] = f"{b}_depth2.png", f"{b}_class2.png"
    d["v2"] = dict(tag=a.tag, class_shares=shares)
    json.dump(d, open(f"{DATA}/pairs_v2.json", "w"), indent=0)
    print(f"wrote {DATA}/pairs_v2.json")


if __name__ == "__main__":
    main()
