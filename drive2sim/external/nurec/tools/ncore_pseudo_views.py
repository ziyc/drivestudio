"""(drive2sim) Góc nhìn lệch làn của PLY NuRec, để Fixer vá rồi dùng làm ảnh train phụ.

    <python có gsplat> tools/ncore_pseudo_views.py render scene_nurec.ply train_views.npz \
        --out-dir pseudo/ [--every 25] [--shifts=-1.5,1.5] [--max-side 1408]
    <python có gsplat> tools/ncore_pseudo_views.py pack pseudo/ --fixed pseudo/fixed \
        --out pseudo_views.npz

``render``: lấy các view train có chỉ số khung chia hết cho ``--every`` (10 Hz: 25 khung là
2,5 giây quãng đường), dời mọi camera của khung đó sang ngang ``--shifts`` mét theo trục ngang của
xe (trục x của camera pinhole đầu tiên của khung, vì camera mắt cá nhìn sang bên có trục x dọc
theo xe), rồi render bằng gsplat (mắt cá bằng 3DGUT như lúc tối ưu). Ghi ảnh render
``NNNNN.png`` và ``views.npz`` (pose đã dời, thông số camera, mask ego của view gốc, không có ảnh).

``pack``: đọc ảnh đã qua Fixer cùng tên trong ``--fixed`` và ghi ``pseudo_views.npz`` cùng định
dạng với ``ncore_eval_export.py`` (cột ``image`` là ảnh Fixer), để ``ncore_refine.py
--extra-views`` nạp như view train.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

C0 = 0.28209479177387814  # hệ số SH bậc 0
META_KEYS = ("camera", "model", "viewmat", "K", "radial", "mask", "frame")


def object_array(items: list) -> np.ndarray:
    """Mảng object một chiều (ảnh khác cỡ giữa các camera), như ``ncore_eval_export.py``."""
    arr = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        arr[i] = item
    return arr


def pack_meta(meta: dict) -> dict:
    """Cột của ``views.npz`` theo đúng kiểu ``ncore_eval_export.py`` ghi."""
    out = {k: np.stack(meta[k]).astype(np.float32) for k in ("viewmat", "K", "radial")}
    out["camera"], out["model"] = np.array(meta["camera"]), np.array(meta["model"])
    out["frame"] = np.array(meta["frame"], dtype=np.int64)
    out["mask"] = object_array(meta["mask"])
    return out


def load_ply_gaussians(path: Path, dev: str) -> tuple[torch.Tensor, ...]:
    """Đọc Gaussian của PLY NuRec (cột như ``ncore_refine.py`` ghi) lên GPU."""
    with path.open("rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        count = int(next(h.split()[2] for h in header if h.startswith("element vertex")))
        names = [h.split()[2] for h in header if h.startswith("property")]
        types = [h.split()[1] for h in header if h.startswith("property")]
        size = {"float": "f4", "uchar": "u1", "double": "f8", "int": "i4"}
        dtype = np.dtype([(n, "<" + size[t]) for n, t in zip(names, types)])
        data = np.frombuffer(f.read(count * dtype.itemsize), dtype=dtype, count=count)
    col = lambda *k: torch.from_numpy(np.stack([data[x].astype(np.float32) for x in k], 1)).to(dev)  # noqa: E731
    means = col("x", "y", "z")
    quats = F.normalize(col("rot_0", "rot_1", "rot_2", "rot_3"), dim=-1)
    scales = torch.exp(col("scale_0", "scale_1", "scale_2"))
    opacity = torch.sigmoid(col("opacity")[:, 0])
    colors = col("f_dc_0", "f_dc_1", "f_dc_2") * C0 + 0.5
    return means, quats, scales, opacity, colors


def lateral_axis(viewmats: np.ndarray, models: np.ndarray) -> np.ndarray:
    """Trục ngang của xe trong hệ thế giới: trục x của camera pinhole đầu tiên, không có thì
    camera đầu tiên."""
    idx = next((i for i, m in enumerate(models) if str(m) != "fisheye"), 0)
    return viewmats[idx][:3, :3][0].astype(np.float64)  # hàng 0 của R (thế giới → camera)


def shift_viewmat(viewmat: np.ndarray, axis_world: np.ndarray, meters: float) -> np.ndarray:
    """Dời tâm camera ``meters`` mét theo ``axis_world``: c' = c + d·u nên t' = t - d·R·u."""
    out = viewmat.astype(np.float64).copy()
    out[:3, 3] -= meters * (out[:3, :3] @ axis_world)
    return out.astype(np.float32)


def cmd_render(a: argparse.Namespace) -> None:
    dev = "cuda"
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shifts = [float(s) for s in a.shifts.split(",") if s.strip()]
    with np.load(a.views, allow_pickle=True) as npz:
        v = {k: npz[k] for k in META_KEYS if k in npz.files}
    frames = np.asarray(v["frame"])
    picked = sorted({int(f) for f in frames if int(f) % a.every == 0})
    gaussians = load_ply_gaussians(Path(a.ply), dev)
    meta: dict[str, list] = {k: [] for k in META_KEYS}
    k = 0
    for frame in picked:
        rows = np.flatnonzero(frames == frame)
        axis = lateral_axis(v["viewmat"][rows], v["model"][rows])
        for shift in shifts:
            for i in rows:
                h, w = v["mask"][i].shape[:2]
                s = min(1.0, a.max_side / max(h, w))
                w2, h2 = int(w * s), int(h * s)
                K = v["K"][i].astype(np.float32).copy()
                K[:2] *= s
                viewmat = shift_viewmat(v["viewmat"][i], axis, shift)
                fisheye = str(v["model"][i]) == "fisheye"
                kw = dict(camera_model="fisheye", with_ut=True, with_eval3d=True,
                          radial_coeffs=torch.from_numpy(v["radial"][i].astype(np.float32))[None].to(dev)) if fisheye else {}  # fmt: skip
                with torch.no_grad():
                    rgb, _, _ = rasterization(
                        *gaussians, torch.from_numpy(viewmat)[None].to(dev),
                        torch.from_numpy(K)[None].to(dev), w2, h2, render_mode="RGB",
                        packed=False, **kw,
                    )  # fmt: skip
                img = (rgb[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
                cv2.imwrite(str(out / f"{k:05d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                mask = cv2.resize(v["mask"][i].astype(np.uint8), (w2, h2),
                                  interpolation=cv2.INTER_NEAREST) > 0
                for key, value in (("camera", v["camera"][i]), ("model", v["model"][i]),
                                   ("viewmat", viewmat), ("K", K), ("radial", v["radial"][i]),
                                   ("mask", mask), ("frame", frame)):  # fmt: skip
                    meta[key].append(value)
                k += 1
    np.savez(out / "views.npz", **pack_meta(meta))
    (out / "pseudo.json").write_text(json.dumps({"views": k, "frames": picked, "shifts_m": shifts}))
    print(f"wrote {k} pseudo views ({len(picked)} frames x {len(shifts)} shifts) to {out}", flush=True)


def cmd_pack(a: argparse.Namespace) -> None:
    src = Path(a.dir)
    with np.load(src / "views.npz", allow_pickle=True) as npz:
        v = {k: npz[k] for k in npz.files}
    images = []
    for k in range(len(v["camera"])):
        img = cv2.imread(str(Path(a.fixed) / f"{k:05d}.png"), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"missing {k:05d}.png in {a.fixed}")
        h, w = v["mask"][k].shape[:2]
        images.append(cv2.cvtColor(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    v["image"] = object_array(images)
    np.savez(a.out, **v)
    print(f"wrote {a.out} ({len(images)} views)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("ply")
    r.add_argument("views")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--every", type=int, default=25)
    r.add_argument("--shifts", default="-1.5,1.5")
    r.add_argument("--max-side", type=int, default=1408)
    k = sub.add_parser("pack")
    k.add_argument("dir")
    k.add_argument("--fixed", required=True)
    k.add_argument("--out", required=True)
    a = p.parse_args()
    cmd_render(a) if a.cmd == "render" else cmd_pack(a)


if __name__ == "__main__":
    main()
