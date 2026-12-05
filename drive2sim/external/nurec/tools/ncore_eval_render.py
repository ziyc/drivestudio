"""(drive2sim: copied from Fisheye Fusion Lab tools/, plus LPIPS and overall means.)

Step 2 of evaluating a 3DGS PLY against an NCore clip: render with gsplat (3DGUT) and score.

drive2sim: with ``--views-json`` (written by the ``eval.ncore`` stage) the views are scored like
``eval.standard`` scores DriveStudio runs: only the split's (frame, camera) test pairs, on 8-bit
renders, over the valid pixels (not ego car; fisheye within the usable angle) with
``compute_image_metrics`` of drive2sim, plus PSNR of the non-sky, dynamic, human and vehicle
regions from the scene's masks (``prep.masks_segformer``). The old score (pixels with alpha > 0.9
only) is kept as ``psnr_covered``; ``coverage`` is the share of valid pixels with alpha > 0.9.
Without ``--views-json`` the behaviour is unchanged."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization


def load_ply(path: Path, device: str):
    with path.open("rb") as f:
        header, props, n = [], [], 0
        while (line := f.readline().decode("ascii").strip()) != "end_header":
            header.append(line)
            parts = line.split()
            if parts[0] == "element" and parts[1] == "vertex":
                n = int(parts[2])
            elif parts[0] == "property":
                props.append((parts[2], {"float": "<f4", "uchar": "u1", "double": "<f8", "int": "<i4"}[parts[1]]))
        data = np.frombuffer(f.read(), dtype=np.dtype(props), count=n)
    col = lambda *names: torch.from_numpy(np.stack([data[k].astype(np.float32) for k in names], 1)).to(device)
    means = col("x", "y", "z")
    quats = torch.nn.functional.normalize(col("rot_0", "rot_1", "rot_2", "rot_3"), dim=1)
    scales = torch.exp(col("scale_0", "scale_1", "scale_2"))
    opac = torch.sigmoid(col("opacity")[:, 0])
    colors = (col("f_dc_0", "f_dc_1", "f_dc_2") * 0.28209479 + 0.5).clamp(0, 1)
    return means, quats, scales, opac, colors


def ssim_masked(rgb: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> float:
    if not valid.any():
        return float("nan")
    mu1 = cv2.GaussianBlur(rgb, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gt, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(rgb * rgb, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(gt * gt, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(rgb * gt, (11, 11), 1.5) - mu1 * mu2
    c1, c2 = 0.01**2, 0.03**2
    smap = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))
    return float(smap.mean(axis=-1)[valid].mean())


def finite_or_none(x: float):
    """drive2sim: JSON has no NaN; a view without valid pixels is written as null."""
    return float(x) if np.isfinite(x) else None


def finite_mean(values) -> "float | None":
    """drive2sim: mean over the finite values only; None when there are none."""
    finite = [v for v in values if np.isfinite(v)]
    return float(np.mean(finite)) if finite else None


REGIONS = {  # metric name -> mask file under the masks dir; "occupied" is the complement of sky
    "occupied_psnr": "sky_masks",
    "sky_psnr": "sky_masks",  # drive2sim: PSNR chỉ trên vùng trời (mask SegFormer), để thấy tác dụng của ghép trời
    "dynamic_psnr": "fine_dynamic_masks/all",
    "human_psnr": "fine_dynamic_masks/human",
    "vehicle_psnr": "fine_dynamic_masks/vehicle",
}


def load_region(masks_dir: Path, folder: str, stem: str, w: int, h: int):
    """Scene mask resized to the render, or None if the scene has none."""
    path = masks_dir / folder / f"{stem}.png"
    if not path.is_file():
        return None
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ply")
    p.add_argument("views")
    p.add_argument("--out", required=True)
    p.add_argument("--max-side", type=int, default=1408, help="downscale views whose long side is larger")
    p.add_argument("--views-json", default="", help="drive2sim: score like eval.standard (see module doc)")
    p.add_argument("--save-renders", default="", help="drive2sim: also write each scored render as PNG here")
    p.add_argument("--renders-from", default="",
                   help="drive2sim: score PNGs from this folder (same names as --save-renders) instead of "
                        "the raw render, e.g. renders cleaned by Fixer; alpha still comes from the render")
    p.add_argument("--fill-holes-only", action="store_true",
                   help="drive2sim: with --renders-from, take the PNG only where the render is not opaque "
                        "(rgb = alpha * render + (1 - alpha) * png), so observed pixels are kept")
    p.add_argument("--sky-views", default="",
                   help="drive2sim: sky_views.npz của ncore_sky_views.py; ghép trời (A·(rgb+(1-alpha)·trời)+b) "
                        "vào ảnh render trước khi chấm")
    p.add_argument("--sky-mode", choices=["sky+affine", "sky", "affine"], default="sky+affine",
                   help="drive2sim: với --sky-views, ghép trời và/hoặc áp ma trận affine màu của NuRec")
    a = p.parse_args()
    sky_views = None
    if a.sky_views:
        with np.load(a.sky_views, allow_pickle=True) as z:
            sky_views = {k: z[k] for k in z.files}
    plan = json.loads(Path(a.views_json).read_text()) if a.views_json else None
    if plan is not None:
        from drive2sim.recon.rendering.videos import color_matched_metrics, compute_image_metrics, compute_psnr
        from drive2sim.recon.utils.geometry import camera_model_rays
        masks_dir = Path(plan["masks_dir"]) if plan.get("masks_dir") else None
        fov_cache: dict = {}
    regions: dict[str, list[float]] = {k: [] for k in REGIONS}
    covered_psnr: list[float] = []
    coverage: list[float] = []
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    means, quats, scales, opac, colors = load_ply(Path(a.ply), dev)
    print(f"{len(means):,} Gaussians")
    with np.load(a.views, allow_pickle=True) as npz:  # nạp mỗi mảng một lần: đọc npz[k] mỗi lần là nạp lại cả mảng
        v = {k: npz[k] for k in npz.files}
    per_cam: dict[str, list[float]] = {}
    per_cam_ssim: dict[str, list[float]] = {}
    per_cam_lpips: dict[str, list[float]] = {}
    per_cov: dict[str, list[float]] = {}  # drive2sim: share of pixels that were scored, per view
    try:  # LPIPS like drive2sim eval.standard: torchmetrics, AlexNet backbone
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(dev)
    except Exception as error:  # noqa: BLE001
        print(f"LPIPS unavailable: {error}")
        lpips_fn = None
    if plan is not None and lpips_fn is None:
        raise SystemExit("LPIPS (torchmetrics) is required with --views-json")
    vid_frames: list[np.ndarray] = []
    per_view: list[dict] = []  # drive2sim: kết quả từng view, theo thứ tự trong views.npz
    t0 = time.perf_counter()
    for i in range(len(v["camera"])):
        cam = str(v["camera"][i])
        stem = None
        if plan is not None:
            stem = plan["views"].get(cam, {}).get(str(int(v["frame"][i])))
            if stem is None:  # not a test pair of the split (e.g. other camera of a mixed split)
                continue
        region_values = {}
        psnr_cc, lpips_cc = None, None
        img = v["image"][i]
        h, w = img.shape[:2]
        s = min(1.0, a.max_side / max(h, w))
        if s < 1:
            w, h = int(w * s), int(h * s)
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        K = v["K"][i].copy()
        K[:2] *= s
        mask = cv2.resize(v["mask"][i].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        fisheye = v["model"][i] == "fisheye"
        kw = dict(camera_model="fisheye", radial_coeffs=torch.from_numpy(v["radial"][i])[None].to(dev),
                  with_ut=True, with_eval3d=True) if fisheye else {}
        with torch.no_grad():
            rgb, alpha, _ = rasterization(
                means, quats, scales, opac, colors,
                torch.from_numpy(v["viewmat"][i])[None].to(dev), torch.from_numpy(K)[None].to(dev),
                w, h, render_mode="RGB", packed=False, **kw,
            )
        rgb = rgb[0].clamp(0, 1).cpu().numpy()
        alpha = alpha[0, ..., 0].cpu().numpy()
        if sky_views is not None:  # công thức composite_sky_and_affine của instant_nurec
            affine = sky_views["affine"][i]
            if a.sky_mode == "sky":
                affine = np.concatenate([np.eye(3), np.zeros((3, 1))], 1).astype(np.float32)
            sky_rgb = sky_views["sky"][i].astype(np.float32)
            if a.sky_mode == "affine":
                sky_rgb = np.zeros_like(sky_rgb)
            rgb = np.clip((rgb + (1 - alpha[..., None]) * sky_rgb) @ affine[:, :3].T
                          + affine[:, 3], 0, 1).astype(np.float32)
        name = f"{i:04d}_{cam}.png"
        if a.save_renders:
            Path(a.save_renders).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(a.save_renders) / name), cv2.cvtColor(np.round(rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        if a.renders_from:
            fixed = cv2.imread(str(Path(a.renders_from) / name), cv2.IMREAD_COLOR)
            if fixed is None:
                raise SystemExit(f"missing {name} in {a.renders_from}")
            fixed = cv2.cvtColor(cv2.resize(fixed, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            if a.fill_holes_only:
                fixed = alpha[..., None] * rgb + (1 - alpha[..., None]) * fixed
            rgb = fixed
        gt = img.astype(np.float32) / 255
        valid = (~mask) & (alpha > 0.9)
        if plan is not None:
            rgb = np.round(rgb * 255) / 255  # 8-bit, like the ground truth (SPEC section 9)
            covered = valid
            valid = ~mask
            limit = plan.get("max_angle", {}).get(cam)
            if fisheye and limit is not None:
                key = (cam, w, h)
                if key not in fov_cache:
                    fov_cache[key] = camera_model_rays(
                        h, w, torch.from_numpy(K).double(), "fisheye",
                        torch.from_numpy(v["radial"][i]).double(), fisheye_max_angle=float(limit),
                    )[1].numpy()
                valid = valid & fov_cache[key]
            if not valid.any():
                print(f"{cam} frame {int(v['frame'][i])}: no valid pixel, skipped")
                continue
            rgb_t, gt_t = torch.from_numpy(rgb).to(dev), torch.from_numpy(gt).to(dev)
            psnr, ssim_val, lp = compute_image_metrics(rgb_t, gt_t, torch.from_numpy(valid).to(dev), lpips_fn)
            if cam in plan.get("shifted_sensors", []):
                psnr_cc, lpips_cc = color_matched_metrics(rgb_t, gt_t, torch.from_numpy(valid).to(dev), lpips_fn)
            covered &= valid
            coverage.append(float(covered.sum() / valid.sum()))
            if covered.any():
                covered_psnr.append(float(-10 * np.log10(((rgb - gt) ** 2)[covered].mean())))
            for name, folder in REGIONS.items():
                region = load_region(masks_dir, folder, stem, w, h) if masks_dir else None
                if region is None:
                    continue
                region = (~region if name == "occupied_psnr" else region) & valid
                if region.any():
                    value = float(compute_psnr(rgb_t[torch.from_numpy(region).to(dev)],
                                               gt_t[torch.from_numpy(region).to(dev)]))
                    regions[name].append(value)
                    region_values[name] = value

        else:
            mse = float(((rgb - gt) ** 2)[valid].mean()) if valid.any() else float("nan")
            psnr = -10 * np.log10(mse) if valid.any() else float("nan")
            ssim_val = ssim_masked(rgb, gt, valid)
        if plan is None and lpips_fn is not None and valid.any():
            # pixels outside the valid area take the ground truth, so only the reconstructed area counts
            filled = np.where(valid[..., None], rgb, gt)
            to_t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float().to(dev)
            with torch.no_grad():
                lp = float(lpips_fn(to_t(filled), to_t(gt)))
        elif plan is None:
            lp = float("nan")
        per_cam.setdefault(cam, []).append(psnr)
        per_cam_ssim.setdefault(cam, []).append(ssim_val)
        per_cam_lpips.setdefault(cam, []).append(lp)
        view_coverage = float(covered.sum() / valid.sum()) if plan is not None else float(valid.mean())
        per_cov.setdefault(cam, []).append(view_coverage)
        per_view.append({
            "camera": cam, "psnr": finite_or_none(psnr), "ssim": finite_or_none(ssim_val),
            "lpips": finite_or_none(lp), "coverage": view_coverage,
            "psnr_cc": finite_or_none(psnr_cc) if psnr_cc is not None else None,
            "lpips_cc": finite_or_none(lpips_cc) if lpips_cc is not None else None, **region_values,
        })
        vis = (np.concatenate([gt, rgb], 1) * 255).astype(np.uint8)
        if cam == str(v["camera"][0]):
            vid_frames.append(cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        if len(per_cam[cam]) <= 3:
            cv2.imwrite(str(out / f"{cam}_{len(per_cam[cam]) - 1}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        print(f"{cam} #{len(per_cam[cam]) - 1}: PSNR {psnr:.2f} dB SSIM {ssim_val:.3f} over {valid.mean() * 100:.0f}% of pixels")
    elapsed = max(time.perf_counter() - t0, 1e-6)
    if not per_cam:
        raise SystemExit("no view scored: no test pair of the split is in the clip, or none has a valid pixel")
    if vid_frames:
        vp = out / "eval.mp4"
        h0, w0 = vid_frames[0].shape[:2]
        eh, ew = h0 - (h0 % 2), w0 - (w0 % 2)
        wr = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 6, (ew, eh))
        for fr in vid_frames:
            fr2 = cv2.resize(fr, (ew, eh)) if fr.shape[:2] != (eh, ew) else fr
            wr.write(fr2)
        wr.release()
        try:
            import imageio_ffmpeg
            tmp = vp.with_suffix(".h264.mp4")
            if subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(vp),
                               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", str(tmp)]).returncode == 0:
                tmp.replace(vp)
        except ImportError:
            pass
    # drive2sim: a camera whose views all lack valid pixels has no number to report, so it is left out
    metrics = {
        c: {"psnr_mean": finite_mean(x), "ssim_mean": finite_mean(per_cam_ssim[c]),
            "lpips_mean": finite_mean(per_cam_lpips[c]), "views": len(x),
            "coverage_mean": finite_mean(per_cov[c])}
        for c, x in per_cam.items() if finite_mean(x) is not None
    }
    metrics["_summary"] = {
        "gaussians": int(len(means)),
        "psnr_mean": finite_mean([y for x in per_cam.values() for y in x]),
        "ssim_mean": finite_mean([y for x in per_cam_ssim.values() for y in x]),
        "lpips_mean": finite_mean([y for x in per_cam_lpips.values() for y in x]),
        "coverage_mean": finite_mean([y for x in per_cov.values() for y in x]),
        "render_resolution": f"{w}x{h}",
        "render_fps": float(sum(len(x) for x in per_cam.values()) / elapsed),
        "peak_vram_gib": float(torch.cuda.max_memory_allocated() / 2**30),
    }
    if plan is not None:  # region means over the images where the region is not empty, as DriveStudio
        metrics["_summary"].update({k: float(np.mean(x)) for k, x in regions.items() if x})
        metrics["_summary"]["region_views"] = {k: len(x) for k, x in regions.items()}
        if covered_psnr:
            metrics["_summary"]["psnr_covered"] = float(np.mean(covered_psnr))
        metrics["_summary"]["coverage"] = float(np.mean(coverage))
        metrics["_summary"]["protocol_version"] = plan["protocol_version"]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "per_view.json").write_text(json.dumps(per_view))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
