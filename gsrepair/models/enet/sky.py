"""Deterministic per-scene EnvLight ([0, 1] cubemap) refit and pure-sky Background pre-prune.

DriveStudio's unconstrained Sky EnvLight cubemap (6 x 1024 x 1024 x 3) can explode to
[-30, +35] and memorize anti-noise / buildings / cars behind Background. Refitting it
coarse-to-fine inside [0, 1] through DriveStudio's own AffineTransform using ONLY the
scene's non-held-out training front photos (strictly excluding HELD = 5, 15, ..., 95)
eliminates out-of-gamut sky confetti while preserving fine cloud detail and held-out PSNR.
"""
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

SKY_CACHE_VERSION = 1
DEFAULT_HELD = tuple(range(5, 100, 10))
# Coarse-to-fine cubemap stages: smooth in unobserved directions, sharp clouds in observed sky.
FIT_STAGES = (
    (32, 50, 0.10, 0.015),
    (64, 50, 0.08, 0.005),
    (128, 50, 0.06, 0.002),
    (256, 60, 0.05, 0.0005),
    (512, 80, 0.04, 0.0001),
    (1024, 40, 0.02, 5e-5),
)


def fit_clean_sky(sc, bg_means, held_frames=DEFAULT_HELD, erode_radius=5):
    """Fit a [0, 1] EnvLight cubemap through AffineTransform and compute a pure-sky BG prune mask.

    Uses only non-held-out training frames from sc.train_set. Returns:
      (sky_base_f16 (6, H, W, 3) CPU float16, sky_prune_mask (N_bg,) CPU bool, meta dict)
    """
    import nvdiffrast.torch as dr

    t0 = time.monotonic()
    sky_model = sc.trainer.models["Sky"]
    hs, ws = int(sky_model.base.shape[1]), int(sky_model.base.shape[2])
    held_set = set(int(t) for t in held_frames)
    num_frames = len(sc.train_set)
    frames = [t for t in range(0, num_frames, 2) if t not in held_set]

    means = bg_means.detach().cuda().float()
    n_bg = len(means)
    in_eroded_sky = torch.zeros(n_bg, dtype=torch.int32, device="cuda")
    in_nonsky = torch.zeros(n_bg, dtype=torch.int32, device="cuda")
    cached, meds = [], []
    ds = sc.trainer._get_downscale_factor()
    ksize = 2 * erode_radius + 1

    with torch.no_grad():
        for idx_f, fi in enumerate(frames):
            img, cam = sc.train_set.get_image(fi, ds)
            img = {k: v.cuda() if torch.is_tensor(v) else v for k, v in img.items()}
            sm = img["sky_masks"] > 0.5
            h, w = sm.shape
            if erode_radius > 0:
                eroded = (-F.max_pool2d((-sm.float())[None, None], ksize, stride=1, padding=erode_radius)[0, 0]) > 0.5
            else:
                eroded = sm

            c2w = cam["camera_to_world"].cuda().reshape(4, 4).float()
            K = cam["intrinsics"].cuda().reshape(3, 3).float()
            pts_c = (means - c2w[:3, 3]) @ c2w[:3, :3]
            z = pts_c[:, 2]
            valid = z > 1.0
            u = (K[0, 0] * pts_c[valid, 0] / z[valid] + K[0, 2]).floor().long()
            v = (K[1, 1] * pts_c[valid, 1] / z[valid] + K[1, 2]).floor().long()
            inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            idx = valid.nonzero()[:, 0][inb]
            u, v = u[inb], v[inb]
            in_eroded_sky[idx[eroded[v, u]]] += 1
            in_nonsky[idx[~sm[v, u]]] += 1

            if int(sm.sum()) < 100 or idx_f % 2 != 0:
                continue
            vd = img["viewdirs"]
            l = (vd.reshape(-1, 3) @ sky_model.to_opengl.T).reshape(*vd.shape)
            l_s = l[::2, ::2].contiguous()
            sm_s = sm[::2, ::2]
            px_s = img["pixels"][::2, ::2]
            ii = {"img_idx": img["img_idx"][::2, ::2]}
            cached.append((l_s, sm_s, px_s, ii))
            if sm_s.any():
                meds.append(px_s[sm_s].mean(0))

    init_col = torch.stack(meds).mean(0).clamp(0.05, 0.95) if meds else torch.tensor([0.7, 0.75, 0.85], device="cuda")
    logit = torch.logit(init_col).view(1, 3, 1, 1).expand(6, 3, 32, 32).clone().detach()

    if cached:
        for res, nsteps, lr, tv_w in FIT_STAGES:
            if res > max(hs, ws):
                break
            if logit.shape[-1] != res:
                with torch.no_grad():
                    logit = F.interpolate(logit, size=(res, res), mode="bilinear", align_corners=False)
            logit = logit.detach().requires_grad_(True)
            opt = torch.optim.Adam([logit], lr=lr)
            for st in range(nsteps):
                opt.zero_grad()
                base = torch.sigmoid(logit)
                tv = (base[:, :, 1:, :] - base[:, :, :-1, :]).abs().mean() + (base[:, :, :, 1:] - base[:, :, :, :-1]).abs().mean()
                tex = base.permute(0, 2, 3, 1).contiguous()
                step_frames = cached[st % 4::4] or cached
                loss_rgb = 0.0
                for l_s, sm_s, px_s, ii in step_frames:
                    raw = dr.texture(tex[None, ...], l_s[None, ...], filter_mode="linear", boundary_mode="cube")[0]
                    pred = sc.trainer.affine_transformation(raw, ii)
                    loss_rgb = loss_rgb + F.l1_loss(pred[sm_s], px_s[sm_s])
                loss = loss_rgb / len(step_frames) + tv_w * tv
                loss.backward()
                opt.step()

    with torch.no_grad():
        base_hi = F.interpolate(torch.sigmoid(logit), size=(hs, ws), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).contiguous()
        sky_prune_mask = (in_eroded_sky >= 1) & (in_nonsky == 0)

    elapsed = time.monotonic() - t0
    meta = dict(
        version=SKY_CACHE_VERSION,
        n_bg=n_bg,
        pruned=int(sky_prune_mask.sum()),
        pruned_frac=float(sky_prune_mask.float().mean()) if n_bg > 0 else 0.0,
        sky_frames_used=len(cached),
        base_min=float(base_hi.min()),
        base_max=float(base_hi.max()),
        seconds=round(elapsed, 2),
    )
    return base_hi.half().cpu(), sky_prune_mask.cpu(), meta


def cache_paths(out_dir, scene):
    root = Path(out_dir) / scene
    return root / "sky_clean.pt", root / "sky_clean.json"


def load_or_build_sky_clean(scene, sc, bg_means, out_dir, held_frames=DEFAULT_HELD):
    """Load cached sky_clean.pt if valid for this scene, otherwise fit and save atomically."""
    pt_path, json_path = cache_paths(out_dir, scene)
    n_bg = len(bg_means)
    if pt_path.is_file():
        data = torch.load(pt_path, map_location="cpu", weights_only=True)
        if (data.get("version") == SKY_CACHE_VERSION
                and data["sky_prune_mask"].shape == (n_bg,)
                and tuple(data["sky_base_f16"].shape) == tuple(sc.trainer.models["Sky"].base.shape)):
            return data["sky_base_f16"], data["sky_prune_mask"], data.get("meta", {})

    sky_base_f16, sky_prune_mask, meta = fit_clean_sky(sc, bg_means, held_frames=held_frames)
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    pt_tmp = pt_path.with_suffix(".pt.tmp")
    torch.save(dict(version=SKY_CACHE_VERSION, sky_base_f16=sky_base_f16, sky_prune_mask=sky_prune_mask, meta=meta), pt_tmp)
    os.replace(pt_tmp, pt_path)
    json_tmp = json_path.with_suffix(".json.tmp")
    with open(json_tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    os.replace(json_tmp, json_path)
    print(f"{scene}: built sky_clean.pt (pruned {meta['pruned']}/{n_bg} = {100*meta['pruned_frac']:.2f}% in {meta['seconds']}s)", flush=True)
    return sky_base_f16, sky_prune_mask, meta
