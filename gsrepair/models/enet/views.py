"""The scene workbench every ENet module uses (first built in Stage 16, s16_step.py).
Views(scene) opens a Street Gaussians scene and keeps its editable Gaussian parameters as `base`:
  set_params / restore   swap edited parameters in and out
  photo / shifted        render a recorded front photo, or a +-3 m shifted view (masks frozen from the unedited base)
  fixed                  Run 2's image of a shifted view;  photo_loss: 0.8 L1 + 0.2 (1 - SSIM) + 0.2 LPIPS;  grads: per-Gaussian gradients
score(W): held-out photos 5, 15, ..., 95 (mean appearance, no CamPose: static PSNR, LPIPS) and LPIPS to Run 2's views at +-3 m at the
moments used for gradients (TRAIN_T, `used`) and never used (EVAL_T, `unseen`). Also: the view lists (src_frames, fix_views,
unseen_views), hat (gradient normalisation), prep / fix / grad (per-scene renders, Run 2 targets, gradients) and the full-fix
switches (PHOTO_INCLUDE_SKY, CLEAN_SKY, EDIT_RIGID, ASYMMETRIC_BOUNDS, ...) that protocol.configure sets."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

TRAIN_T = (6, 18, 30, 42, 54, 66, 78, 90)
EVAL_T = (12, 24, 36, 48, 60, 72, 84, 96)
SIZE = (512, 768)
W_NOVEL, W_LPIPS = 0.5, 0.2
LR = {"_means": 1.6e-6, "_features_dc": 0.0025, "_features_rest": 0.000125,
      "_opacities": 0.05, "_scales": 0.005, "_quats": 0.001}

def vname(t, s):
    return f"{t:03d}_{s:+g}"

def down_hw(x, hw):
    import torch.nn.functional as F
    return F.interpolate(x.permute(2, 0, 1)[None].float(), hw, mode="area")[0].permute(1, 2, 0)

def save_png(x, path):
    from PIL import Image
    Image.fromarray((x.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)).save(path)

DS, DL, GS = paths.DRIVESTUDIO_ROOT, str(paths.DIFIX_DIR), paths.DATA_ROOT
OUT = f"{GS}/step16"
TRAIN_S, VAL_S = ("319", "105", "211"), ("258", "724", "775")
HELD = list(range(5, 100, 10))
GROUPS = ("_features_dc", "_features_rest", "_opacities", "_scales", "_quats")
B = {"_features_dc": 0.3, "_features_rest": 0.1, "_opacities": 1.0, "_scales": 0.2, "_quats": 0.05}
PHOTO_INCLUDE_SKY = False
CLEAN_SKY = False
EDIT_RIGID = False
ASYMMETRIC_BOUNDS = False
STEP_SUPERVISION = False
LIVE_VGG = False
OPACITY_CAP = 6.0
FULL_BOUNDS = {
    "_features_dc": (-0.5, 0.5),
    "_features_rest": (-0.35, 0.35),
    "_opacities": (-18.0, 1.5),
    "_scales": (-3.0, 0.4),
    "_quats": (-0.15, 0.15),
    "_means": (-0.25, 0.25),
}


def src_frames():
    """16 recorded photos, evenly spaced over the frames that are neither held out nor EVAL_T."""
    c = [t for t in range(100) if t not in HELD and t not in EVAL_T]
    return [c[round(i * (len(c) - 1) / 15)] for i in range(16)]


def fix_views():
    """(t, shift): the 16 fixed views the gradients use."""
    return [(t, s) for t in TRAIN_T for s in (-3.0, 3.0)]


def unseen_views():
    """(t, shift) of the unseen moments (no gradient ever used them)."""
    return [(t, s) for t in EVAL_T for s in (-3.0, 3.0)]


def hat(g, vis):
    """Normalised gradient: divided by the RMS over visible Gaussians, clipped at 3 RMS, zero where not visible."""
    import torch
    r = g[vis].pow(2).mean().sqrt().clamp_min(1e-12)
    out = (g / r).clamp(-3, 3)
    return torch.where(vis.view(-1, *([1] * (g.dim() - 1))), out, torch.zeros_like(out))


def save_img(x, path):
    from PIL import Image
    Image.fromarray((x.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)).save(path)


def swap(m, d):
    """Replace parameters of a module by tensors (possibly with a graph)."""
    for k, v in d.items():
        m._parameters.pop(k, None)
        m.__dict__[k] = v


def unswap(m, base):
    import torch
    for k, v in base.items():
        m.__dict__.pop(k, None)
        m.register_parameter(k, torch.nn.Parameter(v.clone(), requires_grad=False))


def open_scene(scene):
    sys.path.insert(0, GS)
    import holdout as train_holdout
    import scene as ds_scene
    if scene in VAL_S:
        train_holdout.apply_patch()
        run = f"{GS}/holdout_runs/hold/{scene}"
    else:
        assert scene in TRAIN_S, scene
        runs = glob.glob(f"{DS}/work_dirs/thesis_streetgs/*/{scene}-front-f000-099/checkpoint_final.pth")
        assert len(runs) == 1, runs
        run = os.path.dirname(runs[0])
    assert os.path.exists(f"{run}/checkpoint_final.pth"), run
    sc = ds_scene.StreetScene(run, cameras=(0,))
    if scene in VAL_S:  # the split of THIS process must be the one the run was trained with
        held = sorted(int(t) for t in sc.trainer.test_set_indices)
        assert held == HELD, ("the held-out frames are not 5, 15, ..., 95", held)
    return sc, run


class Views:
    """Renders of one open scene for losses and scores, and its Background model with swappable parameters."""

    def __init__(self, scene):
        import lpips
        import torch
        self.sc, self.run = open_scene(scene)
        self.bg = self.sc.trainer.models["Background"]
        rn = (self.sc.trainer.models.get("RigidNodes")
              if "RigidNodes" in getattr(self.sc.trainer, "gaussian_classes", ("RigidNodes",)) else None)
        self.rn = rn if (EDIT_RIGID and rn is not None and hasattr(rn, "point_ids") and len(rn._means) > 0) else None
        self.n_bg = len(self.bg._means)
        self.n_rn = len(self.rn._means) if self.rn is not None else 0
        self.scene = scene
        for m in self.sc.trainer.models.values():
            for p in m.parameters():
                p.requires_grad_(False)
        bg_base = {k: getattr(self.bg, k).detach().clone() for k in GROUPS}
        rn_base = {k: getattr(self.rn, k).detach().clone() for k in GROUPS} if self.rn is not None else None
        if CLEAN_SKY:
            import sky as clean_sky
            sky_f16, prune_mask, _ = clean_sky.load_or_build_sky_clean(
                scene, self.sc, self.bg._means, OUT, held_frames=HELD
            )
            sky_mod = self.sc.trainer.models["Sky"]
            sky_mod.base.data.copy_(sky_f16.to(sky_mod.base.device, dtype=sky_mod.base.dtype))
            bg_base["_opacities"] = bg_base["_opacities"].clamp(max=OPACITY_CAP)
            bg_base["_opacities"][prune_mask.to(bg_base["_opacities"].device)] = -20.0
            if rn_base is not None:
                rn_base["_opacities"] = rn_base["_opacities"].clamp(max=OPACITY_CAP)
        elif ASYMMETRIC_BOUNDS:
            bg_base["_opacities"] = bg_base["_opacities"].clamp(max=OPACITY_CAP)
            if rn_base is not None:
                rn_base["_opacities"] = rn_base["_opacities"].clamp(max=OPACITY_CAP)
        self.base = {
            k: (torch.cat([bg_base[k], rn_base[k]], dim=0) if rn_base is not None else bg_base[k])
            for k in GROUPS
        }
        if CLEAN_SKY or ASYMMETRIC_BOUNDS:
            self.restore()
        self.spat = lpips.LPIPS(net="vgg", spatial=True, verbose=False).cuda().eval().requires_grad_(False)
        self.fixed_cache, self.masks = {}, {}
        with torch.no_grad():  # frozen masks of the shifted views (from the unedited base): an edit must not choose its own pixels
            for v in fix_views() + unseen_views():
                self.shifted(v)
        c = [float(m.float().mean()) for m in self.masks.values()]
        print(f"{scene}: shifted views, share of pixels that count {min(c):.2f} to {max(c):.2f}; "
              f"BG={self.n_bg} Rigid={self.n_rn}", flush=True)

    def set_params(self, d):
        rn = getattr(self, "rn", None)
        if rn is not None:
            n_bg = self.n_bg
            swap(self.bg, {k: d[k][:n_bg] for k in GROUPS})
            swap(rn, {k: d[k][n_bg:] for k in GROUPS})
        else:
            swap(self.bg, {k: d[k] for k in GROUPS})

    def restore(self):
        rn = getattr(self, "rn", None)
        if rn is not None:
            n_bg = self.n_bg
            unswap(self.bg, {k: self.base[k][:n_bg] for k in GROUPS})
            unswap(rn, {k: self.base[k][n_bg:] for k in GROUPS})
        else:
            unswap(self.bg, self.base)

    def spatial_coords(self):
        """3D coordinates for voxel trees/grids: BG in world space, RigidNodes in disjoint 12 m object bays."""
        import torch
        rn = getattr(self, "rn", None)
        if rn is None:
            return self.base["_means"]
        bg_xyz = self.base["_means"][:self.n_bg]
        rn_local = self.base["_means"][self.n_bg:]
        ids = rn.point_ids[..., 0].to(bg_xyz.device)
        _, dense_ids = torch.unique(ids, return_inverse=True)
        cols = 5
        row = (dense_ids // cols).float()
        col = (dense_ids % cols).float()
        ox = bg_xyz[:, 0].max() + 12.0 + col * 12.0
        oy = bg_xyz[:, 1].min() + row * 12.0
        oz = bg_xyz[:, 2].min().expand_as(row)
        rn_xyz = rn_local + torch.stack([ox, oy, oz], dim=-1)
        return torch.cat([bg_xyz, rn_xyz], dim=0)

    def world_means_and_valid(self, cur_means=None):
        """World-space Gaussian centers and active mask for the frame most recently rendered by sc.render()."""
        import torch
        rn = getattr(self, "rn", None)
        means_src = self.base["_means"] if cur_means is None else cur_means
        if rn is None:
            return means_src, torch.ones(len(means_src), dtype=torch.bool, device=means_src.device)
        bg_xyz = means_src[:self.n_bg]
        rn_xyz = rn.transform_means(means_src[self.n_bg:])
        rn_valid = rn.get_pts_valid_mask().to(bg_xyz.device)
        valid = torch.cat([torch.ones(self.n_bg, dtype=torch.bool, device=bg_xyz.device), rn_valid], dim=0)
        return torch.cat([bg_xyz, rn_xyz], dim=0), valid

    def fixed(self, v):
        import torch
        from PIL import Image
        if v not in self.fixed_cache:
            p = f"{OUT}/{self.scene}/fixed_{vname(*v)}.png"
            self.fixed_cache[v] = torch.from_numpy(np.array(Image.open(p).convert("RGB"))).cuda().float() / 255
        return self.fixed_cache[v]

    def down(self, x):
        import torch.nn.functional as F
        return F.interpolate(x.permute(2, 0, 1)[None].float(), SIZE, mode="area")[0].permute(1, 2, 0)

    def shifted(self, v, grad=False):
        import torch
        import torch.nn.functional as F
        t, s = v
        o, img, cam = self.sc.render(self.sc.all_set, t, held_out=True, shift=s, grad=grad)
        assert (int(cam["cam_id"].flatten()[0]), int(img["frame_idx"].flatten()[0])) == (0, t)
        rgb = self.down(o["rgb"])
        if v not in self.masks:  # filled by __init__ from the unedited base, then frozen
            if EDIT_RIGID:
                self.masks[v] = torch.ones(rgb.shape[:2], dtype=torch.bool, device=rgb.device)
            else:
                self.masks[v] = F.max_pool2d((self.down(o["Dynamic_opacity"])[..., 0] > 0.05).float()[None, None], 9, 1, 4)[0, 0] == 0
        if getattr(self, "_capture_vgg", False):
            self._last_view = dict(
                depth=self.down(o["depth"].detach())[..., 0],
                opac=self.down(o["opacity"].detach())[..., 0],
                img=img,
                cam=cam,
                held=True,
                ok_px=self.masks[v],
            )
        return rgb, self.masks[v]

    def photo(self, t, held_out, grad=False):
        """A recorded front photo. held_out=True: mean appearance, no CamPose (an unseen view); False: the run's own per-image settings."""
        import torch
        o, img, cam = self.sc.render(self.sc.train_set, t, held_out=held_out, grad=grad)
        assert (int(cam["cam_id"].flatten()[0]), int(img["frame_idx"].flatten()[0])) == (0, t)
        if EDIT_RIGID:
            base_mask = (img["human_masks"] < 0.5) if "human_masks" in img else torch.ones_like(img["dynamic_masks"], dtype=torch.bool)
        else:
            base_mask = img["dynamic_masks"] < 0.5
        mask = base_mask if PHOTO_INCLUDE_SKY else (base_mask & (img["sky_masks"] < 0.5))
        ok = self.down(mask.float()[..., None])[..., 0] > 0.99
        if getattr(self, "_capture_vgg", False):
            self._last_view = dict(
                depth=self.down(o["depth"].detach())[..., 0],
                opac=self.down(o["opacity"].detach())[..., 0],
                img=img,
                cam=cam,
                held=held_out,
                ok_px=ok,
            )
        return self.down(o["rgb"]), self.down(img["pixels"]), ok

    def photo_loss(self, x, y, m):
        import torch
        from pytorch_msssim import ssim
        c = lambda z: z.permute(2, 0, 1)[None]
        x = torch.where(m[..., None], x, y)
        l1 = ((x - y).abs().mean(-1) * m).sum() / m.sum().clamp_min(1)
        if getattr(self, "_capture_vgg", False) and hasattr(self, "spat"):
            captured = []
            hook = self.spat.net.slice2.register_forward_hook(
                lambda _mod, _inp, out: captured.append(out[0].detach())
            )
            try:
                lp = self.spat(c(x) * 2 - 1, c(y) * 2 - 1)[0, 0][m].mean()
            finally:
                hook.remove()
            if len(captured) != 2:
                raise RuntimeError(f"Expected 2 VGG slice2 calls inside LPIPS, got {len(captured)}")
            self._last_vgg_diff = captured[1] - captured[0]  # target - render, (128, h, w)
        else:
            lp = self.spat(c(x) * 2 - 1, c(y) * 2 - 1)[0, 0][m].mean()
        return 0.8 * l1 + 0.2 * (1 - ssim(c(x), c(y), data_range=1.0)) + W_LPIPS * lp

    def grads(self, views, photos):
        """Gradient of the photo loss over views / photos w.r.t. the Background groups, accumulated one view at a time."""
        import torch
        p = {k: self.base[k].clone().requires_grad_(True) for k in GROUPS}
        self.set_params(p)
        for v in views:
            x, m = self.shifted(v, grad=True)
            (self.photo_loss(x, self.fixed(v), m) / len(views)).backward()
        for t in photos:
            x, y, m = self.photo(t, held_out=False, grad=True)
            (self.photo_loss(x, y, m) / len(photos)).backward()
        g = {k: (p[k].grad if p[k].grad is not None else torch.zeros_like(p[k])).detach().clone() for k in GROUPS}
        self.restore()
        return g

    def evidence(self):
        """(hat_src, hat_fix) per group; visible = the Gaussian got a gradient in some group from some view."""
        import torch
        gs, gf = self.grads([], src_frames()), self.grads(fix_views(), [])
        for d in (gs, gf):
            for k, g in d.items():
                assert torch.isfinite(g).all() and g.abs().sum() > 0, (k, "gradient missing or not finite")
        vis = torch.zeros(len(self.base["_opacities"]), dtype=torch.bool, device="cuda")
        for d in (gs, gf):
            for g in d.values():
                vis |= g.flatten(1).abs().sum(1) > 0
        assert vis.any()
        return {k: (hat(gs[k], vis), hat(gf[k], vis)) for k in GROUPS}, float(vis.float().mean())


def prep(scene):
    import torch
    import torch.nn.functional as F
    from cv2 import IMREAD_UNCHANGED, imread
    from PIL import Image
    sys.path.insert(0, DL)
    from export import convert
    sc, run = open_scene(scene)
    down, save = down_hw, save_png
    os.makedirs(f"{OUT}/{scene}", exist_ok=True)
    root = f"{OUT}/lidar_root/{scene}/lidar_cond/v2_src0_ds2_f0-100"
    meta = json.load(open(f"{root}/meta.json"))
    assert meta["src_cams"] == [0] and (scene not in VAL_S or meta["hold"] == HELD), "LiDAR colours from held-out photos"
    err = {"right": [], "zero": [], "flipped": []}
    with torch.no_grad():
        for t, s in fix_views() + unseen_views():
            o, img, cam = sc.render(sc.all_set, t, held_out=True, shift=s)
            assert (int(cam["cam_id"].flatten()[0]), int(img["frame_idx"].flatten()[0])) == (0, t)
            save(down(o["rgb"], (640, 960)), f"{OUT}/{scene}/render_{vname(t, s)}.png")
            save(down(img["pixels"], (640, 960)), f"{OUT}/{scene}/ref_{t:03d}.png")
            n = f"{t:03d}_0_shift{s:+g}"
            rgb, dep, _ = convert(f"{root}/{n}.png", f"{root}/{n}_depth.png")
            Image.fromarray(rgb).save(f"{OUT}/{scene}/lidar_{vname(t, s)}.png")
            Image.fromarray(dep).save(f"{OUT}/{scene}/depth_{vname(t, s)}.png")
            if t in (18, 30, 60, 78):  # alignment of the LiDAR image with its own shift (pooled below; a single view can be broken by floaters)
                z = torch.from_numpy(imread(f"{root}/{n}_depth.png", IMREAD_UNCHANGED).astype(np.float32) / 100).cuda()
                for k, sh in (("right", s), ("zero", 0.0), ("flipped", -s)):
                    o, _, _ = sc.render(sc.all_set, t, held_out=True, shift=sh)
                    d, op = (F.interpolate(o[q].reshape(1, 1, *o["opacity"].shape[:2]).float(), z.shape, mode="nearest-exact")[0, 0] for q in ("depth", "opacity"))
                    m = (z > 1) & (op > 0.9) & (d > 1)
                    err[k].append(float((z[m] / d[m] - 1).abs().median()))
                print(f"{scene} t={t} shift={s:+g}: LiDAR depth error {err['right'][-1]:.3f} (no shift {err['zero'][-1]:.3f}, flipped {err['flipped'][-1]:.3f})")
        med = {k: float(np.median(v)) for k, v in err.items()}
        print(scene, "pooled LiDAR depth error (median over the views)", {k: round(v, 3) for k, v in med.items()})
        assert med["right"] < med["zero"] and med["right"] < med["flipped"], "the LiDAR images don't fit their shifts"
    print(scene, "prepared", len(fix_views()) + len(unseen_views()), "views from", run)


def fix(scene):
    import torch
    from PIL import Image
    sys.path.insert(0, DL)
    import difix as D
    r = json.load(open(paths.difix_run_json()))
    assert r["done"] and r["args"]["views"] == 4, r["args"]
    net = D.DifixFT(views=4).cuda().eval()
    net.load_saved(paths.difix_weights())
    b = f"{OUT}/{scene}"
    for t, s in fix_views() + unseen_views():
        v = vname(t, s)
        it = dict(image=f"{b}/render_{v}.png", ref_image=f"{b}/ref_{t:03d}.png", target_image=f"{b}/ref_{t:03d}.png", lidar_image=f"{b}/lidar_{v}.png",
                  depth_image=f"{b}/depth_{v}.png")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(D.Pairs([it], 4)[0]["x"][None].cuda(), sample=False)[0].float()
        assert torch.isfinite(o).all(), (t, s)
        Image.fromarray(((o / 2 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(f"{b}/fixed_{v}.png")
    print(scene, "fixed", len(fix_views()) + len(unseen_views()), "views with Run 2")


def grad(scene):
    import torch
    W = Views(scene)
    e, seen = W.evidence()
    torch.save({k: (a.cpu(), b.cpu()) for k, (a, b) in e.items()}, f"{OUT}/{scene}/evidence.pt")
    with torch.no_grad():  # to look at: render, fixed image, and what counts (green tint = counted)
        rows = []
        for v in [(30, -3.0), (30, 3.0), (66, 3.0)]:
            x, m = W.shifted(v)
            y = torch.where(m[..., None], x * 0.6 + torch.tensor([0, 0.4, 0], device="cuda"), x)
            rows.append(torch.cat([x, W.fixed(v), y], 1))
        save_img(torch.cat(rows), f"{OUT}/{scene}/mask_check.png")
    print(scene, "evidence ready; visible share", round(seen, 3), "Gaussians", len(W.base["_opacities"]))


def score(W):
    """Held-out photos: PSNR over static pixels and LPIPS; LPIPS to Run 2's fixed views at used and unseen moments."""
    import torch
    c = lambda z: z.permute(2, 0, 1)[None] * 2 - 1
    with torch.no_grad():
        e = n = l = 0.0
        for t in HELD:
            x, y, m = W.photo(t, held_out=True)
            e += float(((x - y) ** 2).mean(-1)[m].sum())
            n += int(m.sum())
            assert m.any(), t
            l += float(W.spat(c(torch.where(m[..., None], x, y)), c(y))[0, 0][m].mean())
        d = {}
        for tag, vs in (("used", fix_views()), ("unseen", unseen_views())):
            v = []
            for k in vs:
                r, m = W.shifted(k)
                assert m.any(), k
                r = torch.where(m[..., None], r, W.fixed(k))
                v.append(float(W.spat(c(r), c(W.fixed(k)))[0, 0][m].mean()))
            d[tag] = float(np.mean(v))
            if tag == "unseen":  # per moment, both shifts averaged (reported)
                d["moments"] = [float(np.mean(v[2 * i:2 * i + 2])) for i in range(len(vs) // 2)]
    return dict(psnr=float(-10 * np.log10(e / n)), lpips=l / len(HELD), used=d["used"], unseen=d["unseen"], moments=d["moments"])
