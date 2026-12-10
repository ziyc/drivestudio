"""Per-scene ENet inputs on the dense views, in five 20-frame windows (first built in Stage 20, s20_enet.py).
Dense views: frames minus withheld 5..95, EVAL_T 12..96 and VOTE_T 21/57/87 = 79 photos + 158 shifted views (+-3 m) per scene.
Inputs per Gaussian: the push signals (plain.features, 126 channels) plus 74 extra channels, zero unless the arm's mode uses them:
per source (photos / Run 2 views) a frozen VGG16 relu2_2 descriptor of target minus render, projected 128 -> 32 (seed 0) and lifted
onto the Gaussians the view sees (in frame, opacity > 0.5, depth within 5%, static, not sky), and pose features (valid-view fraction,
mean distance / 50 m, mean viewing direction in the camera frame).
  prep, fix, feat                 render the dense views; Run 2 targets (.venv_difix); the window features
  lift, LiveLift                  project image descriptors onto the Gaussians
  load20, LightFrames, slim20, resident20   the cached windows and compact frames (~8 GB per scene otherwise)
  make, step_loss                 an arm's network; the photos + Run 2 loss through the leaf chain"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
import plain as E  # noqa: E402  (held-out bases, groups incl. positions, step18 paths)
import sparse as N  # noqa: E402  (windows, SpUNet, voxels)
from plain import GROUPS, GS, HELD, OUT, W_NOVEL, vname  # noqa: E402  (GS: read by eval.py as D.GS)

S = E.S
VOTE_T = (21, 57, 87)
ALLOW = [t for t in range(100) if t not in HELD and t not in S.EVAL_T and t not in VOTE_T]
DENSE = [(t, s) for t in ALLOW for s in (-3.0, 3.0)]
NBASE, NEXTRA, DESC = 126, 74, 32


def feat20_stem():
    """Feature cache stem; separates full-fix, sky-inclusive, and legacy Stage 20 caches."""
    if S.CLEAN_SKY or S.EDIT_RIGID or S.ASYMMETRIC_BOUNDS:
        return "feat20_full"
    return "feat20_sky" if S.PHOTO_INCLUDE_SKY else "feat20"


def win(w):
    """(shifted views, photo frames) of window w, from the dense allowlist."""
    a, b = N.WINDOWS[w]
    return [v for v in DENSE if a <= v[0] < b], [t for t in ALLOW if a <= t < b]


def fixed_nocache(self, v):
    """Run 2 image of a view, read from disk each time (158 per scene would not fit in RAM as float images)."""
    import torch
    from PIL import Image
    return torch.from_numpy(np.array(Image.open(f"{OUT}/{self.scene}/fixed_{vname(*v)}.png").convert("RGB"))).cuda().float() / 255


S.Views.fixed = fixed_nocache


# ---- inputs for the extra moments ----
def prep(scene):
    import torch
    sys.path.insert(0, E.S.DL)
    from export import convert
    from PIL import Image
    down, save = S.down_hw, S.save_png
    sc, run = E.open_held(scene)
    root = f"{OUT}/lidar_root/{scene}/lidar_cond/v2_src0_ds2_f0-100"
    meta = json.load(open(f"{root}/meta.json"))
    assert meta["src_cams"] == [0] and meta["hold"] == HELD, "LiDAR colours from held-out photos"
    n = 0
    with torch.no_grad():
        for t, s in DENSE:
            v = vname(t, s)
            if os.path.exists(f"{OUT}/{scene}/render_{v}.png") and os.path.exists(f"{OUT}/{scene}/lidar_{v}.png"):
                continue
            o, img, cam = sc.render(sc.all_set, t, held_out=True, shift=s)
            assert (int(cam["cam_id"].flatten()[0]), int(img["frame_idx"].flatten()[0])) == (0, t)
            save(down(o["rgb"], (640, 960)), f"{OUT}/{scene}/render_{v}.png")
            save(down(img["pixels"], (640, 960)), f"{OUT}/{scene}/ref_{t:03d}.png")  # the fixer's reference: the same moment's photo
            nm = f"{t:03d}_0_shift{s:+g}"
            rgb, dep, _ = convert(f"{root}/{nm}.png", f"{root}/{nm}_depth.png")
            Image.fromarray(rgb).save(f"{OUT}/{scene}/lidar_{v}.png")
            Image.fromarray(dep).save(f"{OUT}/{scene}/depth_{v}.png")
            n += 1
    print(scene, "prepared", n, "new shifted views;", len(DENSE), "dense views in total", flush=True)


def fix(scene):
    import torch
    from PIL import Image
    sys.path.insert(0, E.S.DL)
    import difix as D
    r = json.load(open(paths.difix_run_json()))
    assert r["done"] and r["args"]["views"] == 4, r["args"]
    net = D.DifixFT(views=4).cuda().eval()
    net.load_saved(paths.difix_weights())
    b, n = f"{OUT}/{scene}", 0
    for t, s in DENSE:
        v = vname(t, s)
        if os.path.exists(f"{b}/fixed_{v}.png"):
            continue
        it = dict(image=f"{b}/render_{v}.png", ref_image=f"{b}/ref_{t:03d}.png", target_image=f"{b}/ref_{t:03d}.png", lidar_image=f"{b}/lidar_{v}.png",
                  depth_image=f"{b}/depth_{v}.png")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(D.Pairs([it], 4)[0]["x"][None].cuda(), sample=False)[0].float()
        assert torch.isfinite(o).all(), (t, s)
        Image.fromarray(((o / 2 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(f"{b}/fixed_{v}.png")
        n += 1
    print(scene, "Run 2 made", n, "new fixed views", flush=True)


# ---- B's extra inputs ----
_VGG_PROJ_CACHE = {}


def vgg_proj(device):
    """Fixed seed-0 random projection (128 -> DESC), identical to feat()."""
    import torch
    dev = torch.device(device)
    key = (dev.type, dev.index)
    if key not in _VGG_PROJ_CACHE:
        _VGG_PROJ_CACHE[key] = (
            torch.randn(128, DESC, generator=torch.Generator().manual_seed(0)).to(dev) / 128 ** 0.5
        )
    return _VGG_PROJ_CACHE[key]


def vgg_desc(W, target, render, P):
    """Frozen VGG16 relu2_2 of target minus render (LPIPS backbone and scaling), projected 128 -> DESC: (DESC, h, w)."""
    import torch
    with torch.no_grad():
        f = lambda z: W.spat.net.forward(W.spat.scaling_layer(z.permute(2, 0, 1)[None] * 2 - 1))[1][0]
        d = f(target) - f(render)  # (128, h, w)
        return torch.einsum("chw,cd->dhw", d, P)


def lift(W, views, photos, P, overlay=None):
    """Per Gaussian, per source: pooled descriptor (DESC), valid-view fraction, mean distance / 50 m, mean viewing direction (3)."""
    import torch
    dev = W.base["_means"].device
    n = len(W.base["_means"])
    out = []
    for src, items in (("photos", photos), ("run2", views)):
        acc = torch.zeros(n, DESC, device=dev)
        cnt, dist, dirs = torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.zeros(n, 3, device=dev)
        for it in items:
            with torch.no_grad():
                if src == "photos":  # the fitted photo render (per-image appearance, CamPose) as in the photo loss
                    held = False
                    o, img, cam = W.sc.render(W.sc.train_set, it, held_out=held)
                    target = W.down(img["pixels"])
                    if S.EDIT_RIGID:
                        base_mask = (img["human_masks"] < 0.5) if "human_masks" in img else torch.ones_like(img["dynamic_masks"], dtype=torch.bool)
                    else:
                        base_mask = img["dynamic_masks"] < 0.5
                    mask = base_mask if S.PHOTO_INCLUDE_SKY else (base_mask & (img["sky_masks"] < 0.5))
                    ok_px = W.down(mask.float()[..., None])[..., 0] > 0.99
                else:
                    held = True
                    o, img, cam = W.sc.render(W.sc.all_set, it[0], held_out=held, shift=it[1])
                    target, ok_px = W.fixed(it), W.masks[it]
                means, pts_valid = W.world_means_and_valid()
                render, depth = W.down(o["rgb"]), W.down(o["depth"])[..., 0]
                opac = W.down(o["opacity"])[..., 0]
                desc = vgg_desc(W, target, render, P)
                # the camera the rasterizer used: CamPose-refined for photos, unchanged (shifted) for novel views
                c2w = W.sc.trainer.process_camera(cam, image_ids=img["img_idx"].flatten()[0], novel_view=held).camtoworlds.reshape(4, 4).float()
                K = cam["intrinsics"].reshape(3, 3).float()
                H0, W0 = int(cam["height"]), int(cam["width"])
                xc = (means - c2w[:3, 3]) @ c2w[:3, :3]  # world -> camera (OpenCV)
                z = xc[:, 2]
                u = K[0, 0] * xc[:, 0] / z.clamp_min(1e-3) + K[0, 2]  # pixel-edge coordinates (get_rays: pixel index + 0.5)
                v = K[1, 1] * xc[:, 1] / z.clamp_min(1e-3) + K[1, 2]
                sh, sw = depth.shape
                ui, vi = torch.floor(u * sw / W0).long(), torch.floor(v * sh / H0).long()
                ok = pts_valid & (z > 0.1) & (ui >= 0) & (ui < sw) & (vi >= 0) & (vi < sh)
                uc, vc = ui.clamp(0, sw - 1), vi.clamp(0, sh - 1)
                ok &= (opac[vc, uc] > 0.5) & ok_px[vc, uc] & ((depth[vc, uc] - z).abs() < 0.05 * z)
                fh, fw = desc.shape[1:]
                acc[ok] += desc[:, (vc[ok] * fh) // sh, (uc[ok] * fw) // sw].T
                cnt += ok.float()
                dist += torch.where(ok, xc.norm(dim=1), torch.zeros_like(z))
                dirs += torch.where(ok[:, None], xc / xc.norm(dim=1, keepdim=True).clamp_min(1e-6), torch.zeros_like(xc))
                if overlay is not None and it == (views[0] if src == "run2" else photos[0]) and ok.any():  # one corrected photo, one shifted view
                    pick = ok.nonzero()[:, 0][torch.randperm(int(ok.sum()), generator=torch.Generator().manual_seed(0))[:3000].to(ok.device)]
                    img_o = render.clone()
                    img_o[vc[pick], uc[pick]] = torch.tensor([1.0, 0.0, 0.0], device=img_o.device)
                    S.save_img(torch.cat([render, img_o], 1), overlay.replace(".png", f"_{src}.png"))
        c = cnt.clamp_min(1)[:, None]
        out += [acc / c, (cnt / len(items))[:, None], (dist / cnt.clamp_min(1) / 50)[:, None], dirs / c]
    x = torch.cat(out, 1)
    assert x.shape[1] == NEXTRA and torch.isfinite(x).all()
    return x


class LiveLift:
    """Fused per-view Stage 20 extra-feature accumulator reusing renders & VGG relu2_2 from photo_loss."""

    def __init__(self, n, device):
        import torch
        self.P = vgg_proj(device)
        self.bufs = {
            src: dict(
                acc=torch.zeros(n, DESC, device=device),
                cnt=torch.zeros(n, device=device),
                dist=torch.zeros(n, device=device),
                dirs=torch.zeros(n, 3, device=device),
                items=0,
            )
            for src in ("photos", "run2")
        }

    def add(self, src, W, cur_means):
        import torch
        view = getattr(W, "_last_view", None)
        vgg_diff = getattr(W, "_last_vgg_diff", None)
        if view is None or vgg_diff is None:
            raise RuntimeError("LiveLift.add requires W._last_view and W._last_vgg_diff from photo_loss")
        b = self.bufs[src]
        b["items"] += 1
        with torch.no_grad():
            desc = torch.einsum("chw,cd->dhw", vgg_diff, self.P)
            means, pts_valid = W.world_means_and_valid(cur_means)
            depth, opac, ok_px = view["depth"], view["opac"], view["ok_px"]
            img, cam, held = view["img"], view["cam"], view["held"]
            c2w = W.sc.trainer.process_camera(
                cam, image_ids=img["img_idx"].flatten()[0], novel_view=held
            ).camtoworlds.reshape(4, 4).float()
            K = cam["intrinsics"].reshape(3, 3).float()
            H0, W0 = int(cam["height"]), int(cam["width"])
            xc = (means - c2w[:3, 3]) @ c2w[:3, :3]
            z = xc[:, 2]
            u = K[0, 0] * xc[:, 0] / z.clamp_min(1e-3) + K[0, 2]
            v = K[1, 1] * xc[:, 1] / z.clamp_min(1e-3) + K[1, 2]
            sh, sw = depth.shape
            ui, vi = torch.floor(u * sw / W0).long(), torch.floor(v * sh / H0).long()
            ok = pts_valid & (z > 0.1) & (ui >= 0) & (ui < sw) & (vi >= 0) & (vi < sh)
            uc, vc = ui.clamp(0, sw - 1), vi.clamp(0, sh - 1)
            ok &= (opac[vc, uc] > 0.5) & ok_px[vc, uc] & ((depth[vc, uc] - z).abs() < 0.05 * z)
            fh, fw = desc.shape[1:]
            b["acc"][ok] += desc[:, (vc[ok] * fh) // sh, (uc[ok] * fw) // sw].T
            b["cnt"] += ok.float()
            b["dist"] += torch.where(ok, xc.norm(dim=1), torch.zeros_like(z))
            b["dirs"] += torch.where(ok[:, None], xc / xc.norm(dim=1, keepdim=True).clamp_min(1e-6), torch.zeros_like(xc))
        W._last_view = None
        W._last_vgg_diff = None

    def finalize(self, dtype):
        import torch
        out = []
        for src in ("photos", "run2"):
            b = self.bufs[src]
            c = b["cnt"].clamp_min(1)[:, None]
            denom = max(b["items"], 1)
            out += [
                b["acc"] / c,
                (b["cnt"] / denom)[:, None],
                (b["dist"] / b["cnt"].clamp_min(1) / 50)[:, None],
                b["dirs"] / c,
            ]
        x = torch.cat(out, 1).to(dtype)
        if x.shape[1] != NEXTRA or not torch.isfinite(x).all():
            raise FloatingPointError("Nonfinite live lifted extra features")
        return x


def feat(scene):
    import torch
    W = S.Views(scene)
    with torch.no_grad():
        for v in DENSE:  # masks of every dense view frozen from the unedited base, before anything else
            W.shifted(v)
    P = torch.randn(128, DESC, generator=torch.Generator().manual_seed(0)).cuda() / 128 ** 0.5
    wins, meta = [], []
    for w in range(len(N.WINDOWS)):
        t0 = time.time()
        views, photos = win(w)
        gs, gf = W.grads([], photos), W.grads(views, [])
        seen = torch.zeros(len(W.base["_opacities"]), dtype=torch.bool, device="cuda")
        for d in (gs, gf):
            for k, g in d.items():
                assert torch.isfinite(g).all(), (scene, w, k)
                seen |= g.flatten(1).abs().sum(1) > 0
        xb = E.features(W.base, gs, gf, seen)
        ov_tag = "overlay20_full" if (S.CLEAN_SKY or S.EDIT_RIGID or S.ASYMMETRIC_BOUNDS) else ("overlay20_sky" if S.PHOTO_INCLUDE_SKY else "overlay20")
        xe = lift(W, views, photos, P, overlay=f"{OUT}/{scene}/{ov_tag}_w{w}.png" if w == 0 else None)
        assert xb.shape[1] == NBASE and torch.isfinite(xb).all()
        wins.append(dict(xb=xb.half().cpu(), xe=xe.half().cpu(), seen=seen.cpu()))
        meta.append(dict(window=N.WINDOWS[w], photos=len(photos), views=len(views), seen=float(seen.float().mean()), seconds=time.time() - t0,
                         photo_valid=float((xe[:, DESC] > 0).float().mean()), run2_valid=float((xe[:, NEXTRA // 2 + DESC] > 0).float().mean())))
        print(scene, meta[-1], flush=True)
    stem = feat20_stem()
    include_sky = bool(S.PHOTO_INCLUDE_SKY)
    clean_sky = bool(S.CLEAN_SKY)
    edit_rigid = bool(S.EDIT_RIGID)
    n_total = len(W.base["_opacities"])
    pt_tmp = f"{OUT}/{scene}/{stem}.pt.tmp"
    torch.save(dict(version=20, photo_include_sky=include_sky, clean_sky=clean_sky, edit_rigid=edit_rigid,
                    gaussians=n_total, n_bg=W.n_bg, n_rn=W.n_rn, groups=GROUPS, windows=wins), pt_tmp)
    os.replace(pt_tmp, f"{OUT}/{scene}/{stem}.pt")
    json_tmp = f"{OUT}/{scene}/{stem}.json.tmp"
    with open(json_tmp, "w") as f_out:
        json.dump(dict(version=20, photo_include_sky=include_sky, clean_sky=clean_sky, edit_rigid=edit_rigid,
                       gaussians=n_total, n_bg=W.n_bg, n_rn=W.n_rn, allow=ALLOW, windows=meta), f_out, indent=1, allow_nan=False)
    os.replace(json_tmp, f"{OUT}/{scene}/{stem}.json")


def load20(scene, *, mmap=False):
    import torch
    stem = feat20_stem()
    f = torch.load(f"{OUT}/{scene}/{stem}.pt", mmap=mmap)
    assert (f["version"] == 20 and bool(f.get("photo_include_sky", False)) == bool(S.PHOTO_INCLUDE_SKY)
            and bool(f.get("clean_sky", False)) == bool(S.CLEAN_SKY)
            and bool(f.get("edit_rigid", False)) == bool(S.EDIT_RIGID)
            and tuple(f["groups"]) == GROUPS and len(f["windows"]) == 5), (scene, f"stale {stem} features")
    return f["windows"]


# ---- compact parked frames (dense views would need ~8 GB per scene otherwise) ----
class LightFrames:
    """Frames packed losslessly; the rays (origins, viewdirs, direction_norm) are rebuilt with DriveStudio's own get_rays."""

    def __init__(self, split, frames, ds, pixels):
        base_drop = tuple(k for k in E.DROP if not (pixels and S.EDIT_RIGID and k == "human_masks"))
        drop = ("origins", "viewdirs", "direction_norm") + base_drop + (() if pixels else ("pixels", "sky_masks", "dynamic_masks", "egocar_masks"))
        self.d = {}
        for t in frames:
            img, cam = split.get_image(t, ds)
            self.d[t] = ({k: E.pack(v) for k, v in img.items() if k not in drop}, {k: E.pack(v) for k, v in cam.items()})

    def get_image(self, i, ds):
        import torch
        from datasets.base.pixel_source import get_rays
        img, cam = ({k: E.unpack(p) for k, p in x.items()} for x in self.d[i])
        H, W = int(cam["height"]), int(cam["width"])
        x, y = torch.meshgrid(torch.arange(W), torch.arange(H), indexing="xy")
        o, vd, dn = get_rays(x.flatten(), y.flatten(), cam["camera_to_world"], cam["intrinsics"])
        img["origins"], img["viewdirs"], img["direction_norm"] = o.reshape(H, W, 3), vd.reshape(H, W, 3), dn.reshape(H, W, 1)
        return img, cam


def slim20(W):
    """Keep the 79 photo frames (with pixels and masks) and the 79 view moments (camera only); renders must stay identical."""
    import gc
    import torch
    import datasets.base.pixel_source as P
    ds = W.sc.trainer._get_downscale_factor()
    t, v = ALLOW[1], DENSE[3]
    with torch.no_grad():
        a0, b0 = W.shifted(v)[0].clone(), [x.clone() for x in W.photo(t, held_out=False)]
        img0 = W.sc.all_set.get_image(v[0], ds)[0]
    W.sc.train_set = LightFrames(W.sc.train_set, ALLOW, ds, pixels=True)
    W.sc.all_set = LightFrames(W.sc.all_set, ALLOW, ds, pixels=False)
    img1 = W.sc.all_set.get_image(v[0], ds)[0]
    assert all(torch.equal(img0[k], img1[k]) for k in ("origins", "viewdirs", "direction_norm")), "rebuilt rays must be identical"
    P.ScenePixelSource.camera_data.clear()
    gc.collect()
    with torch.no_grad():
        assert torch.equal(W.shifted(v)[0], a0), "a slimmed scene must render a shifted view identically"
        assert all(torch.equal(a, b) for a, b in zip(W.photo(t, held_out=False), b0)), "render, photo and mask must stay identical"


def resident20(scenes, max_gb=70, *, mmap_windows=False):
    import torch
    Ws, F, Fw = {}, {}, {}
    stem = feat20_stem()
    for s in scenes:
        meta_p = f"{OUT}/{s}/{stem}.json"
        if os.path.exists(meta_p) and "gaussians" in json.load(open(meta_p)):
            n_est = json.load(open(meta_p))["gaussians"]
        else:
            n_est = int(json.load(open(f"{OUT}/{s}/feat.json"))["gaussians"] * (1.35 if S.EDIT_RIGID else 1.0))
        need = 2.005 * n_est / 1e6 + 6  # the window cache + the parked scene, budgeted first
        assert E.rss_gb() + need < max_gb, (s, "loading this scene would approach the user's memory cap", E.rss_gb(), need)
        Ws[s] = S.Views(s)
        F[s] = dict(tree=E.build_tree(Ws[s].spatial_coords())) if S.EDIT_RIGID else E.load_feat(s)
        with torch.no_grad():
            for v in DENSE:
                Ws[s].shifted(v)  # masks frozen from the unedited base
        slim20(Ws[s])
        E.move(Ws[s], F[s], "cpu")
        Fw[s] = load20(s, mmap=mmap_windows)
        torch.cuda.empty_cache()
        cache = sum(t.numel() * t.element_size() for w in Fw[s] for t in w.values()) / 1e9
        print(f"{s} parked; window cache {cache:.2f} GB; process RAM {E.rss_gb():.1f} GB", flush=True)
        assert E.rss_gb() < max_gb, (s, "process RAM near the user's memory cap", E.rss_gb())
    return Ws, F, Fw


# ---- networks, inputs, loss ----
def make(arm):
    """Input width 200 in A and B (B's extras zero in A); the shared width setting is restored at once (stage 18 caches stay 126)."""
    old = E.NIN, N.NIN
    E.NIN = N.NIN = NBASE + NEXTRA
    time_cond = bool(S.STEP_SUPERVISION)
    try:
        return E.make_net(64, time_cond=time_cond) if arm[0] == "p" else N.make_spunet(time_cond=time_cond)
    finally:
        E.NIN, N.NIN = old


def step_loss(W, d, views, photos):
    """The stage 17 loss: each source averaged over its own draws, Run 2 weight 0.5 (leaf chain)."""
    import torch
    leaf = {k: d[k].detach().requires_grad_(True) for k in GROUPS}
    tot = {"run2": 0.0, "photos": 0.0}
    for v in views:
        W.set_params({k: W.base[k] + leaf[k] for k in GROUPS})
        x, m = W.shifted(v, grad=True)
        L = W_NOVEL * W.photo_loss(x, W.fixed(v), m) / len(views)
        L.backward()
        tot["run2"] += float(L)
    for t in photos:
        W.set_params({k: W.base[k] + leaf[k] for k in GROUPS})
        x, y, m = W.photo(t, held_out=False, grad=True)
        L = W.photo_loss(x, y, m) / len(photos)
        L.backward()
        tot["photos"] += float(L)
    W.restore()
    torch.autograd.backward([d[k] for k in GROUPS], [leaf[k].grad for k in GROUPS])
    return tot
