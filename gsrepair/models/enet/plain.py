"""ENet core shared by both architectures (first built as the Stage 18 pilot, s18_enet.py).
Importing it patches views.py for gsrepair: every base is a held-out rebuild (open_held; front photos 5, 15, ..., 95 withheld,
`holdout_runs/hold/<scene>`), positions are editable (GROUPS gains `_means`), and per-scene files live in step18/.
  build_tree, make_net        nested voxel levels over the Gaussians; the plain U-Net (the `p` arms)
  features, gradients, feat   per-Gaussian push-signal inputs from the photo and Run 2 gradients, and their cache (load_feat)
  group_bounds, edit          network output -> bounded per-Gaussian parameter changes (zero where a Gaussian got no gradient)
  move, rss_gb, pack, unpack  one scene on the GPU at a time; process RAM; lossless frame packing"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import views as S  # noqa: E402
from views import B, GS, HELD, W_NOVEL, fix_views, hat, src_frames, vname  # noqa: E402  (W_NOVEL: re-exported to features)

TRAIN = ("000", "065", "099", "290", "446", "455", "535", "547", "563", "657")
VAL, TEST = ("258", "724", "775"), ("007", "267", "416", "432", "567")
ALL = TRAIN + VAL + TEST
OUT = f"{GS}/step18"
GROUPS = S.GROUPS + ("_means",)  # positions editable (amendment); Background only
B["_means"] = float("inf")  # NO position limit (the user: "Maybe just set not limit first"); B is s16's dict, so s16 sees it too
POS_SCALE = 0.05  # metres per unit of the network's linear position output (it starts at 0); not a limit
POS_BOUND = None  # stage 18b (validation-only follow-up): positions 0.05 m x tanh(output) per coordinate; set by `train b` / `select_b`
S.OUT, S.VAL_S, S.GROUPS = OUT, ALL, GROUPS  # s16's views, fixes, LiDAR hold check and editable groups, read at call time
SIZES = {"_features_dc": 3, "_features_rest": 45, "_opacities": 1, "_scales": 3, "_quats": 4, "_means": 3}
assert tuple(SIZES) == GROUPS
NOUT, NIN = sum(SIZES.values()), 8 + 2 * sum(SIZES.values())  # 59, 126
VOX0, LEVELS = 0.2, 5  # level-0 voxel in metres (0.2, 0.4, ..., 3.2 m), frozen
STEPS, LR_NET, FEAT_VERSION = 2000, 1e-3, 2


def open_held(scene):
    """Every stage-18 base is a held-out rebuild; the split of this process must be the one it was trained with."""
    import scene as ds_scene
    import holdout as train_holdout
    train_holdout.apply_patch()
    run = f"{GS}/holdout_runs/hold/{scene}"
    assert scene in ALL and os.path.exists(f"{run}/checkpoint_final.pth"), run
    sc = ds_scene.StreetScene(run, cameras=(0,))
    held = sorted(int(t) for t in sc.trainer.test_set_indices)
    assert held == HELD, (scene, "held-out frames", held)
    return sc, run


S.open_scene = open_held


# ---- network (the plain-torch U-Net of euvs_labels/learn_edit.py; a new 59-output head, absolute voxel size) ----
def build_tree(xyz, vox=VOX0, levels=LEVELS):
    """Nested voxel levels (size vox, doubling): Gaussian -> level-0 voxel, each voxel -> its parent voxel."""
    import torch
    key = torch.floor(xyz / vox).long()
    invs = []
    for _ in range(levels):
        invs.append(torch.unique(key, dim=0, return_inverse=True)[1])
        key = torch.div(key, 2, rounding_mode="floor")
    sizes = [int(i.max()) + 1 for i in invs]
    parents = []
    for lv in range(levels - 1):
        p = torch.empty(sizes[lv], dtype=torch.long, device=xyz.device)
        p[invs[lv]] = invs[lv + 1]
        parents.append(p)
    return invs[0], parents, sizes


def timestep_encoding(progress, dim=16, device="cpu", dtype=None):
    """Sinusoidal positional encoding of normalized rollout progress in [0, 1) (G3R Sec. 0.A.3)."""
    import math
    import torch
    if dim % 2 != 0:
        raise ValueError(f"timestep_encoding dim must be even, got {dim}")
    half = dim // 2
    freqs = (2.0 ** torch.arange(half, device=device, dtype=torch.float32)) * math.pi
    angles = float(progress) * freqs
    enc = torch.cat([torch.sin(angles), torch.cos(angles)], dim=0)
    return enc.to(dtype=dtype) if dtype is not None else enc


def make_net(h, time_cond=False):
    import torch
    from torch import nn

    def mlp2(i, o):
        return nn.Sequential(nn.Linear(i, o), nn.ReLU(), nn.Linear(o, o), nn.ReLU())

    def pool(x, inv, m):
        s = torch.zeros(m, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, inv, x)
        c = torch.zeros(m, device=x.device, dtype=x.dtype).index_add_(0, inv, torch.ones(len(inv), device=x.device, dtype=x.dtype))
        return s / c[:, None]

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = mlp2(NIN, h)
            self.down = nn.ModuleList(mlp2(h, h) for _ in range(LEVELS))
            self.up = nn.ModuleList(mlp2(2 * h, h) for _ in range(LEVELS - 1))
            self.time_mlp = nn.Sequential(nn.Linear(16, h), nn.SiLU(), nn.Linear(h, h)) if time_cond else None
            self.head = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, NOUT))
            nn.init.zeros_(self.head[-1].weight)  # zero edits at start: the identity
            nn.init.zeros_(self.head[-1].bias)

        def forward(self, x, tree, idx, step_progress=None):
            inv0, parents, sizes = tree
            h0 = self.inp(x)
            e = [self.down[0](pool(h0, inv0, sizes[0]))]
            for lv, p in enumerate(parents):
                e.append(self.down[lv + 1](pool(e[-1], p, sizes[lv + 1])))
            d = e[-1]
            if self.time_mlp is not None:
                p = 0.0 if step_progress is None else float(step_progress)
                d = d + self.time_mlp(timestep_encoding(p, 16, device=d.device, dtype=d.dtype))
            for lv in range(len(parents) - 1, -1, -1):
                d = self.up[lv](torch.cat([e[lv], d[parents[lv]]], 1))
            return self.head(torch.cat([h0[idx], d[inv0[idx]]], 1))
    return UNet()


def own_state(base):
    """Frozen scaling of a Gaussian's own state: dc colour, opacity logit / 5, log-scales / 5, log(1 + view-dependent energy)."""
    import torch
    return torch.cat([base["_features_dc"], base["_opacities"] / 5, base["_scales"] / 5,
                      torch.log1p(base["_features_rest"].flatten(1).norm(dim=1, keepdim=True))], 1)


def features(base, gs, gf, seen):
    import torch
    return torch.cat([own_state(base)] + [hat(g[k], seen).flatten(1) for k in GROUPS for g in (gs, gf)], 1)


def group_bounds():
    """Return (lo, hi) per-group delta bounds for the active mode (symmetric legacy vs asymmetric full fix)."""
    if S.ASYMMETRIC_BOUNDS:
        return {k: S.FULL_BOUNDS[k][0] for k in GROUPS}, {k: S.FULL_BOUNDS[k][1] for k in GROUPS}
    lim = {k: (POS_BOUND if k == "_means" and POS_BOUND else B[k]) for k in GROUPS}
    return {k: -lim[k] for k in GROUPS}, lim


def edit(net, f, base, step_progress=None, step_scale=1.0):
    """{group: delta} of the base's shape; zero outside the seen mask, bounded by B or FULL_BOUNDS."""
    import torch
    idx = f["seen"].nonzero()[:, 0]
    if step_progress is not None and getattr(net, "time_mlp", None) is not None:
        out = net(f["x"].float(), f["tree"], idx, step_progress=step_progress)
    else:
        out = net(f["x"].float(), f["tree"], idx)
    d, o = {}, 0
    for k in GROUPS:
        seg = out[:, o:o + SIZES[k]]
        if S.ASYMMETRIC_BOUNDS:
            lo, hi = S.FULL_BOUNDS[k]
            u = torch.tanh(seg)
            z = torch.where(u < 0, (-lo) * u, hi * u)
        elif k == "_means":  # stage 18: unbounded; stage 18b: bounded by POS_BOUND
            z = POS_BOUND * torch.tanh(seg) if POS_BOUND else POS_SCALE * seg
        else:
            z = B[k] * torch.tanh(seg)
        if step_scale != 1.0:
            z = z * step_scale
        o += SIZES[k]
        d[k] = torch.zeros(len(f["seen"]), SIZES[k], device=z.device, dtype=z.dtype).index_put((idx,), z).view_as(base[k])
    return d


# ---- per-scene preparation ----
def gradients(W):
    import torch
    gs, gf = W.grads([], src_frames()), W.grads(fix_views(), [])
    assert set(gs) == set(GROUPS), "s16_step.GROUPS was not patched"
    for d in (gs, gf):
        for k, g in d.items():
            assert torch.isfinite(g).all() and g.abs().sum() > 0, (k, "gradient missing or not finite")
    seen = torch.zeros(len(W.base["_opacities"]), dtype=torch.bool, device="cuda")
    for d in (gs, gf):
        for g in d.values():
            seen |= g.flatten(1).abs().sum(1) > 0
    assert seen.any()
    return gs, gf, seen


def feat(scene):
    import torch
    from PIL import Image
    W = S.Views(scene)
    gs, gf, seen = gradients(W)
    x = features(W.base, gs, gf, seen)
    tree = build_tree(W.base["_means"])
    xh = x.half()
    qerr = float((xh.float() - x).abs().max())
    assert x.shape[1] == NIN and torch.isfinite(xh).all() and qerr < 0.01, (x.shape, qerr)
    stats = {n: {k: [float(g[k][seen].pow(2).mean().sqrt()), float((g[k].flatten(1).abs().sum(1) > 0).float().mean())] for k in GROUPS}
             for n, g in (("photos", gs), ("run2", gf))}  # raw RMS over seen Gaussians, share with a non-zero gradient
    cover = float(np.mean([(np.array(Image.open(f"{OUT}/{scene}/depth_{vname(*v)}.png")) > 0).mean() for v in fix_views()]))
    torch.save(dict(version=FEAT_VERSION, groups=GROUPS, x=xh.cpu(), seen=seen.cpu(), tree=(tree[0].cpu(), [p.cpu() for p in tree[1]], tree[2])),
               f"{OUT}/{scene}/feat.pt")
    json.dump(dict(version=FEAT_VERSION, gaussians=len(seen), seen=float(seen.float().mean()), quant_err=qerr, raw=stats, lidar_cover=cover,
                   levels=tree[2], radius=W.sc.trainer.scene_radius), open(f"{OUT}/{scene}/feat.json", "w"), indent=1, allow_nan=False)
    print(scene, "features", tuple(x.shape), "seen", round(float(seen.float().mean()), 3), "LiDAR cover", round(cover, 3), "voxels", tree[2], flush=True)


def load_feat(scene):
    import torch
    f = torch.load(f"{OUT}/{scene}/feat.pt")
    assert f.get("version") == FEAT_VERSION and tuple(f["groups"]) == GROUPS and f["x"].shape[1] == NIN, (scene, "stale feature cache")
    return dict(x=f["x"].cuda(), seen=f["seen"].cuda(), tree=(f["tree"][0].cuda(), [p.cuda() for p in f["tree"][1]], f["tree"][2]))


# ---- memory ----
def move(W, f, dev):
    """One scene on the GPU at a time (registered): its models, base copy, frozen masks, teacher images, LPIPS and features go to dev."""
    for m in W.sc.trainer.models.values():
        m.to(dev)
    W.spat.to(dev)
    W.base = {k: v.to(dev) for k, v in W.base.items()}
    W.masks = {k: v.to(dev) for k, v in W.masks.items()}
    W.fixed_cache = {k: v.to(dev) for k, v in W.fixed_cache.items()}
    W.restore()  # re-register the Background (and RigidNodes) parameters from the moved base
    if "x" in f:
        f["x"] = f["x"].to(dev)
    if "seen" in f:
        f["seen"] = f["seen"].to(dev)
    if "tree" in f:
        f["tree"] = (f["tree"][0].to(dev), [p.to(dev) for p in f["tree"][1]], f["tree"][2])


def rss_gb():
    return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9


DROP = ("lidar_depth_map", "pixel_coords", "human_masks", "vehicle_masks")  # not read by the render or the scores (slim() proves it)


def pack(v):
    """Lossless compact form of one per-pixel tensor: constant -> one value, 0/1 float -> bool, k/255 float -> uint8, else a copy."""
    import torch
    if not torch.is_tensor(v) or v.dim() < 2:
        return ("raw", v.clone() if torch.is_tensor(v) else v)
    flat = v.reshape(v.shape[0] * v.shape[1], -1)
    if (flat == flat[:1]).all():
        return ("const", flat[0].clone(), tuple(v.shape))
    if v.is_floating_point():
        if ((v == 0) | (v == 1)).all():
            return ("bool", v.bool(), v.dtype)
        q = (v * 255).round()
        if q.min() >= 0 and q.max() <= 255 and torch.equal(q / 255, v):
            return ("u8", q.to(torch.uint8), v.dtype)
    return ("raw", v.clone())


def unpack(p):
    if p[0] == "raw":
        return p[1]
    if p[0] == "const":  # one value per channel, broadcast over the image
        return p[1].reshape(p[2][2:]).expand(p[2]).contiguous()
    if p[0] == "bool":
        return p[1].to(p[2])
    return p[1].to(p[2]) / 255
