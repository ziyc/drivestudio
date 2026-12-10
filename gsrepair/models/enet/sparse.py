"""The sparse network of the `s` arms: a SpUNet on absolute 0.2 m voxels (first built in Stage 19, s19_enet.py).
  load_spconv   spconv, borrowed read-only from ~/aris_experiments/.venv_sp (same Python 3.9.23 and torch 2.7.1+cu128 as the renderer env)
  build_vox     Gaussians -> level-0 voxels; make_spunet: the network; to: move nested tensors to a device
  WINDOWS       the five 20-frame windows a scene's views are split into
Importing it sets plain.POS_BOUND = 0.05 m x tanh (the position limit when asymmetric bounds are off)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
import plain as E  # noqa: E402  (patches views.py: held-out bases, groups incl. positions, step18 paths)
from plain import NIN, NOUT  # noqa: E402

SP_SITE = paths.SPCONV_SITE
E.POS_BOUND = 0.05
WINDOWS = [(a, a + 20) for a in range(0, 100, 20)]
VOX = 0.2  # metres, frozen (absolute)
spc = None


def load_spconv():
    global spc
    if spc is None:
        if SP_SITE not in sys.path:
            sys.path.append(SP_SITE)  # appended last: torch and everything else come from the renderer env
        import spconv.pytorch as m
        spc = m
    return spc


def build_vox(xyz, vox=VOX):
    """Level-0 voxels (absolute size): Gaussian -> voxel index, voxel coords, grid shape."""
    import torch
    key = torch.floor(xyz / vox).long()
    uniq, inv = torch.unique(key, dim=0, return_inverse=True)
    coords = (uniq - uniq.min(0).values).int()
    return inv, coords, [int(x) + 1 for x in coords.max(0).values]


def make_spunet(h=32, levels=5, time_cond=False):
    """learn_edit.py's SpUNet: per-Gaussian encoder, mean per voxel, two 3x3x3 submanifold convs per level, stride-2 down, inverse conv up
    with skips; the 59-output zero-initialised head of stage 18."""
    import torch
    from torch import nn
    sp = load_spconv()

    def mlp2(i, o):
        return nn.Sequential(nn.Linear(i, o), nn.ReLU(), nn.Linear(o, o), nn.ReLU())

    def pool(x, inv, m):
        s = torch.zeros(m, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, inv, x)
        c = torch.zeros(m, device=x.device, dtype=x.dtype).index_add_(0, inv, torch.ones(len(inv), device=x.device, dtype=x.dtype))
        return s / c[:, None]

    ch = [min(h * 2 ** lv, 128) for lv in range(levels)]
    conv = lambda ci, co, key: sp.SparseSequential(sp.SubMConv3d(ci, co, 3, padding=1, indice_key=key), nn.ReLU(),
                                                   sp.SubMConv3d(co, co, 3, padding=1, indice_key=key), nn.ReLU())

    class SpUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = mlp2(NIN, ch[0])
            self.enc = nn.ModuleList(conv(ch[lv], ch[lv], f"s{lv}") for lv in range(levels))
            self.down = nn.ModuleList(sp.SparseSequential(sp.SparseConv3d(ch[lv], ch[lv + 1], 2, stride=2, indice_key=f"d{lv}"), nn.ReLU())
                                      for lv in range(levels - 1))
            self.time_mlp = nn.Sequential(nn.Linear(16, ch[-1]), nn.SiLU(), nn.Linear(ch[-1], ch[-1])) if time_cond else None
            self.up = nn.ModuleList(sp.SparseSequential(sp.SparseInverseConv3d(ch[lv + 1], ch[lv], 2, indice_key=f"d{lv}"), nn.ReLU())
                                    for lv in range(levels - 1))
            self.dec = nn.ModuleList(conv(2 * ch[lv], ch[lv], f"s{lv}") for lv in range(levels - 1))
            self.head = nn.Sequential(nn.Linear(2 * ch[0], ch[0]), nn.ReLU(), nn.Linear(ch[0], NOUT))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

        def forward(self, x, vox, idx, step_progress=None):
            inv, coords, shape = vox
            h0 = self.inp(x)
            b = torch.zeros(len(coords), 1, dtype=torch.int32, device=x.device)
            t = sp.SparseConvTensor(pool(h0, inv, len(coords)), torch.cat([b, coords], 1), shape, 1)
            skips = []
            for lv in range(len(self.enc)):
                if lv:
                    t = self.down[lv - 1](t)
                t = self.enc[lv](t)
                skips.append(t)
            if self.time_mlp is not None:
                p = 0.0 if step_progress is None else float(step_progress)
                emb = self.time_mlp(E.timestep_encoding(p, 16, device=t.features.device, dtype=t.features.dtype))
                t = t.replace_feature(t.features + emb)
            for lv in range(len(self.dec) - 1, -1, -1):
                t = self.up[lv](t)  # the inverse conv restores level-lv voxels in the order of skips[lv]
                assert torch.equal(t.indices, skips[lv].indices), "sparse indices misaligned at a skip"
                t = self.dec[lv](t.replace_feature(torch.cat([t.features, skips[lv].features], 1)))
            assert torch.equal(t.indices, torch.cat([b, coords], 1)), "output voxels must be the input voxels, in the same order"
            return self.head(torch.cat([h0[idx], t.features[inv[idx]]], 1))
    return SpUNet()


def to(obj, dev):
    import torch
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, (list, tuple)):
        return type(obj)(to(o, dev) for o in obj)
    if isinstance(obj, dict):
        return {k: to(v, dev) for k, v in obj.items()}
    return obj
