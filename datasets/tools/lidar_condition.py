"""Coloured LiDAR condition images for processed Waymo scenes (the GenRe FNet / StreetCrafter condition), 2026-11-28.

All LiDAR sweeps of frames [start, end) go into one world frame (the first ego pose, as waymo_sourceloader does). Points
inside the box of a MOVING object at their own frame become that object's points: vehicles are kept in box coordinates
and gathered over all frames, people and cyclists only at their own frame. Everything else (parked cars included) is
static and voxel-thinned. Colours come ONLY from the source cameras' undistorted photos (--src_cams, minus --hold
frames): the views a run was trained on. The test (target) view's own photo must never colour a point, or the condition
leaks the answer. Visibility uses a coarse, dilated depth buffer, so far points do not take near surfaces' colours.
Static points also skip pixels in dynamic_masks/all, so a passing car does not paint the road behind it. Each static
point takes its colour from the closest source view that sees it.
Rendering a target camera (optionally shifted --shifts metres along its own x axis, + = right, as gsrepair's lane
shifts) z-buffers the points with a small splat, giving an RGBA PNG: alpha 255 coloured point, 128 point without colour
(never seen by a source camera), 0 no point. A source camera at its unshifted pose on a colouring frame is refused.
Images and intrinsics follow pixel_source: resize to the load size, then cv2.undistort with K scaled to it, so the
pinhole K matches the undistorted photo and the renders.
--check (run this before trusting any image) writes check.json and sheet.jpg:
  align     on --check_frames of the first source camera, colour from source frames outside +-2 of the frame, render
            it, and compare with its own photo on coloured, non-moving pixels: K and DriveStudio's init-colouring matrix
            (getOptimalNewCameraMatrix, alpha=1), each also against the photo moved 4 px (a control: if moving the photo
            does not raise the error, alignment is not verified).
  coverage  share of pixels with a coloured point / a point without colour / nothing, for the other cameras and the
            shifted source views, plus colour error against the real photo of the other cameras (also with the 4 px
            control).
Run from the DriveStudio root with its env:
  python datasets/tools/lidar_condition.py --scene 144 --check
  python datasets/tools/lidar_condition.py --scene 144 --targets 1,2,3,4 --shifts 0     (writes the images)
  python datasets/tools/lidar_condition.py --scene 144 --end 0 --targets 1,2,3,4    (every frame; --end 0 = all)
  python datasets/tools/lidar_condition.py --scene 144 --end 0 --targets 0 --shifts -3,3    (front camera moved 3 m)
Output: data/waymo/processed/training/<scene>/lidar_cond/<tag>/<frame>_<cam>[_shift<s>].png (+ meta.json); the tag is
src<cams>_ds<downscale>, plus _f<start>-<end> when the frames are not the runs' 0-99.
Every scene (frames vary, 191-199):
  for s in $(ls data/waymo/processed/training); do python datasets/tools/lidar_condition.py --scene $s --end 0 \
      --targets 1,2,3,4 || echo "FAILED $s"; done
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

OPENCV2DATASET = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
ORIGINAL_SIZE = {0: (1280, 1920), 1: (1280, 1920), 2: (1280, 1920), 3: (866, 1920), 4: (866, 1920)}  # (H, W), dataset_meta
HUMANS = ("Pedestrian", "Cyclist")
DEV = torch.device("cuda")


class Cam:
    """One camera at the load size: K, distortion, camera-to-world per frame (OpenCV axes), undistorted photos."""

    def __init__(self, root, cam, frames, ego, downscale):
        self.root, self.cam = root, cam
        H0, W0 = ORIGINAL_SIZE[cam]
        self.H, self.W = int(H0 / downscale), int(W0 / downscale)
        fx, fy, cx, cy, *dist = np.loadtxt(f"{root}/intrinsics/{cam}.txt")
        sx, sy = self.W / W0, self.H / H0
        self.K = np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1.0]])
        self.D = np.array(dist[:5])
        self.K_init = cv2.getOptimalNewCameraMatrix(self.K, self.D, (self.W, self.H), alpha=1)[0]  # DriveStudio's init colouring
        c2e = np.loadtxt(f"{root}/extrinsics/{cam}.txt") @ OPENCV2DATASET
        self.c2w = {t: ego[t] @ c2e for t in frames}

    def photo(self, t):
        rgb = Image.open(f"{self.root}/images/{t:03d}_{self.cam}.jpg").convert("RGB").resize((self.W, self.H), Image.BILINEAR)
        return torch.from_numpy(cv2.undistort(np.array(rgb), self.K, self.D)).to(DEV).float() / 255

    def moving_mask(self, t):
        p = f"{self.root}/dynamic_masks/all/{t:03d}_{self.cam}.png"
        if not os.path.exists(p):
            return torch.zeros(self.H, self.W, dtype=torch.bool, device=DEV)
        m = np.array(Image.open(p).convert("L").resize((self.W, self.H), Image.NEAREST))
        return torch.from_numpy(cv2.undistort(m, self.K, self.D) > 0).to(DEV)

    def project(self, xyz, t, shift=0.0, K=None):
        c2w = self.c2w[t].copy()
        c2w[:3, 3] += shift * c2w[:3, 0]
        w2c = torch.from_numpy(np.linalg.inv(c2w)).to(DEV).float()
        Kt = torch.from_numpy(self.K if K is None else K).to(DEV).float()
        pc = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        uv = (pc @ Kt.T)[:, :2] / z.clamp(min=1e-6)[:, None]
        ok = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < self.W) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H)
        return uv, z, ok


def load_scene(root, start, end, max_range, move_thresh):
    ego0 = np.loadtxt(f"{root}/ego_pose/{start:03d}.txt")
    frames = list(range(start, end))
    ego = {t: np.linalg.inv(ego0) @ np.loadtxt(f"{root}/ego_pose/{t:03d}.txt") for t in frames}
    info = json.load(open(f"{root}/instances/instances_info.json"))
    boxes = {}  # moving instances: {id: {cls, poses: {frame: (obj_to_world, size)}}}
    for k, v in info.items():
        fa = v["frame_annotations"]
        poses = {f: (np.linalg.inv(ego0) @ np.array(p).reshape(4, 4), np.array(s)) for f, p, s in
                 zip(fa["frame_idx"], fa["obj_to_world"], fa["box_size"]) if start <= f < end}
        if len(poses) < 2:
            continue
        c = np.stack([p[:3, 3] for p, _ in poses.values()])
        if np.linalg.norm(c.max(0) - c.min(0)) > move_thresh:
            boxes[k] = dict(cls=v["class_name"], poses=poses)
    static, dyn = [], []  # dyn: (instance, frame, points in box coordinates)
    for t in frames:
        a = np.fromfile(f"{root}/lidar/{t:03d}.bin", dtype=np.float32).reshape(-1, 14)
        p = a[:, 3:6].astype(np.float64)  # ego frame
        p = p[np.linalg.norm(p[:, :2], axis=1) < max_range]
        pw = torch.from_numpy(p @ ego[t][:3, :3].T + ego[t][:3, 3]).to(DEV).float()
        free = torch.ones(len(pw), dtype=torch.bool, device=DEV)
        for k, b in boxes.items():
            if t not in b["poses"]:
                continue
            o2w, size = b["poses"][t]
            w2o = torch.from_numpy(np.linalg.inv(o2w)).to(DEV).float()
            loc = pw @ w2o[:3, :3].T + w2o[:3, 3]
            half = torch.from_numpy(size / 2).to(DEV).float()
            inside = (loc[:, 0].abs() < half[0] + 0.3) & (loc[:, 1].abs() < half[1] + 0.3) & \
                     (loc[:, 2] > -half[2] + 0.15) & (loc[:, 2] < half[2] + 0.3)  # above the ground under the box
            if inside.any():
                dyn.append((k, t, loc[inside]))
                free &= ~inside
        static.append(pw[free])
    return frames, ego, boxes, torch.cat(static), dyn


def voxel_first(xyz, size):
    """Index of one point per voxel of the given size."""
    key = torch.floor(xyz / size).long()
    key = key - key.min(0).values
    m = key.max(0).values + 1
    lin = (key[:, 0] * m[1] + key[:, 1]) * m[2] + key[:, 2]
    lin_s, perm = torch.sort(lin, stable=True)
    first = torch.ones_like(lin_s, dtype=torch.bool)
    first[1:] = lin_s[1:] != lin_s[:-1]
    return perm[first]


def zbuffer(uv, z, H, W, r):
    """Index of the nearest point per pixel with a (2r+1)^2 splat (-1 where empty)."""
    u, v = uv[:, 0].long(), uv[:, 1].long()
    buf = torch.full((H * W,), float("inf"), device=DEV)
    offs = [(du, dv) for du in range(-r, r + 1) for dv in range(-r, r + 1)]
    for du, dv in offs:
        uu, vv = u + du, v + dv
        ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        buf.scatter_reduce_(0, (vv * W + uu)[ok], z[ok], reduce="amin")
    idx = torch.full((H * W,), -1, dtype=torch.long, device=DEV)
    for du, dv in offs:
        uu, vv = u + du, v + dv
        ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        pix = (vv * W + uu)[ok]
        win = z[ok] <= buf[pix]
        idx[pix[win]] = torch.nonzero(ok).squeeze(1)[win]
    return idx.view(H, W)


VIS = dict(cell=4, tol=0.05, slack=0.3, dilate=False)  # set from the command line in main()


def visible(uv, z, ok, cam):
    """Points not hidden by nearer points: min-depth buffer on VIS['cell'] px cells (optionally dilated over 3x3
    cells, which also hides ground seen at a grazing angle), accepting depth <= min * (1 + tol) + slack."""
    cell, tol, slack = VIS["cell"], VIS["tol"], VIS["slack"]
    Hc, Wc = (cam.H + cell - 1) // cell, (cam.W + cell - 1) // cell
    ci = (uv[ok, 1] // cell).long() * Wc + (uv[ok, 0] // cell).long()
    buf = torch.full((Hc * Wc,), float("inf"), device=DEV)
    buf.scatter_reduce_(0, ci, z[ok], reduce="amin")
    if VIS["dilate"]:
        buf = -torch.nn.functional.max_pool2d(-buf.view(1, 1, Hc, Wc), 3, 1, 1).view(-1)
    vis = torch.zeros_like(ok)
    vis[ok] = z[ok] <= buf[ci] * (1 + tol) + slack
    return vis


class Condition:
    def __init__(self, a):
        self.a = a
        self.root = f"{a.data_root}/{a.scene}"
        self.frames, ego, self.boxes, static, self.dyn = load_scene(self.root, a.start, a.end, a.range, a.move)
        self.cams = {c: Cam(self.root, c, self.frames, ego, a.downscale) for c in range(5)}
        self.n_raw_static = len(static)
        self.static = static[voxel_first(static, a.voxel)]

    def to_world(self, k, t, loc):
        o2w = torch.from_numpy(self.boxes[k]["poses"][t][0]).to(DEV).float()
        return loc @ o2w[:3, :3].T + o2w[:3, 3]

    def colour(self, exclude=(), K_attr="K"):
        """From the source views only: static colours + coloured flags; moving-object points coloured at their frame."""
        n = len(self.static)
        best = torch.full((n,), float("inf"), device=DEV)
        rgb = torch.zeros(n, 3, device=DEV)
        dcol = [torch.zeros(len(loc), 3, device=DEV) for *_, loc in self.dyn]
        dgot = [torch.zeros(len(loc), dtype=torch.bool, device=DEV) for *_, loc in self.dyn]
        by_frame = {}
        for i, (_, f, _) in enumerate(self.dyn):
            by_frame.setdefault(f, []).append(i)
        for c in self.a.src:
            cam = self.cams[c]
            for t in self.frames:
                if t in self.a.hold or t in exclude:
                    continue
                photo, moving = cam.photo(t), cam.moving_mask(t)
                ids = by_frame.get(t, [])
                dw = [self.to_world(self.dyn[i][0], t, self.dyn[i][2]) for i in ids]
                uv, z, ok = cam.project(torch.cat([self.static] + dw), t, K=getattr(cam, K_attr))
                vis = visible(uv, z, ok, cam)
                pu, pv = uv[:, 0].long().clamp(0, cam.W - 1), uv[:, 1].long().clamp(0, cam.H - 1)
                take = vis[:n] & ~moving[pv[:n], pu[:n]] & (z[:n] < best)
                rgb[take] = photo[pv[:n][take], pu[:n][take]]
                best[take] = z[:n][take]
                o = n
                for i, w in zip(ids, dw):
                    sl = slice(o, o + len(w))
                    o += len(w)
                    new = vis[sl] & ~dgot[i]
                    dcol[i][new] = photo[pv[sl][new], pu[sl][new]]
                    dgot[i] |= new
        return rgb, torch.isfinite(best), [(k, f, loc, dcol[i], dgot[i]) for i, (k, f, loc) in enumerate(self.dyn)]

    def points_at(self, t, col):
        """World points, colours and flags at frame t: static + moving objects (vehicles gathered over all frames)."""
        rgb, got, dyn_col = col
        P, C, G = [self.static], [rgb], [got]
        for k, b in self.boxes.items():
            if t not in b["poses"]:
                continue
            parts = [(loc, c, g) for kk, f, loc, c, g in dyn_col if kk == k and (f == t or b["cls"] not in HUMANS)]
            if parts:
                P.append(self.to_world(k, t, torch.cat([q[0] for q in parts])))
                C.append(torch.cat([q[1] for q in parts]))
                G.append(torch.cat([q[2] for q in parts]))
        return torch.cat(P), torch.cat(C), torch.cat(G)

    def render(self, cam_id, t, col, shift=0.0, K_attr="K"):
        cam = self.cams[cam_id]
        P, C, G = self.points_at(t, col)
        uv, z, ok = cam.project(P, t, shift, K=getattr(cam, K_attr))
        idx = zbuffer(uv[ok], z[ok], cam.H, cam.W, self.a.splat)
        sel = torch.nonzero(ok).squeeze(1)
        out = torch.zeros(cam.H * cam.W, 4, device=DEV)
        idx = idx.view(-1)
        hit = idx >= 0
        j = sel[idx[hit]]
        out[hit, :3] = C[j] * G[j][:, None].float()
        out[hit, 3] = G[j].float() * 0.5 + 0.5  # 1 coloured, 0.5 point without colour
        return out.view(cam.H, cam.W, 4)


def err(cond, photo, moving, dx=0):
    """Mean abs colour error and PSNR on coloured, non-moving pixels; dx moves the photo (alignment control)."""
    ph = torch.roll(photo, dx, dims=1) if dx else photo
    m = (cond[..., 3] == 1) & ~moving
    if dx:
        m[:, :abs(dx)] = False
        m[:, -abs(dx):] = False
    e = (cond[..., :3] - ph)[m]
    return dict(mae=float(e.abs().mean()), psnr=float(-10 * torch.log10((e ** 2).mean())), px=int(m.sum()))


def shares(cond):
    al = cond[..., 3]
    return dict(coloured=float((al == 1).float().mean()), no_colour=float((al == 0.5).float().mean()),
                empty=float((al == 0).float().mean()))


def to_u8(x):
    return (x.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)


def show(cond):  # purple = a LiDAR point no source camera saw
    return cond[..., :3] + (cond[..., 3:] == 0.5) * torch.tensor([0.6, 0.0, 0.6], device=DEV)


def check(a, S, out, meta):
    res, sheet = {"align": {}, "coverage": {}}, []
    c0 = S.cams[a.src[0]]
    frames = [int(x) for x in a.check_frames.split(",")]
    mid = frames[len(frames) // 2]
    full = S.colour()
    for t in frames:
        for K_attr in ("K", "K_init"):  # leave-out: colours from source frames outside +-2 of t
            cond = S.render(a.src[0], t, S.colour(exclude=set(range(t - 2, t + 3)), K_attr=K_attr), K_attr=K_attr)
            ph, mv = c0.photo(t), c0.moving_mask(t)
            res["align"][f"{t}/{K_attr}"] = dict(own=err(cond, ph, mv), photo_moved_4px=err(cond, ph, mv, dx=4))
            print(f"align t={t} {K_attr:6s} {res['align'][f'{t}/{K_attr}']}", flush=True)
            if t == mid and K_attr == "K":
                sheet += [(f"cam {a.src[0]} photo t={t}", ph), (f"cam {a.src[0]} LiDAR, colours from other frames", show(cond))]
        for c in [int(x) for x in a.targets.split(",") if int(x) not in a.src]:
            cond = S.render(c, t, full)
            ph, mv = S.cams[c].photo(t), S.cams[c].moving_mask(t)
            res["coverage"][f"{t}/cam{c}"] = dict(**shares(cond), err=err(cond, ph, mv), photo_moved_4px=err(cond, ph, mv, dx=4))
            if t == mid:
                sheet += [(f"cam {c} photo", ph), (f"cam {c} LiDAR (colours from cam {a.src})", show(cond))]
        for s in [float(x) for x in a.check_shifts.split(",")]:
            cond = S.render(a.src[0], t, full, shift=s)
            res["coverage"][f"{t}/cam{a.src[0]}_shift{s:+g}"] = shares(cond)
            if t == mid:
                sheet.append((f"cam {a.src[0]} shifted {s:+g} m: LiDAR", show(cond)))
    summ = {}
    for K_attr in ("K", "K_init"):
        for key in ("own", "photo_moved_4px"):
            summ[f"align_{K_attr}_{key}_mae"] = float(np.mean([r[key]["mae"] for k, r in res["align"].items() if k.endswith("/" + K_attr)]))
    for kind in sorted({k.split("/")[1] for k in res["coverage"]}):
        v = [r for k, r in res["coverage"].items() if k.split("/")[1] == kind]
        summ[kind] = {f: float(np.mean([r[f] for r in v])) for f in ("coloured", "no_colour", "empty")}
        if "err" in v[0]:  # nanmean: early frames can show no point the source camera has seen
            summ[kind]["mae"] = float(np.nanmean([r["err"]["mae"] for r in v]))
            summ[kind]["mae_photo_moved_4px"] = float(np.nanmean([r["photo_moved_4px"]["mae"] for r in v]))
    res["summary"] = summ
    print(json.dumps(summ, indent=1))
    json.dump(dict(meta=meta, **res), open(f"{out}/check.json", "w"), indent=1)
    w = 480
    tiles = [Image.fromarray(to_u8(x)).resize((w, round(x.shape[0] * w / x.shape[1]))) for _, x in sheet]
    hmax, cols = max(t.height for t in tiles), 2
    im = Image.new("RGB", (cols * w, ((len(tiles) + 1) // cols) * (hmax + 18)), "white")
    d = ImageDraw.Draw(im)
    for i, ((name, _), tile) in enumerate(zip(sheet, tiles)):
        x, y = (i % cols) * w, (i // cols) * (hmax + 18)
        d.text((x + 4, y + 3), name, fill="black")
        im.paste(tile, (x, y + 18))
    im.save(f"{out}/sheet.jpg", quality=90)
    print(f"wrote {out}/check.json and {out}/sheet.jpg")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/waymo/processed/training")
    p.add_argument("--scene", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=99, help="exclusive, as the runs' end_timestep; 0 = every frame")
    p.add_argument("--src_cams", default="0", help="cameras the run was trained on: the only colour source")
    p.add_argument("--hold", default="", help="comma list of source frames held out of training (never colour from them)")
    p.add_argument("--targets", default="1,2,3,4")
    p.add_argument("--shifts", default="0", help="metres along each target camera's x axis (+ = right)")
    p.add_argument("--downscale", type=float, default=2.0)
    p.add_argument("--voxel", type=float, default=0.05, help="static points: one per voxel of this size (m)")
    p.add_argument("--splat", type=int, default=1, help="render splat radius in pixels")
    p.add_argument("--range", type=float, default=80.0, help="keep points within this horizontal distance of the ego car")
    p.add_argument("--move", type=float, default=1.0, help="an object is moving if its box centre spans this many metres")
    p.add_argument("--vis_cell", type=int, default=4, help="visibility depth-buffer cell (px)")
    p.add_argument("--vis_tol", type=float, default=0.05, help="visible if depth <= cell min * (1 + tol) + vis_slack")
    p.add_argument("--vis_slack", type=float, default=0.3)
    p.add_argument("--vis_dilate", type=int, default=0, help="1: compare with the min over 3x3 cells. On 144 this "
                   "left the road near the car uncoloured (ground at a grazing angle) and gave a higher colour error: "
                   "align MAE 0.034 vs 0.031, coloured share of +-3 m views 41%% vs 52%%")
    p.add_argument("--check", action="store_true")
    p.add_argument("--check_frames", default="10,30,50,70,90")
    p.add_argument("--check_shifts", default="-3,3")
    a = p.parse_args()
    a.src = [int(c) for c in a.src_cams.split(",")]
    a.hold = {int(t) for t in a.hold.split(",") if t}
    VIS.update(cell=a.vis_cell, tol=a.vis_tol, slack=a.vis_slack, dilate=bool(a.vis_dilate))
    if a.end <= 0:  # every frame the scene has
        a.end = len([f for f in os.listdir(f"{a.data_root}/{a.scene}/lidar") if f.endswith(".bin")])
    out = f"{a.data_root}/{a.scene}/lidar_cond/src{''.join(map(str, a.src))}_ds{a.downscale:g}" + ("_dil" if a.vis_dilate else "") \
        + ("" if (a.start, a.end) == (0, 99) else f"_f{a.start}-{a.end}")
    os.makedirs(out, exist_ok=True)
    S = Condition(a)
    print(f"{a.scene}: {S.n_raw_static} static points -> {len(S.static)} after {a.voxel} m voxels; "
          f"{sum(len(l) for *_, l in S.dyn)} points on {len(S.boxes)} moving objects", flush=True)
    meta = dict(scene=a.scene, frames=[a.start, a.end], src_cams=a.src, hold=sorted(a.hold), downscale=a.downscale,
                voxel=a.voxel, splat=a.splat, range=a.range, move=a.move, n_static=len(S.static), visibility=dict(VIS),
                moving_objects={k: b["cls"] for k, b in S.boxes.items()})
    if a.check:
        return check(a, S, out, meta)
    col = S.colour()
    n = 0
    for c in [int(x) for x in a.targets.split(",")]:
        for s in [float(x) for x in a.shifts.split(",")]:
            for t in S.frames:
                if c in a.src and s == 0 and t not in a.hold:
                    continue  # its own photo coloured these points: would leak
                cond = S.render(c, t, col, shift=s)
                name = f"{t:03d}_{c}" + (f"_shift{s:+g}" if s else "")
                Image.fromarray(np.concatenate([to_u8(cond[..., :3]), to_u8(cond[..., 3:])], axis=2), "RGBA").save(f"{out}/{name}.png")
                n += 1
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    print(f"wrote {n} images to {out}")


if __name__ == "__main__":
    main()
