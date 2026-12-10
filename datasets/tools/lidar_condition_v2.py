"""Coloured LiDAR condition images, v2 (2026-11-29): lidar_condition.py (v1, left unchanged) plus the fixes from the
review of the Difix+LiDAR preprocessing on 2026-11-29. Everything not listed here is as in v1 (read its docstring):
moving-object handling, colours ONLY from the source cameras (--src_cams, minus --hold frames), coarse visibility buffer,
dynamic-mask skipping, nearest-colouring-view rule, z-buffered splat, RGBA output (alpha 255 coloured point, 128 point
without colour, 0 no point), undistorted pinhole images at the load size.

Changes from v1:
1. Frames. --end is exclusive and now defaults to 100. DriveStudio's end_timestep is INCLUSIVE
   (datasets/driving_dataset.py:71 adds 1), so the runs with end_timestep 99 trained on frames 0-99. v1's default
   (end 99) dropped frame 99. The Difix pairs (v1 used every frame of the scene, 191-199) are now made with exactly the
   run's window: sweeps AND colouring photos from frames 0-99 only.
2. Camera timing (--cam_dt). Waymo cameras do not fire at the frame time; v1 (like DriveStudio) put every camera at the
   frame's vehicle pose. Here camera c sits at the vehicle pose of time frame + tau_c, interpolated between neighbouring
   frame poses (translation lerp, rotation by the relative rotation vector; extrapolated from the window's two end
   frames, so no pose outside --start/--end is read). An optional slope s_c models a left-right rolling shutter:
   tau(u) = tau_c + s_c * (1 - 2u/W) (s_c = time of the left half's centre minus the right half's), done in NB_BANDS
   column bands. Default: all 0 (= v1). Values are adopted only from --gate on train/val scenes.
3. Depth. Each written image also gets <name>_depth.png: uint16, the drawn point's depth along the camera axis in cm,
   0 = no point.
4. Speed. Moving-object points are grouped once per colouring (v1's points_at rescanned every part for every object).
--gate (choosing --cam_dt; train/val scenes only, never test): for each source-camera timing in --gate_cam0 (tau:slope
   pairs) the points are coloured again; each target camera in --gate_targets is then rendered at --gate_frames with
   every timing in --gate_side, and compared with its own photo (mean abs RGB error, 0-255, on the pixels that are
   coloured and not moving in EVERY configuration: a first version scored each configuration on its pixels shared with
   the baseline, and any change then looked better, because it drops the edge pixels where errors are largest).
   Writes gate.json.
Run from the DriveStudio root with its env:
  python datasets/tools/lidar_condition_v2.py --scene 258 --gate
  python datasets/tools/lidar_condition_v2.py --scene 144 --targets 1,2     (frames 0-99, writes the images + depth)
Output: data/waymo/processed/training/<scene>/lidar_cond/<tag>/<frame>_<cam>[_shift<s>].png, _depth.png, meta.json; tag
v2_src<cams>_ds<downscale>_f<start>-<end>, plus _dt_c<cam><tau ms>[s<slope ms>]... when --cam_dt is not all zero.
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

OPENCV2DATASET = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
ORIGINAL_SIZE = {0: (1280, 1920), 1: (1280, 1920), 2: (1280, 1920), 3: (866, 1920), 4: (866, 1920)}  # (H, W), dataset_meta
HUMANS = ("Pedestrian", "Cyclist")
DEV = torch.device("cuda")
DT = 0.1  # Waymo frames are 10 Hz
NB_BANDS = 8  # column bands for a rolling-shutter slope


def pose_at(ego, t, tau, lo, hi):
    """Vehicle-to-world at frame time t + tau (s), from the frame poses ego[lo..hi-1] only (extrapolated at the ends)."""
    if tau == 0:
        return ego[t]
    x = t + tau / DT
    a = int(min(max(np.floor(x), lo), hi - 2))
    b, w = a + 1, x - a
    Ra = Rotation.from_matrix(ego[a][:3, :3])
    rel = (Ra.inv() * Rotation.from_matrix(ego[b][:3, :3])).as_rotvec()
    T = np.eye(4)
    T[:3, :3] = (Ra * Rotation.from_rotvec(w * rel)).as_matrix()
    T[:3, 3] = (1 - w) * ego[a][:3, 3] + w * ego[b][:3, 3]
    return T


class Cam:
    """One camera at the load size: K, distortion, camera-to-world per frame (OpenCV axes) at its timing, photos."""

    def __init__(self, root, cam, frames, ego, downscale, dt=(0.0, 0.0)):
        self.root, self.cam, self.ego, self.lo, self.hi = root, cam, ego, frames[0], frames[-1] + 1
        H0, W0 = ORIGINAL_SIZE[cam]
        self.H, self.W = int(H0 / downscale), int(W0 / downscale)
        fx, fy, cx, cy, *dist = np.loadtxt(f"{root}/intrinsics/{cam}.txt")
        sx, sy = self.W / W0, self.H / H0
        self.K = np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1.0]])
        self.D = np.array(dist[:5])
        self.K_init = cv2.getOptimalNewCameraMatrix(self.K, self.D, (self.W, self.H), alpha=1)[0]  # DriveStudio's init colouring
        self.c2e = np.loadtxt(f"{root}/extrinsics/{cam}.txt") @ OPENCV2DATASET
        self.dt = dt  # (tau seconds, left-minus-right slope seconds)
        self._cache = {}

    def c2w(self, t, tau):
        k = (t, round(float(tau), 6))
        if k not in self._cache:
            self._cache[k] = pose_at(self.ego, t, tau, self.lo, self.hi) @ self.c2e
        return self._cache[k]

    def photo(self, t):
        rgb = Image.open(f"{self.root}/images/{t:03d}_{self.cam}.jpg").convert("RGB").resize((self.W, self.H), Image.BILINEAR)
        return torch.from_numpy(cv2.undistort(np.array(rgb), self.K, self.D)).to(DEV).float() / 255

    def moving_mask(self, t):
        p = f"{self.root}/dynamic_masks/all/{t:03d}_{self.cam}.png"
        if not os.path.exists(p):
            return torch.zeros(self.H, self.W, dtype=torch.bool, device=DEV)
        m = np.array(Image.open(p).convert("L").resize((self.W, self.H), Image.NEAREST))
        return torch.from_numpy(cv2.undistort(m, self.K, self.D) > 0).to(DEV)

    def _project(self, xyz, t, tau, shift, Kt):
        c2w = self.c2w(t, tau).copy()
        c2w[:3, 3] += shift * c2w[:3, 0]
        w2c = torch.from_numpy(np.linalg.inv(c2w)).to(DEV).float()
        pc = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        return (pc @ Kt.T)[:, :2] / z.clamp(min=1e-6)[:, None], z

    def project(self, xyz, t, shift=0.0, K=None):
        Kt = torch.from_numpy(self.K if K is None else K).to(DEV).float()
        tau, slope = self.dt
        uv, z = self._project(xyz, t, tau, shift, Kt)
        if slope:  # rolling shutter: re-project each column band at its own time
            band = (uv[:, 0] / self.W * NB_BANDS).floor().clamp(0, NB_BANDS - 1).long()
            for b in range(NB_BANDS):
                sel = band == b
                if sel.any():
                    tb = tau + slope * (1 - 2 * (b + 0.5) / NB_BANDS)
                    uv[sel], z[sel] = self._project(xyz[sel], t, tb, shift, Kt)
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


class Colours:
    """One colouring: static colours + flags, and the moving-object parts grouped for points_at."""

    def __init__(self, rgb, got, parts, boxes):
        self.rgb, self.got, self.parts = rgb, got, parts  # parts: [(instance, frame, loc, colour, got)]
        self.veh, self.hum = {}, {}
        by = {}
        for k, f, loc, c, g in parts:
            if boxes[k]["cls"] in HUMANS:
                self.hum[(k, f)] = (loc, c, g)  # one part per (instance, frame)
            else:
                by.setdefault(k, []).append((loc, c, g))
        for k, ps in by.items():  # vehicles: gathered over all frames, in box coordinates
            self.veh[k] = tuple(torch.cat([q[i] for q in ps]) for i in range(3))


class Condition:
    def __init__(self, a):
        self.a = a
        self.root = f"{a.data_root}/{a.scene}"
        self.frames, ego, self.boxes, static, self.dyn = load_scene(self.root, a.start, a.end, a.range, a.move)
        self.cams = {c: Cam(self.root, c, self.frames, ego, a.downscale, a.cam_dt.get(c, (0.0, 0.0))) for c in range(5)}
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
        return Colours(rgb, torch.isfinite(best), [(k, f, loc, dcol[i], dgot[i]) for i, (k, f, loc) in enumerate(self.dyn)],
                       self.boxes)

    def points_at(self, t, col):
        """World points, colours and flags at frame t: static + moving objects (vehicles gathered over all frames)."""
        P, C, G = [self.static], [col.rgb], [col.got]
        for k, b in self.boxes.items():
            if t not in b["poses"]:
                continue
            part = col.hum.get((k, t)) if b["cls"] in HUMANS else col.veh.get(k)
            if part is not None:
                P.append(self.to_world(k, t, part[0]))
                C.append(part[1])
                G.append(part[2])
        return torch.cat(P), torch.cat(C), torch.cat(G)

    def render(self, cam_id, t, col, shift=0.0, K_attr="K", with_depth=False):
        cam = self.cams[cam_id]
        P, C, G = self.points_at(t, col)
        uv, z, ok = cam.project(P, t, shift, K=getattr(cam, K_attr))
        idx = zbuffer(uv[ok], z[ok], cam.H, cam.W, self.a.splat)
        sel = torch.nonzero(ok).squeeze(1)
        out = torch.zeros(cam.H * cam.W, 4, device=DEV)
        depth = torch.zeros(cam.H * cam.W, device=DEV)
        idx = idx.view(-1)
        hit = idx >= 0
        j = sel[idx[hit]]
        out[hit, :3] = C[j] * G[j][:, None].float()
        out[hit, 3] = G[j].float() * 0.5 + 0.5  # 1 coloured, 0.5 point without colour
        depth[hit] = z[j]
        out = out.view(cam.H, cam.W, 4)
        return (out, depth.view(cam.H, cam.W)) if with_depth else out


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
    """As v1's --check (alignment on the source camera with leave-out colours, coverage of the other cameras)."""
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


def gate(a, S, out, meta):
    """Colour-transfer error of the target cameras for a grid of camera timings (see the module docstring)."""
    cfg0 = [(0.0, 0.0)] + [c for c in (tuple(float(v) for v in x.split(":")) for x in a.gate_cam0.split(",")) if c != (0.0, 0.0)]
    side = [0.0] + [v for v in (float(x) for x in a.gate_side.split(",")) if v != 0.0]
    targets = [int(x) for x in a.gate_targets.split(",")]
    frames = [int(x) for x in a.gate_frames.split(",")]
    ref = {(t, c): (S.cams[c].photo(t), S.cams[c].moving_mask(t)) for t in frames for c in targets}
    errs, common = {}, {}  # (config, t) -> per-pixel abs error (CPU, fp16); (t, c) -> pixels coloured in EVERY config
    for tau0, s0 in cfg0:
        for c in a.src:
            S.cams[c].dt = (tau0, s0)
        col = S.colour()
        for c in targets:
            for ts in side:
                S.cams[c].dt = (ts, 0.0)
                key = f"cam0 {tau0 * 1000:+.0f}ms slope {s0 * 1000:+.0f}ms / cam{c} {ts * 1000:+.0f}ms"
                for t in frames:
                    cond = S.render(c, t, col)
                    ph, mv = ref[(t, c)]
                    m = (cond[..., 3] == 1) & ~mv
                    common[(t, c)] = m if (t, c) not in common else common[(t, c)] & m
                    errs[(key, t)] = ((cond[..., :3] - ph).abs().mean(-1) * 255).half().cpu()
            S.cams[c].dt = (0.0, 0.0)
        print(f"front {tau0 * 1000:+.0f} ms slope {s0 * 1000:+.0f} ms done", flush=True)
    for c in a.src:
        S.cams[c].dt = (0.0, 0.0)
    # every configuration is scored on the same pixels: a pixel set that shrinks with the change would favour any change
    res = {}
    for key in sorted({k for k, _ in errs}):
        c = int(key.split("/ cam")[1][0])
        sae = sum(float(errs[(key, t)][common[(t, c)].cpu()].float().sum()) for t in frames)
        px = sum(float(common[(t, c)].sum()) for t in frames)
        res[key] = dict(mae=sae / max(px, 1), px=px)
    print({k: round(v["mae"], 3) for k, v in res.items()}, flush=True)
    json.dump(dict(meta=meta, frames=frames, results=res, pixels="coloured and not moving in every configuration"),
              open(f"{out}/gate.json", "w"), indent=1)
    print(f"wrote {out}/gate.json")


def parse_dt(s):
    """'0:-0.02:0.02,2:0.01' -> {0: (-0.02, 0.02), 2: (0.01, 0.0)} (camera: tau seconds[: slope seconds])."""
    out = {}
    for x in filter(None, s.split(",")):
        v = x.split(":")
        out[int(v[0])] = (float(v[1]), float(v[2]) if len(v) > 2 else 0.0)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/waymo/processed/training")
    p.add_argument("--scene", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=100, help="exclusive; 100 = the runs' frames 0-99 (end_timestep 99 is "
                   "inclusive in DriveStudio); 0 = every frame")
    p.add_argument("--src_cams", default="0", help="cameras the run was trained on: the only colour source")
    p.add_argument("--hold", default="", help="comma list of source frames held out of training (never colour from them)")
    p.add_argument("--targets", default="1,2")
    p.add_argument("--shifts", default="0", help="metres along each target camera's x axis (+ = right)")
    p.add_argument("--cam_dt", default="", help="camera timing, 'cam:tau_s[:slope_s],...' (default all 0 = v1)")
    p.add_argument("--downscale", type=float, default=2.0)
    p.add_argument("--voxel", type=float, default=0.05, help="static points: one per voxel of this size (m)")
    p.add_argument("--splat", type=int, default=1, help="render splat radius in pixels")
    p.add_argument("--range", type=float, default=80.0, help="keep points within this horizontal distance of the ego car")
    p.add_argument("--move", type=float, default=1.0, help="an object is moving if its box centre spans this many metres")
    p.add_argument("--vis_cell", type=int, default=4, help="visibility depth-buffer cell (px)")
    p.add_argument("--vis_tol", type=float, default=0.05, help="visible if depth <= cell min * (1 + tol) + vis_slack")
    p.add_argument("--vis_slack", type=float, default=0.3)
    p.add_argument("--vis_dilate", type=int, default=0)
    p.add_argument("--check", action="store_true")
    p.add_argument("--check_frames", default="10,30,50,70,90")
    p.add_argument("--check_shifts", default="-3,3")
    p.add_argument("--gate", action="store_true")
    p.add_argument("--gate_cam0", default="0:0,-0.02:0,-0.04:0,-0.02:0.02,-0.02:-0.02", help="source timings, tau:slope (s)")
    p.add_argument("--gate_side", default="-0.03,-0.015,0,0.015,0.03", help="target-camera taus (s)")
    p.add_argument("--gate_targets", default="1,2")
    p.add_argument("--gate_frames", default="5,15,25,35,45,55,65,75,85,95")
    a = p.parse_args()
    a.src = [int(c) for c in a.src_cams.split(",")]
    a.hold = {int(t) for t in a.hold.split(",") if t}
    a.cam_dt = parse_dt(a.cam_dt)
    VIS.update(cell=a.vis_cell, tol=a.vis_tol, slack=a.vis_slack, dilate=bool(a.vis_dilate))
    if a.end <= 0:  # every frame the scene has
        a.end = len([f for f in os.listdir(f"{a.data_root}/{a.scene}/lidar") if f.endswith(".bin")])
    dt_tag = "".join(f"_c{c}{t * 1000:+.0f}" + (f"s{s * 1000:+.0f}" if s else "") for c, (t, s) in sorted(a.cam_dt.items())
                     if t or s)
    tag = f"v2_src{''.join(map(str, a.src))}_ds{a.downscale:g}_f{a.start}-{a.end}" + ("_dil" if a.vis_dilate else "") \
        + (f"_dt{dt_tag}" if dt_tag else "") + ("_gate" if a.gate else "")
    out = f"{a.data_root}/{a.scene}/lidar_cond/{tag}"
    os.makedirs(out, exist_ok=True)
    S = Condition(a)
    print(f"{a.scene}: {S.n_raw_static} static points -> {len(S.static)} after {a.voxel} m voxels; "
          f"{sum(len(l) for *_, l in S.dyn)} points on {len(S.boxes)} moving objects", flush=True)
    meta = dict(version=2, scene=a.scene, frames=[a.start, a.end], src_cams=a.src, hold=sorted(a.hold),
                cam_dt={str(c): list(v) for c, v in a.cam_dt.items()}, downscale=a.downscale, voxel=a.voxel, splat=a.splat,
                range=a.range, move=a.move, n_static=len(S.static), visibility=dict(VIS),
                depth="<name>_depth.png: uint16 cm along the camera axis, 0 = no point",
                moving_objects={k: b["cls"] for k, b in S.boxes.items()})
    if a.check:
        return check(a, S, out, meta)
    if a.gate:
        return gate(a, S, out, meta)
    col = S.colour()
    n = 0
    for c in [int(x) for x in a.targets.split(",")]:
        for s in [float(x) for x in a.shifts.split(",")]:
            for t in S.frames:
                if c in a.src and s == 0 and t not in a.hold:
                    continue  # its own photo coloured these points: would leak
                cond, depth = S.render(c, t, col, shift=s, with_depth=True)
                name = f"{t:03d}_{c}" + (f"_shift{s:+g}" if s else "")
                Image.fromarray(np.concatenate([to_u8(cond[..., :3]), to_u8(cond[..., 3:])], axis=2), "RGBA").save(f"{out}/{name}.png")
                cv2.imwrite(f"{out}/{name}_depth.png", (depth * 100).round().clamp(0, 65535).cpu().numpy().astype(np.uint16))
                n += 1
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    print(f"wrote {n} images (+ depth) to {out}")


if __name__ == "__main__":
    main()
