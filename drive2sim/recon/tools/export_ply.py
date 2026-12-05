"""Export a drivestudio checkpoint to a standard 3DGS .ply (INRIA layout) + metadata sidecar.

Exports the static Background node in drivestudio's world frame (no normalisation, unlike
utils/misc.export_gaussians_to_ply). Optionally also bakes the dynamic actors at one frame:
RigidNodes (vehicles) and drive2sim's BezierNodes (BezierGS; positions from bezier_export.py).

    python export_ply.py --ckpt <log_dir>/checkpoint_final.pth --out <dir> [--rigid_frame 0]
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import torch
from plyfile import PlyData, PlyElement

from drive2sim.recon.tools import bezier_export
from drive2sim.recon.tools import time_varying_export as tv


def quat_to_mat(q):  # wxyz -> 3x3
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def quat_mul(a, b):  # wxyz
    aw, ax, ay, az = a.unbind(-1); bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def gaussians_from_state(sd):
    means = sd["_means"].float()
    scales = sd["_scales"].float()
    if scales.shape[1] == 1:          # ball gaussians
        scales = scales.repeat(1, 3)
    quats = torch.nn.functional.normalize(sd["_quats"].float(), dim=-1)
    # flatten(start_dim=1) thay reshape(N, -1): lớp bị prune hết (N=0) thì -1 mơ hồ và reshape lỗi
    f_dc = sd["_features_dc"].float().flatten(start_dim=1)                    # (N,3)
    f_rest = sd["_features_rest"].float()                                     # (N,K,3)
    f_rest = f_rest.transpose(1, 2).flatten(start_dim=1)                      # INRIA order: (N,3*K)
    opac = sd["_opacities"].float().reshape(-1, 1)                            # logit
    return dict(means=means, scales=scales, quats=quats, f_dc=f_dc, f_rest=f_rest, opac=opac)


def bezier_gaussians_at_frame(sd: dict, frame: int) -> dict:
    """BezierNodes gaussians placed in the world at ``frame``, only actors visible at that frame.

    Quaternions are stored in the world frame already (BezierGS does not rotate them with the
    actor), so only the means change.
    """
    arrays = {k: v.detach().cpu().numpy() for k, v in sd.items()}
    times = bezier_export.timestamps(arrays)
    means, valid = bezier_export.means_at(arrays, float(times[frame]))
    g = gaussians_from_state(dict(sd, _means=torch.from_numpy(means).float()))
    keep = torch.from_numpy(valid)
    return {k: v[keep] for k, v in g.items()}


CAMERAS_FILE = "cameras.json"


def up_axis_from_cameras(path):
    """Trục "lên" của hệ world, suy từ pose camera (``cameras.json`` cạnh checkpoint), ví dụ ``-y``.

    Hệ world của DriveStudio lấy theo camera trước ở khung đầu, nên trục lên tuỳ dataset: nuScenes,
    KITTI, PandaSet... (extrinsic kiểu OpenCV) là ``-y``; Waymo là ``+z``. Camera gắn trên xe gần
    thẳng đứng, nên lấy trung bình hướng lên của mọi camera (``-y`` của camera OpenCV) rồi chọn trục
    gần nhất. ``None`` nếu không có file hoặc không có camera.
    """
    if not os.path.isfile(path):
        return None
    total = np.zeros(3)
    for camera in json.load(open(path)).get("cameras", []):
        for c2w in camera.get("c2w", []):
            total -= np.asarray(c2w, dtype=float).reshape(4, 4)[:3, 1]
    if not total.any():
        return None
    index = int(np.argmax(np.abs(total)))
    return ("+" if total[index] > 0 else "-") + "xyz"[index]


def ply_comment(up):
    """Dòng ``comment`` trong phần đầu PLY; trang Xem 3D đọc trục lên từ đây khi kéo thả file."""
    return (f"drive2sim up={up} " if up else "drive2sim ") + "frame=drivestudio_world units=m"


def write_ply(g, path, up=None):
    n = len(g["means"])
    cols = [g["means"], torch.zeros(n, 3), g["f_dc"], g["f_rest"], g["opac"], g["scales"], g["quats"]]
    data = torch.cat(cols, 1).cpu().numpy().astype(np.float32)
    names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(g["f_dc"].shape[1])]
             + [f"f_rest_{i}" for i in range(g["f_rest"].shape[1])] + ["opacity"]
             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    arr = np.empty(n, dtype=[(k, "f4") for k in names])
    for i, k in enumerate(names):
        arr[k] = data[:, i]
    # drive2sim: tag the frame so viewers (Studio's 3D page) pick the right up axis on import.
    PlyData([PlyElement.describe(arr, "vertex")], comments=[ply_comment(up)]).write(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rigid_frame", type=int, default=-1, help="bake RigidNodes at this frame (-1 = skip)")
    ap.add_argument("--min_opacity", type=float, default=0.005)
    # drive2sim: PVG background keeps only long-lived gaussians (static scene); 0 keeps all
    ap.add_argument("--static_min_life_frames", type=float, default=tv.DEFAULT_MIN_LIFE_FRAMES)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # own DriveStudio checkpoint (numpy scalars inside; PyTorch >= 2.6 needs weights_only=False)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    models = ck["models"]
    print("nodes in checkpoint:", list(models.keys()))

    parts, stats = [], {}
    bg = gaussians_from_state(models["Background"])
    time_varying = None
    if tv.is_pvg_state(models["Background"]):
        # drive2sim: raw PVG state is every gaussian at its own life peak, car trails included;
        # keep the long-lived (static) ones (recon/tools/time_varying_export.py)
        interval = tv.pvg_time_interval(Path(os.path.dirname(a.ckpt)) / "config.yaml")
        if interval is None:
            interval = tv.DEFAULT_TIME_INTERVAL
            print(f"config.yaml không có time_interval của PVG, dùng {interval}")
        mask, time_varying = tv.static_mask(
            models["Background"]["_betas"].float().cpu().numpy(), interval, a.static_min_life_frames
        )
        mask = torch.from_numpy(mask)
        bg = {k: v[mask] for k, v in bg.items()}
        print("PVG static background:", json.dumps(time_varying))
    parts.append(bg); stats["Background"] = len(bg["means"])

    if a.rigid_frame >= 0 and "RigidNodes" in models:
        sd = models["RigidNodes"]
        g = gaussians_from_state(sd)
        ids = sd["points_ids"][:, 0].long()                       # drivestudio saves it as "points_ids"
        q_ins = torch.nn.functional.normalize(sd["instances_quats"][a.rigid_frame].float(), dim=-1)[ids]
        t_ins = sd["instances_trans"][a.rigid_frame].float()[ids]
        g["means"] = (quat_to_mat(q_ins) @ g["means"][..., None])[..., 0] + t_ins
        g["quats"] = torch.nn.functional.normalize(quat_mul(q_ins, g["quats"]), dim=-1)
        visible = sd["instances_fv"][a.rigid_frame].bool()[ids]   # only actors present at that frame
        g = {k: v[visible] for k, v in g.items()}
        # NOTE: f_rest (view-dependent SH) is not rotated; fine for a quick look, slightly wrong colours off-axis.
        parts.append(g); stats[f"RigidNodes@frame{a.rigid_frame}"] = len(g["means"])

    bezier = models.get("BezierNodes", {})
    if a.rigid_frame >= 0 and "_control_points" in bezier and len(bezier["_control_points"]):
        g = bezier_gaussians_at_frame(bezier, a.rigid_frame)
        parts.append(g)
        stats[f"BezierNodes@frame{a.rigid_frame}"] = len(g["means"])

    allg = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    keep = torch.sigmoid(allg["opac"][:, 0]) > a.min_opacity
    allg = {k: v[keep] for k, v in allg.items()}
    ply_path = os.path.join(a.out, "scene.ply")
    up = up_axis_from_cameras(os.path.join(os.path.dirname(a.ckpt), CAMERAS_FILE))
    write_ply(allg, ply_path, up)

    s = torch.exp(allg["scales"]).max(1).values
    sidecar = {
        "source_checkpoint": os.path.abspath(a.ckpt),
        "step": int(ck.get("step", -1)),
        "frame": "drivestudio world frame (as stored in the checkpoint; no normalisation)",
        "up_axis": up,
        "units": "metres",
        "layout": "INRIA 3DGS: xyz, f_dc(SH0), f_rest(SH1-3, channel-major), opacity(logit), scale(log), rot(wxyz)",
        "dynamic_actors": (
            "excluded" if a.rigid_frame < 0
            else f"RigidNodes/BezierNodes baked at frame {a.rigid_frame}"
        ),
        "num_gaussians_per_node": stats,
        "time_varying": time_varying,  # drive2sim: PVG static selection, null for other models
        "num_gaussians_written": int(keep.sum()),
        "file_size_mb": round(os.path.getsize(ply_path) / 2**20, 1),
        "asset_health": {
            "near_transparent_lt_0.05": int((torch.sigmoid(allg["opac"][:, 0]) < 0.05).sum()),
            "oversized_gt_5m": int((s > 5).sum()),
            "max_scale_m": float(s.max()),
        },
    }
    json.dump(sidecar, open(os.path.join(a.out, "scene.json"), "w"), indent=2)
    print(json.dumps(sidecar, indent=2))


if __name__ == "__main__":
    main()
