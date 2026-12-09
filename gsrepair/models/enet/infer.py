"""Standalone ENet inference & side-by-side dynamic video renderer.

Runs any saved single-arm checkpoint (e.g. weights/enet/sB_12.pt) or shard bundle
on a DriveStudio Street Gaussians scene under the full-fix protocol.

Usage (drivestudio conda env):
  python models/enet/infer.py --weights weights/enet/sB_12.pt --scene 258
  python models/enet/infer.py --weights weights/enet/sB_12.pt --scene 258 --video --shifts=-3.0,3.0,0.0
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np
import torch

import eval as E  # noqa: E402
import features as D  # noqa: E402
import paths  # noqa: E402
import protocol as P  # noqa: E402


def infer_arm_name(weights_path: Path, explicit_arm: str) -> str:
    if explicit_arm:
        P.parse_arm(explicit_arm)
        return explicit_arm
    stem = weights_path.stem
    if stem in E.ARMS:
        return stem
    for arm in E.ARMS:
        if stem.startswith(f"{arm}_") or stem.endswith(f"_{arm}"):
            return arm
    raise ValueError(f"Could not infer arm id from {weights_path.name}; pass --arm explicitly (e.g. --arm sB_12)")


def load_weights(weights_path: Path, arm: str) -> tuple[dict, int]:
    obj = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "models" in obj and arm in obj["models"]:
        return obj["models"][arm], int(obj.get("step", -1))
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"], int(obj.get("step", -1))
    return obj, -1


def to_u8(t_hwc: torch.Tensor) -> np.ndarray:
    return (t_hwc.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)


def shift_tag(sh: float) -> str:
    if abs(sh) < 1e-6:
        return "front_0m"
    sign = "p" if sh > 0 else "m"
    return f"shift_{sign}{abs(sh):g}m".replace(".", "p")


def compose_pair(left_rgb: np.ndarray, right_rgb: np.ndarray, scene: str, label: str, sh: float, t: int, n_frames: int) -> np.ndarray:
    import cv2
    h, w, _ = left_rgb.shape
    bar_h, div_w = 40, 2
    canvas = np.zeros((h + bar_h, w * 2 + div_w, 3), dtype=np.uint8)
    canvas[:bar_h, :] = (20, 24, 32)
    canvas[bar_h:, :w] = left_rgb
    canvas[bar_h:, w : w + div_w] = (230, 235, 245)
    canvas[bar_h:, w + div_w :] = right_rgb

    font = cv2.FONT_HERSHEY_SIMPLEX
    sh_txt = "0.0 m (front)" if abs(sh) < 1e-6 else f"{sh:+.1f} m shift"
    cv2.putText(canvas, "clean_base", (14, 27), font, 0.68, (215, 225, 238), 2, cv2.LINE_AA)
    meta = f"Scene {scene}  |  {sh_txt}  |  t = {t:02d}/{n_frames - 1:02d}"
    (tw, _), _ = cv2.getTextSize(meta, font, 0.62, 2)
    cv2.putText(canvas, meta, ((canvas.shape[1] - tw) // 2, 27), font, 0.62, (145, 210, 255), 2, cv2.LINE_AA)
    (rw, _), _ = cv2.getTextSize(label, font, 0.68, 2)
    cv2.putText(canvas, label, (canvas.shape[1] - rw - 14, 27), font, 0.68, (120, 240, 175), 2, cv2.LINE_AA)
    return canvas


def encode_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 10, crf: int = 18):
    import imageio_ffmpeg
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    tmp = out_path.with_suffix(".tmp.mp4")
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    try:
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.flush()
    finally:
        proc.stdin.close()
    err = proc.stderr.read()
    proc.stderr.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err.decode('utf-8', errors='replace')}")
    os.replace(tmp, out_path)


def render_seq(W, shifts: list[float], n_frames: int) -> dict[float, list[np.ndarray]]:
    out = {sh: [] for sh in shifts}
    with torch.no_grad():
        for sh in shifts:
            for t in range(n_frames):
                res, img, cam = W.sc.render(W.sc.all_set, t, held_out=True, shift=sh, grad=False)
                assert (int(cam["cam_id"].flatten()[0]), int(img["frame_idx"].flatten()[0])) == (0, t)
                out[sh].append(to_u8(W.down(res["rgb"])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="Path to ENet .pt checkpoint (e.g. weights/enet/sB_12.pt)")
    ap.add_argument("--arm", default="", help="Arm id (e.g. sB_12, sB_3, sI_12, pB_12); auto-detected if omitted")
    ap.add_argument("--scene", required=True, help="Waymo scene id (e.g. 258, 724, 775)")
    ap.add_argument("--out", default=str(paths.RESULTS_DIR / "infer"), help="Output directory")
    ap.add_argument("--video", action="store_true", help="Render side-by-side clean_base vs edited MP4 videos")
    ap.add_argument("--shifts", default="-3.0,3.0,0.0", help="Comma-separated lateral shifts in metres (for --video)")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--n-frames", type=int, default=100)
    ap.add_argument("--save-delta", action="store_true", help="Save edited Gaussian parameter delta .pt")
    ap.add_argument("--allow-test", action="store_true", help="Allow running on sealed test split scenes")
    args = ap.parse_args()

    wpath = Path(args.weights)
    arm = infer_arm_name(wpath, args.arm)
    protocol = P.load_protocol()
    if args.scene in protocol["test"] and not args.allow_test:
        raise ValueError(f"Scene {args.scene} is in the sealed test split; pass --allow-test explicitly to evaluate it.")

    state, step = load_weights(wpath, arm)
    label = f"{arm} @ step {step}" if step > 0 else arm
    P.configure(protocol)
    draws = E.feedback_draws()
    kind, _ = E.ARMS[arm]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    W = D.S.Views(args.scene)
    fs = {"tree": D.E.build_tree(W.spatial_coords())}
    with torch.no_grad():
        for views, _ in draws:
            for v in views:
                W.shifted(v)
    clean_score = D.S.score(W)
    print(f"Scene {args.scene} clean_base: PSNR={clean_score['psnr']:.2f} LPIPS={clean_score['lpips']:.4f} Unseen={clean_score['unseen']:.4f}", flush=True)

    shifts = [float(x.strip()) for x in args.shifts.split(",") if x.strip()]
    clean_frames = render_seq(W, shifts, args.n_frames) if args.video else None

    windows = D.load20(args.scene, mmap=True)
    vox = D.N.to(D.N.build_vox(W.spatial_coords()), "cuda") if kind[0] == "s" else None
    net = D.make(kind).cuda().eval().requires_grad_(False)
    net.load_state_dict(state)
    try:
        delta = E.merged(W, net, fs, windows, draws, arm, vox=vox)
        if args.save_delta:
            dp = out_dir / f"scene{args.scene}_{arm}_delta.pt"
            torch.save({k: v.cpu() for k, v in delta.items()}, dp)
            print(f"Saved Gaussian delta to {dp}", flush=True)
        W.set_params({k: W.base[k] + v for k, v in delta.items()})
        edit_score = D.S.score(W)
        print(
            f"Scene {args.scene} {label}: "
            f"PSNR={edit_score['psnr']:.2f} ({edit_score['psnr'] - clean_score['psnr']:+.2f}) | "
            f"LPIPS={edit_score['lpips']:.4f} ({clean_score['lpips'] - edit_score['lpips']:+.4f}) | "
            f"Unseen={edit_score['unseen']:.4f} ({clean_score['unseen'] - edit_score['unseen']:+.4f})",
            flush=True,
        )
        edit_frames = render_seq(W, shifts, args.n_frames) if args.video else None
        del delta
    finally:
        W.restore()
        del net, vox, windows, W, fs
        gc.collect()
        torch.cuda.empty_cache()

    files = {}
    if args.video and clean_frames is not None and edit_frames is not None:
        for sh in shifts:
            paired = [
                compose_pair(clean_frames[sh][t], edit_frames[sh][t], args.scene, label, sh, t, args.n_frames)
                for t in range(args.n_frames)
            ]
            mp4 = out_dir / f"scene{args.scene}_{shift_tag(sh)}_{arm}.mp4"
            encode_mp4(paired, mp4, fps=args.fps)
            files[str(sh)] = mp4.name
            print(f"Wrote {mp4}", flush=True)

    summary = dict(
        scene=args.scene, arm=arm, step=step, weights=str(wpath),
        clean_base=clean_score, edited=edit_score, videos=files,
        elapsed_s=round(time.monotonic() - t0, 1),
    )
    meta_path = out_dir / f"scene{args.scene}_{arm}.json"
    meta_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved metrics to {meta_path}", flush=True)


if __name__ == "__main__":
    main()
