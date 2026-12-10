"""(drive2sim) Reality View (chase camera) từ PLY của Instant NuRec, cùng rig với ``render.novel``.

    <python môi trường chính> ncore_render_chase.py <merged.ply> <views.npz> --out <thư mục>
        --camera <sensor> [--distance-m 16.2] [--elevation-deg 16.9] [--shift-right-m 0]
        [--shift-up-m 0] [--pitch-deg 0] [--width 1024] [--height 576] [--fps <hz của clip>]
        [--frames A B] [--render-id <id>] [--keep-frames]

``views.npz`` do ``ncore_eval_export.py --every 1 --cameras <sensor>`` ghi (camera trước, pinhole).
Công cụ lấy pose camera nguồn từ đó, ước lượng độ cao mặt đường từ ảnh độ sâu render của chính PLY
(như ``drive2sim.sim.render_video.estimate_road``), dựng pose chase bằng
``drive2sim.sim.trajectory.chase_trajectory`` (cùng hàm với ``render.novel``) rồi vẽ bằng gsplat.
Ghi vào ``--out`` cùng tên file với ``render.novel``: ``novel.mp4``, ``novel.json`` và
``fixer_frames/{render,alpha}/NNNNNN.png`` (``--keep-frames``: cho vòng Fixer).

Bầu trời (NuRec ghi riêng trong ``*.sky.npz``, không nằm trong PLY) ghép qua ba bước, vì lấy mẫu
cubemap cần môi trường NuRec còn công cụ này chạy ở môi trường chính (như ``nurec_sky_eval.py``):

    <python chính> ncore_render_chase.py <ply> <views.npz> --camera <s> --out <d> \
        --export-views <d>/chase_views.npz              # chỉ tính pose chase, không vẽ
    <python NuRec> ncore_sky_views.py <d>/chase_views.npz <part00.sky.npz> \
        --out <d>/chase_sky.npz --max-side <cạnh dài của ảnh chase>
    <python chính> ncore_render_chase.py <ply> <views.npz> --camera <s> --out <d> \
        --sky-views <d>/chase_sky.npz                   # vẽ và ghép trời

Ba lệnh phải cùng tham số rig, cỡ ảnh và ``--frames``. Ghép theo ``composite_sky`` của
``ncore_sky_views.py`` (công thức của ``instant_nurec/predict/render_preview.py``), dùng affine màu
của camera nguồn. Phần numpy thuần (``source_from_views``, ``road_from_depth``,
``chase_poses_for``, ``chase_views``, ``load_sky_views``) tách khỏi phần GPU để test không cần
gsplat. Chưa chạy thật trên GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROAD_SAMPLES = 20  # số khung vẽ độ sâu để ước lượng mặt đường
ROAD_SAMPLE_WIDTH = 320


def source_from_views(
    views: dict[str, Any], camera: str, frames: Optional[tuple[int, int]] = None
) -> tuple[list[tuple[int, np.ndarray]], np.ndarray, list[int]]:
    """Pose camera → world của camera nguồn, ma trận nội và chỉ số dòng trong ``views``.

    Args:
        views: Nội dung ``views.npz`` (``camera``, ``frame``, ``viewmat``, ``K``).
        camera: Tên sensor NCore của camera nguồn (pinhole).
        frames: Đoạn ``(đầu, cuối)`` theo thứ tự khung của camera (0, 1, ...), tính cả hai đầu;
            ``None`` lấy hết.

    Returns:
        ``([(chỉ số khung, T_camera_world)], K của khung đầu, chỉ số dòng trong views)``.

    Raises:
        ValueError: Nếu camera không có trong views, hoặc đoạn khung rỗng.
    """
    rows = [i for i, name in enumerate(views["camera"]) if str(name) == camera]
    if not rows:
        raise ValueError(f"views không có camera {camera!r}")
    rows.sort(key=lambda i: int(views["frame"][i]))
    if frames is not None:
        rows = rows[frames[0] : frames[1] + 1]
    if not rows:
        raise ValueError(f"đoạn khung {frames} không có khung nào")
    poses = [
        (position, np.linalg.inv(np.asarray(views["viewmat"][i], dtype=np.float64)))
        for position, i in enumerate(rows)
    ]
    return poses, np.asarray(views["K"][rows[0]], dtype=np.float64), rows


def hz_from_timestamps(t_us: np.ndarray) -> float:
    """Tần số khung (khung/giây) từ mốc thời gian micro giây của camera nguồn; mặc định 10 Hz."""
    steps = np.diff(np.asarray(t_us, dtype=np.float64))
    steps = steps[steps > 0]
    return float(1e6 / np.median(steps)) if len(steps) else 10.0


def chase_poses_for(
    source: list[tuple[int, np.ndarray]],
    ground: np.ndarray,
    hz: float,
    rig_overrides: dict[str, float],
    offset_values: dict[str, float],
) -> list[tuple[int, np.ndarray]]:
    """Pose chase từ quỹ đạo nguồn, rig và dời, xoay như ``render.novel`` (cùng hàm).

    Trục lên của NCore world (gốc là pose xe khung đầu, hệ FLU) là ``+z``.

    Args:
        source: ``[(khung, T_camera_world)]`` của camera nguồn.
        ground: Độ cao mặt đường dưới camera nguồn, mỗi khung một số.
        hz: Tần số khung của clip.
        rig_overrides: Ghi đè trường của ``ChaseRig`` (``distance_m``, ``elevation_deg``).
        offset_values: ``shift_right_m``, ``shift_up_m``, ``pitch_deg`` của ``Offset``.

    Returns:
        ``[(khung, T_camera_world)]`` của chase camera.

    ``+z`` chỉ đúng là trục lên với clip KITTI-360 từ ``prep.ncore`` 0.3.0 (``rig_frame=pose``); clip
    cũ có world nghiêng theo camera ``image_00`` (khoảng 5°) nên chase nghiêng 4–8°: dựng lại clip.
    """
    from drive2sim.sim import chase
    from drive2sim.sim.trajectory import Offset, chase_trajectory

    rig = chase.ChaseRig(**rig_overrides)
    offset = Offset(**offset_values)
    up = np.array([0.0, 0.0, 1.0])
    return chase_trajectory(source, ground, up, hz, rig=rig, offset=offset)


def road_from_depth(
    source: list[tuple[int, np.ndarray]], K: np.ndarray, depths: dict[int, np.ndarray]
) -> tuple[np.ndarray, bool]:
    """Độ cao mặt đường dưới camera nguồn ở mọi khung, từ ảnh độ sâu của vài khung.

    Args:
        source: Quỹ đạo camera nguồn.
        K: Ma trận nội 3×3 đúng kích thước của các ảnh độ sâu.
        depths: ``{chỉ số khung trong source: ảnh độ sâu float[H, W]}``.

    Returns:
        ``(độ cao float[F], có dùng giả định camera cao 1,6 m hay không)``.
    """
    from drive2sim.sim import chase

    up = np.array([0.0, 0.0, 1.0])
    positions = np.stack([pose[:3, 3] for _, pose in source])
    samples = {i: chase.ground_points(d, K, source[i][1]) for i, d in depths.items()}
    return chase.road_heights(positions, samples, up)


def sky_files(ply: Path) -> list[Path]:
    """File bầu trời ``*.sky.*`` nằm cạnh PLY (NuRec ghi riêng, không nằm trong PLY)."""
    return sorted(ply.parent.glob("*.sky.*"))


def chase_views(
    poses: list[tuple[int, np.ndarray]], K: np.ndarray, width: int, height: int, camera: str
) -> dict[str, np.ndarray]:
    """View của các camera chase theo định dạng ``views.npz`` mà ``ncore_sky_views.py`` đọc.

    ``camera`` là sensor nguồn, để ``ncore_sky_views.py`` lấy affine màu của camera đó. Không có
    ảnh: ``height``, ``width`` cho cỡ ảnh thay cho ``image``.

    Args:
        poses: ``(khung, c2w 4×4)`` của từng ảnh chase, như ``chase_poses_for`` trả về.
        K: Ma trận nội 3×3 của ảnh chase.
        width: Chiều rộng ảnh chase.
        height: Chiều cao ảnh chase.
        camera: Sensor NCore của camera nguồn.
    """
    n = len(poses)
    return {
        "camera": np.array([camera] * n),
        "frame": np.array([frame for frame, _ in poses], np.int64),
        "viewmat": np.stack([np.linalg.inv(pose) for _, pose in poses]).astype(np.float64),
        "K": np.repeat(np.asarray(K, np.float64)[None], n, 0),
        "radial": np.zeros((n, 4), np.float64),
        "model": np.array(["pinhole"] * n),
        "height": np.full(n, height, np.int64),
        "width": np.full(n, width, np.int64),
    }


def load_sky_views(path: Path, count: int, width: int, height: int) -> tuple[list, np.ndarray]:
    """Đọc ``chase_sky.npz`` của ``ncore_sky_views.py``: ảnh trời ``float32[H, W, 3]`` và affine.

    Ảnh trời khác cỡ ảnh chase (``--max-side`` nhỏ hơn cạnh dài) thì phóng về cỡ đó.

    Raises:
        ValueError: Số view khác số ảnh chase (ba lệnh không cùng ``--frames`` hay rig).
    """
    with np.load(path, allow_pickle=True) as npz:
        skies, affine = list(npz["sky"]), npz["affine"].astype(np.float32)
    if len(skies) != count:
        raise ValueError(
            f"{path.name} có {len(skies)} view, chase có {count} ảnh: chạy --export-views và "
            "--sky-views với cùng tham số rig, cỡ ảnh và --frames"
        )
    out = []
    for sky in skies:
        sky = np.asarray(sky, np.float32)
        if sky.shape[:2] != (height, width):
            import cv2

            sky = cv2.resize(sky, (width, height), interpolation=cv2.INTER_LINEAR)
        out.append(sky)
    return out, affine


# --------------------------------------------------------------------------------- phần GPU
def _rasterize(gaussians: tuple, viewmat: np.ndarray, K: np.ndarray, w: int, h: int, mode: str):
    import torch
    from gsplat import rasterization

    means, quats, scales, opac, colors = gaussians
    dev = means.device
    with torch.no_grad():
        out, alpha, _ = rasterization(
            means, quats, scales, opac, colors,
            torch.from_numpy(viewmat.astype(np.float32))[None].to(dev),
            torch.from_numpy(K.astype(np.float32))[None].to(dev),
            w, h, render_mode=mode, packed=False,
        )  # fmt: skip
    return out[0], alpha[0, ..., 0]


def main(argv: Optional[list[str]] = None) -> int:
    """Điểm vào dòng lệnh."""
    p = argparse.ArgumentParser()
    p.add_argument("ply")
    p.add_argument("views")
    p.add_argument("--out", required=True)
    p.add_argument("--camera", required=True, help="sensor NCore của camera nguồn (pinhole)")
    p.add_argument("--distance-m", type=float, default=None)
    p.add_argument("--elevation-deg", type=float, default=None)
    p.add_argument("--shift-right-m", type=float, default=0.0)
    p.add_argument("--shift-up-m", type=float, default=0.0)
    p.add_argument("--pitch-deg", type=float, default=0.0)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=576)
    p.add_argument("--fps", type=float, default=None, help="mặc định: tần số khung của clip")
    p.add_argument("--frames", type=int, nargs=2, default=None)
    p.add_argument("--render-id", default="00000000-000000-0000")
    p.add_argument("--keep-frames", action="store_true", help="ghi fixer_frames/{render,alpha}")
    p.add_argument("--export-views", help="chỉ ghi pose chase ra file này cho ncore_sky_views.py")
    p.add_argument("--sky-views", help="chase_sky.npz của ncore_sky_views.py: ghép trời")
    a = p.parse_args(argv)
    if a.export_views and a.sky_views:
        p.error("--export-views và --sky-views là hai bước riêng")
    # Kiểm trước khi vẽ: NovelRender chỉ kiểm render_id lúc ghi novel.json, sau cả lượt vẽ.
    from drive2sim.core import identifiers

    try:
        identifiers.check_render_id(a.render_id)
    except ValueError as error:
        p.error(str(error))

    import imageio.v2 as imageio
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ncore_eval_render import load_ply
    from ncore_sky_views import composite_sky

    from drive2sim.core import files
    from drive2sim.core.schema import NovelRender
    from drive2sim.sim import chase
    from drive2sim.sim import coverage as coverage_mod
    from drive2sim.stages.render.novel import FIXER_DIR, META_FILE, VIDEO_FILE

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.sky_views and not a.export_views:
        for path in sky_files(Path(a.ply)):
            print(f"CẢNH BÁO: không ghép trời {path.name}: cần --export-views rồi --sky-views",
                  flush=True)  # fmt: skip
    with np.load(a.views, allow_pickle=True) as npz:
        views = {k: npz[k] for k in npz.files}
    source, K_src, rows = source_from_views(views, a.camera, tuple(a.frames) if a.frames else None)
    if str(views["model"][rows[0]]) != "pinhole":
        raise ValueError(f"camera {a.camera} không phải pinhole; chase cần camera nguồn pinhole")
    hz = hz_from_timestamps(views["t_us"][rows])
    fps = a.fps or hz
    gaussians = load_ply(Path(a.ply), "cuda")

    # Độ cao mặt đường: vẽ độ sâu camera nguồn ở cỡ nhỏ tại ~ROAD_SAMPLES khung
    src_h, src_w = views["image"][rows[0]].shape[:2]
    sw = min(src_w, ROAD_SAMPLE_WIDTH)
    sh = max(1, round(src_h * sw / src_w))
    K_small = K_src.copy()
    K_small[0] *= sw / src_w
    K_small[1] *= sh / src_h
    depths = {}
    for i in range(0, len(source), max(1, len(source) // ROAD_SAMPLES)):
        out_depth, _ = _rasterize(
            gaussians, np.linalg.inv(source[i][1]), K_small, sw, sh, "RGB+ED"
        )
        depths[i] = out_depth[..., 3].cpu().numpy()
    road, assumed = road_from_depth(source, K_small, depths)

    rig = {
        k: v for k, v in (("distance_m", a.distance_m), ("elevation_deg", a.elevation_deg)) if v
    }
    offset = {
        "shift_right_m": a.shift_right_m,
        "shift_up_m": a.shift_up_m,
        "pitch_deg": a.pitch_deg,
    }
    poses = chase_poses_for(source, road, hz, rig, offset)

    hfov = chase.horizontal_fov(chase.ChaseRig().vfov_deg, a.width, a.height)
    fx = a.width / (2 * np.tan(np.radians(hfov) / 2))
    K = np.array([[fx, 0, a.width / 2], [0, fx, a.height / 2], [0, 0, 1]])
    if a.export_views:
        np.savez(a.export_views, **chase_views(poses, K, a.width, a.height, a.camera))
        print(f"wrote {a.export_views}: {len(poses)} views", flush=True)
        return 0
    skies, affines = (
        load_sky_views(Path(a.sky_views), len(poses), a.width, a.height)
        if a.sky_views
        else (None, None)
    )
    frames_dir = out / FIXER_DIR
    if a.keep_frames:
        (frames_dir / "render").mkdir(parents=True, exist_ok=True)
        (frames_dir / "alpha").mkdir(parents=True, exist_ok=True)
        (frames_dir / "ground").mkdir(parents=True, exist_ok=True)  # cho novel_metrics.py
    part = out / "novel.part.mp4"
    writer = imageio.get_writer(str(part), format="FFMPEG", mode="I", fps=fps, codec="libx264",
                                pixelformat="yuv420p", macro_block_size=1)  # fmt: skip
    rows_cov, times = [], []
    up = np.array([0.0, 0.0, 1.0])
    for n, (frame, pose) in enumerate(poses):
        began = time.perf_counter()
        rgb, alpha = _rasterize(gaussians, np.linalg.inv(pose), K, a.width, a.height, "RGB")
        alpha_np = alpha.clamp(0, 1).cpu().numpy()
        rgb_np = rgb.clamp(0, 1).cpu().numpy()
        if skies is not None:
            rgb_np = composite_sky(rgb_np, alpha_np, skies[n], affines[n])
        rgb8 = (rgb_np * 255).round().astype(np.uint8)
        times.append((time.perf_counter() - began) * 1000)
        writer.append_data(rgb8)
        ground = coverage_mod.ground_mask(pose, K, a.width, a.height, float(road[n]), up)
        rows_cov.append(coverage_mod.frame_coverage(alpha_np, ground))
        if a.keep_frames:
            imageio.imwrite(frames_dir / "render" / f"{n:06d}.png", rgb8)
            imageio.imwrite(
                frames_dir / "alpha" / f"{n:06d}.png", (alpha_np * 255).astype(np.uint8)
            )
            ground_u8 = ground.astype(np.uint8) * 255
            imageio.imwrite(frames_dir / "ground" / f"{n:06d}.png", ground_u8)
        print(f"progress {n + 1}/{len(poses)}", flush=True)
    writer.close()
    part.replace(out / VIDEO_FILE)
    meta = NovelRender(
        render_id=a.render_id, created_utc=datetime.now(timezone.utc),
        params={"fps": fps, "preset": "chase", "source": "nurec", "camera": a.camera,
                "sky": bool(a.sky_views)},
        num_frames=len(poses), width=a.width, height=a.height, model="opencv_pinhole",
        camera=a.camera, render_ms_mean=float(np.mean(times)),
        peak_vram_mb=int(torch.cuda.max_memory_allocated() / 2**20),
        coverage=coverage_mod.summarize(rows_cov, True, assumed),
    )  # fmt: skip
    files.dump(meta, out / META_FILE)
    (out / "chase_nurec.json").write_text(json.dumps({"hz": hz, "road_assumed": assumed}) + "\n")
    print(f"wrote {out / VIDEO_FILE}: {len(poses)} frames", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
