"""Tiến trình con render video quỹ đạo mới từ ``Renderer`` mức L2.

File này chứa:
- ``render_novel_video``: nạp ``Renderer`` qua ``load_renderer``, dựng hoặc đọc quỹ đạo (kể cả
  ``preset: chase``), dựng ``CameraSpec``, render từng khung và ghi nguyên tử ``novel.mp4``,
  ``trajectory.json``, ``novel.json`` vào thư mục đích; đo phần ảnh splat không phủ
  (``coverage`` của ``novel.json``) và, khi ``fixer: true``, ghi ảnh render và alpha của từng
  khung ra ``fixer_frames/`` cho vòng Fixer.
- ``estimate_road``: độ cao mặt đường dưới camera nguồn ở mọi khung, từ ảnh độ sâu render ở cỡ nhỏ.
- ``main``: điểm vào dòng lệnh ``python -m drive2sim.sim.render_video``.

Stage ``render.novel`` (``drive2sim/stages/render/novel.py``) gọi module này bằng ``run_logged``
để giải phóng VRAM sau khi render, cho phép huỷ giữa chừng, và giữ engine không phải nạp PyTorch.
Xem ARCHITECTURE mục 2.20, CONTRACTS mục 8.1.
"""

import argparse
import copy
import dataclasses
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import imageio.v2 as imageio
import numpy as np

from drive2sim.core import files
from drive2sim.core.schema import NovelRender, Trajectory
from drive2sim.engine.workdir import Workdir
from drive2sim.sim import chase
from drive2sim.sim import coverage as coverage_mod
from drive2sim.sim import trajectory as traj_mod
from drive2sim.sim.renderer import CameraSpec, Renderer, load_renderer
from drive2sim.stages.render.novel import (
    FIXER_DIR,
    META_FILE,
    TRAJECTORY_FILE,
    VIDEO_FILE,
    NovelParams,
    find_cameras_json,
)


def _find_cameras_json(run_dir: Path) -> Path:
    """Tìm ``cameras.json`` trong thư mục stage ``train.*`` của run (bọc ``find_cameras_json``)."""
    return find_cameras_json(run_dir)


def _apply_camera_overrides(
    base: CameraSpec,
    model: Optional[str],
    width: Optional[int],
    height: Optional[int],
    fov_deg: Optional[float],
) -> CameraSpec:
    """Tạo ``CameraSpec`` mới từ camera nguồn và các tham số ghi đè.

    Khi giữ nguyên mô hình ống kính và không truyền ``fov_deg``, ``fx/fy/cx/cy`` được co theo tỉ
    lệ kích thước mới. Khi đổi mô hình ống kính hoặc truyền ``fov_deg``, xoá ``fx/fy/cx/cy`` để
    ``prepare_virtual_camera`` tính lại K từ ``fov_deg`` và mô hình mới.
    """
    spec = copy.deepcopy(base)
    old_w, old_h = spec.width, spec.height
    new_w = int(width) if width is not None else old_w
    new_h = int(height) if height is not None else old_h
    new_model = model or spec.model
    model_changed = new_model != spec.model

    spec.model = new_model
    spec.width = new_w
    spec.height = new_h

    if model_changed or fov_deg is not None:
        intr: dict[str, Any] = {}
        if fov_deg is not None:
            intr["fov_deg"] = float(fov_deg)
        if new_model == "opencv_fisheye":
            for key in ("k1", "k2", "k3", "k4"):
                intr[key] = float(spec.intrinsics.get(key, 0.0)) if not model_changed else 0.0
            if not model_changed and "max_angle" in spec.intrinsics:
                intr["max_angle"] = float(spec.intrinsics["max_angle"])
        elif new_model == "ftheta" and "ftheta_parameters" in spec.intrinsics:
            intr["ftheta_parameters"] = copy.deepcopy(spec.intrinsics["ftheta_parameters"])
        spec.intrinsics = intr
    elif (new_w, new_h) != (old_w, old_h):
        sx = new_w / old_w
        sy = new_h / old_h
        for key, scale in (("fx", sx), ("cx", sx), ("fy", sy), ("cy", sy)):
            if key in spec.intrinsics:
                spec.intrinsics[key] = float(spec.intrinsics[key]) * scale
    return spec


def _resolve_trajectory_path(workdir: Workdir, raw_path: str) -> Path:
    """Giải đường dẫn file ``trajectory.json`` tương đối với ``workdir`` và chặn thoát ra ngoài."""
    candidate = Path(raw_path)
    target = (
        candidate.resolve() if candidate.is_absolute() else (workdir.root / candidate).resolve()
    )
    if workdir.root.resolve() not in target.parents and target != workdir.root.resolve():
        raise ValueError(f"file quỹ đạo phải nằm trong workdir: {raw_path}")
    if not target.is_file():
        raise FileNotFoundError(f"không tìm thấy file quỹ đạo: {raw_path}")
    return target


CHASE_SIZE = (1024, 576)  # cỡ làm việc của Fixer (16:9)
ROAD_SAMPLES = 20  # số khung render độ sâu để ước lượng mặt đường
ROAD_SAMPLE_WIDTH = 320  # chiều rộng ảnh độ sâu dùng để ước lượng mặt đường, pixel


def timeline_hz(timeline_us: list[int], synthetic: bool) -> float:
    """Tần số khung (khung/giây) của run; dòng thời gian giả hoặc quá ngắn thì 10 Hz."""
    if synthetic or len(timeline_us) < 2:
        return 10.0
    steps = np.diff(np.asarray(timeline_us, dtype=np.float64))
    steps = steps[steps > 0]
    return float(1e6 / np.median(steps)) if len(steps) else 10.0


def estimate_road(
    renderer: Renderer, cameras_json: dict[str, Any], camera_id: str, up: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Độ cao mặt đường (theo ``up``) dưới camera nguồn ở mọi khung của ``cameras.json``.

    Render độ sâu của camera nguồn ở cỡ nhỏ (rộng ``ROAD_SAMPLE_WIDTH``) tại khoảng
    ``ROAD_SAMPLES`` khung, lấy điểm của dải ảnh sát đáy (``chase.ground_points``) rồi
    ``chase.road_heights``. Camera không phải pinhole hoặc renderer không trả độ sâu thì dùng giả
    định camera cao 1,6 m.

    Returns:
        ``(độ cao float[F], có dùng giả định hay không)``.
    """
    recorded = traj_mod.recorded_poses(cameras_json, camera_id)
    positions = np.stack([pose[:3, 3] for pose in recorded])
    base = renderer.camera(camera_id)
    if base.model != "opencv_pinhole":
        return chase.road_heights(positions, {}, up)
    width = min(base.width, ROAD_SAMPLE_WIDTH)
    height = max(1, int(round(base.height * width / base.width)))
    small = _apply_camera_overrides(base, None, width, height, None)
    K = coverage_mod.pinhole_K(small.intrinsics, width, height)
    if K is None:
        return chase.road_heights(positions, {}, up)
    samples: dict[int, np.ndarray] = {}
    last = len(renderer.timeline_us) - 1
    for index in range(0, len(recorded), max(1, len(recorded) // ROAD_SAMPLES)):
        pose = recorded[index]
        try:
            out = renderer.render(
                small, pose, pose, renderer.timeline_us[min(index, last)], outputs=("depth",)
            )
        except ValueError:
            return chase.road_heights(positions, {}, up)
        samples[index] = chase.ground_points(out["depth"], K, pose)
    return chase.road_heights(positions, samples, up)


def render_novel_video(
    run_dir: Path,
    workdir: Workdir,
    params: NovelParams,
    out_dir: Path,
    device: str = "cuda",
    approaches_dir: Optional[Path] = None,
) -> NovelRender:
    """Render một video quỹ đạo mới và ghi ``novel.mp4``, ``trajectory.json``, ``novel.json``.

    Args:
        run_dir: Thư mục run.
        workdir: Thư mục làm việc.
        params: Tham số đã kiểm tra cho lần render này.
        out_dir: Thư mục đích ``render.novel/<render_id>/``.
        device: Thiết bị chạy model, mặc định ``"cuda"``.
        approaches_dir: Thư mục file approach (tuỳ chọn, dùng trong test).

    Returns:
        Bản ghi ``NovelRender`` đã ghi vào ``novel.json``.
    """
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.reset_peak_memory_stats()

    renderer = load_renderer(run_dir, workdir, device=device, approaches_dir=approaches_dir)
    camera_ids = getattr(renderer, "camera_ids", None)
    default_camera = camera_ids[0] if camera_ids else None

    try:
        cameras_json: Optional[dict[str, Any]] = json.loads(
            _find_cameras_json(run_dir).read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        if not params.trajectory_file:
            raise
        cameras_json = None  # quỹ đạo từ file không cần cameras.json; bỏ số đo mặt đất
    up = chase.up_axis(cameras_json) if cameras_json else None
    road: Optional[np.ndarray] = None
    assumed_road = False

    if params.trajectory_file:
        traj_path = _resolve_trajectory_path(workdir, params.trajectory_file)
        traj_data = json.loads(traj_path.read_text(encoding="utf-8"))
        Trajectory.model_validate(traj_data)
        cam_override, traj_fps, poses = traj_mod.from_file(traj_data, renderer.world_frame)
        camera_id = params.camera or cam_override.get("source_camera_id") or default_camera
        fps = float(traj_fps)
        model_override = params.model or cam_override.get("model")
        width_override = params.width or cam_override.get("width")
        height_override = params.height or cam_override.get("height")
        fov_override = (
            params.fov_deg if params.fov_deg is not None else cam_override.get("fov_deg")
        )
    else:
        assert cameras_json is not None
        camera_id = params.camera or default_camera or cameras_json["cameras"][0]["name"]
        num_frames = len(renderer.timeline_us)
        if params.frames is not None:
            start_f, end_f = params.frames
            if start_f < 0 or end_f < start_f or end_f >= num_frames:
                raise ValueError(
                    f"đoạn khung [{start_f}, {end_f}] nằm ngoài phạm vi 0..{num_frames - 1}"
                )
            frame_range = range(start_f, end_f + 1)
        else:
            frame_range = range(0, num_frames)
        offset = traj_mod.Offset(
            shift_right_m=params.shift_right_m,
            shift_up_m=params.shift_up_m,
            yaw_deg=params.yaw_deg,
            pitch_deg=params.pitch_deg,
        )
        poses = traj_mod.build(cameras_json, camera_id, frame_range, offset)
        fps = float(params.fps)
        model_override = params.model
        width_override = params.width
        height_override = params.height
        fov_override = params.fov_deg
        if params.preset == "chase":
            # Pose chase dựng từ quỹ đạo camera nguồn (offset bằng 0) và độ cao mặt đường.
            road, assumed_road = estimate_road(renderer, cameras_json, camera_id, up)
            ground = np.asarray([road[frame] for frame, _ in poses])
            hz = timeline_hz(renderer.timeline_us, renderer.synthetic_timeline)
            rig = chase.ChaseRig()
            if params.chase_distance_m is not None:
                rig = dataclasses.replace(rig, distance_m=params.chase_distance_m)
            if params.chase_elevation_deg is not None:
                rig = dataclasses.replace(rig, elevation_deg=params.chase_elevation_deg)
            chase_offset = (
                traj_mod.Offset(shift_right_m=params.chase_shift_right_m)
                if params.chase_shift_right_m
                else None
            )
            poses = traj_mod.chase_trajectory(poses, ground, up, hz, rig=rig, offset=chase_offset)
            model_override = params.model or "opencv_pinhole"
            width_override = params.width or CHASE_SIZE[0]
            height_override = params.height or CHASE_SIZE[1]
            if fov_override is None:
                fov_override = round(
                    chase.horizontal_fov(
                        chase.ChaseRig().vfov_deg, int(width_override), int(height_override)
                    ),
                    3,
                )

    if not poses:
        raise ValueError("quỹ đạo không có khung nào để render")
    if camera_id is None:
        raise ValueError("không xác định được camera nguồn cho lần render")

    base_cam = renderer.camera(camera_id)
    cam_spec = _apply_camera_overrides(
        base_cam, model_override, width_override, height_override, fov_override
    )
    if road is None and cameras_json is not None and up is not None:
        try:
            road, assumed_road = estimate_road(renderer, cameras_json, camera_id, up)
        except KeyError:
            road = None  # camera nguồn của file quỹ đạo không có trong cameras.json
    K_cover = (
        coverage_mod.pinhole_K(cam_spec.intrinsics, cam_spec.width, cam_spec.height)
        if cam_spec.model == "opencv_pinhole" and road is not None
        else None
    )
    outputs: tuple[str, ...] = ("rgb", "alpha")
    coverage_rows: list[dict[str, float]] = []
    fixer_dir = out_dir / FIXER_DIR
    if params.fixer:
        (fixer_dir / "render").mkdir(parents=True, exist_ok=True)
        (fixer_dir / "alpha").mkdir(parents=True, exist_ok=True)

    # Đuôi .mp4 để ffmpeg/imageio nhận định dạng MP4 trước khi đổi tên nguyên tử sang novel.mp4.
    video_part = out_dir / "novel.part.mp4"
    video_path = out_dir / VIDEO_FILE
    render_times_ms: list[float] = []
    total = len(poses)

    writer = imageio.get_writer(
        str(video_part),
        format="FFMPEG",
        mode="I",
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
    )
    try:
        for index, (frame, pose) in enumerate(poses, start=1):
            if frame < 0 or frame >= len(renderer.timeline_us):
                raise ValueError(
                    f"chỉ số khung {frame} nằm ngoài phạm vi 0..{len(renderer.timeline_us) - 1}"
                )
            timestamp_us = renderer.timeline_us[frame]
            if torch.cuda.is_available() and device != "cpu":
                torch.cuda.synchronize()
            started = time.perf_counter()
            try:
                frame_out = renderer.render(cam_spec, pose, pose, timestamp_us, outputs=outputs)
            except ValueError:
                if outputs == ("rgb",):
                    raise
                # Renderer không trả alpha: bỏ số đo vùng trống, vẫn render ảnh.
                if params.fixer and params.fixer_mode == "holes":
                    raise ValueError("fixer_mode holes cần renderer trả alpha") from None
                outputs = ("rgb",)
                frame_out = renderer.render(cam_spec, pose, pose, timestamp_us, outputs=outputs)
            if torch.cuda.is_available() and device != "cpu":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            render_times_ms.append(elapsed_ms)
            rgb_frame = np.asarray(frame_out["rgb"], dtype=np.uint8)
            writer.append_data(rgb_frame)
            alpha = frame_out.get("alpha")
            if alpha is not None:
                ground = None
                if K_cover is not None and road is not None and up is not None:
                    road_height = float(road[min(frame, len(road) - 1)])
                    ground = coverage_mod.ground_mask(
                        pose, K_cover, cam_spec.width, cam_spec.height, road_height, up
                    )
                coverage_rows.append(coverage_mod.frame_coverage(alpha, ground))
            if params.fixer:
                name = f"{index - 1:05d}.png"
                imageio.imwrite(fixer_dir / "render" / name, rgb_frame)
                alpha_u8 = np.ones(rgb_frame.shape[:2]) if alpha is None else alpha
                imageio.imwrite(
                    fixer_dir / "alpha" / name,
                    np.clip(np.round(np.asarray(alpha_u8) * 255), 0, 255).astype(np.uint8),
                )
            if index == 1 or index == total or index % 10 == 0:
                print(
                    f"[render.novel] khung {index}/{total} (frame={frame}, {elapsed_ms:.1f} ms)",
                    flush=True,
                )
    except BaseException:
        writer.close()
        video_part.unlink(missing_ok=True)
        raise
    writer.close()
    video_part.replace(video_path)

    camera_meta: dict[str, Any] = {
        "source_camera_id": cam_spec.source_camera_id,
        "model": cam_spec.model,
        "width": cam_spec.width,
        "height": cam_spec.height,
    }
    if fov_override is not None:
        camera_meta["fov_deg"] = float(fov_override)

    traj_doc = traj_mod.to_file(
        poses,
        camera=camera_meta,
        fps=fps,
        frame=renderer.world_frame,
        timeline_us=None if renderer.synthetic_timeline else renderer.timeline_us,
    )
    files.dump(Trajectory.model_validate(traj_doc), out_dir / TRAJECTORY_FILE)

    peak_vram_mb = 0
    if torch.cuda.is_available() and device != "cpu":
        peak_vram_mb = int(round(torch.cuda.max_memory_allocated() / (1024 * 1024)))

    renderer_warnings = list(getattr(renderer, "warnings", []))
    meta = NovelRender(
        render_id=params.render_id,
        name=params.name,
        created_utc=datetime.now(timezone.utc),
        params=params.model_dump(mode="json"),
        num_frames=total,
        width=cam_spec.width,
        height=cam_spec.height,
        model=cam_spec.model,
        camera=camera_id,
        render_ms_mean=round(float(np.mean(render_times_ms)), 2),
        peak_vram_mb=peak_vram_mb,
        synthetic_timeline=bool(renderer.synthetic_timeline),
        warnings=renderer_warnings,
        coverage=(
            coverage_mod.summarize(coverage_rows, K_cover is not None, assumed_road)
            if coverage_rows
            else None
        ),
    )
    files.dump(meta, out_dir / META_FILE)
    print(
        f"[render.novel] xong {params.render_id}: {total} khung, "
        f"{meta.render_ms_mean:.1f} ms/khung, VRAM đỉnh {peak_vram_mb} MiB",
        flush=True,
    )
    return meta


def main(argv: Optional[list[str]] = None) -> int:
    """Điểm vào dòng lệnh ``python -m drive2sim.sim.render_video``."""
    parser = argparse.ArgumentParser(description="Render video quỹ đạo mới bằng Renderer L2")
    parser.add_argument("--run-dir", type=Path, required=True, help="Thư mục run")
    parser.add_argument("--workdir", type=Path, required=True, help="Thư mục làm việc D2S_WORKDIR")
    parser.add_argument("--params", type=Path, required=True, help="File params.json của stage")
    parser.add_argument("--out", type=Path, required=True, help="Thư mục đích <render_id>/")
    parser.add_argument("--device", default="cuda", help="Thiết bị chạy (mặc định cuda)")
    args = parser.parse_args(argv)

    params_data = json.loads(args.params.read_text(encoding="utf-8"))
    params = NovelParams.model_validate(params_data)
    render_novel_video(
        run_dir=args.run_dir,
        workdir=Workdir(args.workdir),
        params=params,
        out_dir=args.out,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
