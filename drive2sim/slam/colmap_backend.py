"""Ước lượng ego pose bằng COLMAP tuần tự với camera đã hiệu chuẩn.

Luồng:
1. ``prepare_spec``: đặt ảnh camera tham chiếu vào ``work/images`` (liên kết mềm, tên theo khung),
   quy đổi intrinsics sang COLMAP, kèm LiDAR nếu có.
2. ``run_worker``: chạy ``colmap_worker.py`` bằng Python có pycolmap (``slam_python``).
3. ``postprocess``: chọn pose các khung đã đăng ký, nội suy khung thiếu, tính scale metric, đổi
   camera → ego bằng extrinsics, đưa khung 0 về đơn vị, ghi ``poses.txt`` + ``slam_report.json``.

Rig nhiều camera: chỉ chạy camera tham chiếu; camera khác lấy pose qua extrinsics khi ingest.

File này chứa ``slam_python``, ``prepare_spec``, ``run_worker``, ``postprocess``, ``run``.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Optional

from drive2sim.core import subprocs
from drive2sim.ingest.readers.geometry import format_matrix4
from drive2sim.slam import SlamError, SlamParams
from drive2sim.slam.geometry import (
    DEFAULT_CAMERA_HEIGHT_M,
    invert_rigid,
    mat_mul4,
    scale_from_camera_height,
    scale_from_depth_ratios,
)
from drive2sim.slam.source import SlamCamera, SlamSource, colmap_camera

Mat4 = list[list[float]]
Progress = Callable[[float, float, str], None]
WORKER = Path(__file__).with_name("colmap_worker.py")
POSES_NAME = "poses.txt"
REPORT_NAME = "slam_report.json"
_MAX_SCALE_POINTS = 4000


def slam_python() -> Optional[str]:
    """Tìm Python có pycolmap từ biến môi trường, Python hiện tại hoặc conda.

    Returns:
        Đường dẫn Python, hoặc ``None`` nếu không tìm thấy Python nào có pycolmap.
    """
    env = os.environ.get("D2S_SLAM_PYTHON")
    if env:
        return env
    if importlib.util.find_spec("pycolmap") is not None:
        return sys.executable
    home = Path.home()
    for base in ("miniconda3", "anaconda3", "miniforge3", "mambaforge"):
        candidate = home / base / "envs" / "drive2sim" / "bin" / "python"
        if candidate.is_file():
            return str(candidate)
    return None


def prepare_spec(
    cam: SlamCamera, source: SlamSource, work_dir: Path, params: SlamParams
) -> dict[str, object]:
    """Dựng ``spec.json`` cho worker và đặt ảnh vào ``work_dir/images``.

    Returns:
        Spec (cũng đã ghi ra ``work_dir/spec.json``).
    """
    model, cparams = colmap_camera(cam)
    files = cam.image_files[: params.max_frames] if params.max_frames else list(cam.image_files)
    if len(files) < 3:
        raise SlamError(f"camera {cam.camera_id} chỉ có {len(files)} ảnh; cần ≥ 3")
    image_dir = work_dir / "images"
    if image_dir.exists():
        raise SlamError(f"thư mục làm việc đã có: {image_dir}; chọn output mới")
    image_dir.mkdir(parents=True)
    names = []
    for idx, src in enumerate(files):
        name = f"{idx:06d}{src.suffix.lower()}"
        target = image_dir / name
        try:
            target.symlink_to(Path(src).resolve())
        except OSError:
            shutil.copy2(src, target)
        names.append(name)
    spec: dict[str, object] = {
        "image_dir": str(image_dir),
        "image_names": names,
        "camera_model": model,
        "camera_params": cparams,
        "width": cam.resolution[0],
        "height": cam.resolution[1],
        "work_dir": str(work_dir),
        "overlap": params.overlap,
        "max_image_size": params.max_image_size,
        "num_threads": params.num_threads,
        "cpu_only": not params.use_gpu,
        "max_points": 20000,
        "seed": 0,
    }
    lidar = _lidar_spec(cam, source, len(files), names, params)
    if lidar:
        spec["lidar"] = lidar
    (work_dir / "spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    return spec


def _lidar_spec(
    cam: SlamCamera, source: SlamSource, n: int, names: list[str], params: SlamParams
) -> Optional[dict[str, object]]:
    """Mục ``lidar`` của spec khi cần scale từ LiDAR và có file ``.bin`` theo khung."""
    return None


def run_worker(spec_path: Path, params: SlamParams) -> dict[str, object]:
    """Chạy worker pycolmap và đọc ``result.json``.

    Raises:
        SlamError: Nếu không có Python có pycolmap, worker lỗi hoặc quá thời gian.
    """
    python = slam_python()
    if python is None:
        raise SlamError(
            "chưa có pycolmap: cài vào môi trường chính (pip install pycolmap) hoặc đặt "
            "D2S_SLAM_PYTHON trỏ tới Python có pycolmap"
        )
    try:
        proc = subprocs.run([python, str(WORKER), str(spec_path)], timeout=params.timeout_s)
    except subprocess.TimeoutExpired:
        raise SlamError(f"COLMAP chạy quá {params.timeout_s:.0f} s") from None
    except FileNotFoundError:
        raise SlamError(f"không chạy được Python {python}") from None
    work_dir = spec_path.parent
    (work_dir / "worker.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
        raise SlamError("COLMAP lỗi: " + " | ".join(tail))
    result_path = work_dir / "result.json"
    if not result_path.is_file():
        raise SlamError("COLMAP không ghi result.json")
    return json.loads(result_path.read_text(encoding="utf-8"))


def _choose_scale(
    cam_to_world: list[Mat4], result: dict[str, object], params: SlamParams
) -> dict[str, object]:
    """Chọn scale metric theo ``params.scale``; ghi lại cả các phương án đã thử."""
    height = (
        float(params.camera_height)
        if params.camera_height is not None
        else DEFAULT_CAMERA_HEIGHT_M.get(params.vehicle, DEFAULT_CAMERA_HEIGHT_M["car"])
    )
    tried: dict[str, object] = {}
    ratios = result.get("lidar_ratios") or []
    if params.scale in ("auto", "lidar") and result.get("lidar_requested"):
        tried["lidar"] = scale_from_depth_ratios(ratios)  # type: ignore[arg-type]
    if params.scale in ("auto", "camera_height") or (
        params.scale == "lidar" and not (tried.get("lidar") or {}).get("ok")  # type: ignore[union-attr]
    ):
        pts = list(result.get("points") or [])  # type: ignore[call-overload]
        if len(pts) > _MAX_SCALE_POINTS:
            step = len(pts) / _MAX_SCALE_POINTS
            pts = [pts[int(i * step)] for i in range(_MAX_SCALE_POINTS)]
        est = scale_from_camera_height(cam_to_world, pts, height)
        est["camera_height_m"] = height
        est["camera_height_source"] = (
            "param" if params.camera_height is not None else (f"mặc định loại xe {params.vehicle}")
        )
        tried["camera_height"] = est
    method, value = "none", 1.0
    if params.scale != "none":
        order = ["lidar", "camera_height"]
        for name in order:
            entry = tried.get(name)
            if isinstance(entry, dict) and entry.get("ok"):
                method, value = name, float(entry["scale"])  # type: ignore[arg-type]
                break
    notes = []
    if params.scale != "none" and method == "none":
        notes.append("không tính được scale metric; quỹ đạo giữ scale SfM tuỳ ý")
    if params.scale == "lidar" and method == "camera_height":
        notes.append("không đủ cặp độ sâu LiDAR; dùng chiều cao camera thay thế")
    return {
        "requested": params.scale,
        "method": method,
        "value": value,
        "metric": method != "none",
        "approximate": True,
        "note": "scale SfM chỉ xấp xỉ: chiều cao camera giả định mặt đường phẳng; LiDAR giả "
        "định điểm ở hệ ego",
        "candidates": tried,
        "warnings": notes,
    }


def postprocess(
    cam: SlamCamera,
    result: dict[str, object],
    params: SlamParams,
    out_dir: Path,
    num_frames: int,
    extra: Optional[dict[str, object]] = None,
) -> dict[str, object]:
    """Từ kết quả worker, ghi ``poses.txt`` (ego → world, KITTI 12 số) và ``slam_report.json``.

    Args:
        cam: Camera tham chiếu.
        result: Nội dung ``result.json`` của worker.
        params: Tham số chạy.
        out_dir: Thư mục ghi kết quả.
        num_frames: Số khung (số ảnh đưa vào worker), tên ảnh ``{idx:06d}.*``.
        extra: Thông tin thêm ghi vào report.

    Returns:
        Report (cũng đã ghi ra ``out_dir/slam_report.json``).

    Raises:
        SlamError: Nếu tỉ lệ khung đăng ký dưới ``params.min_registered_ratio``.
    """
    from drive2sim.slam.geometry import interpolate_poses

    out_dir.mkdir(parents=True, exist_ok=True)
    by_idx: dict[int, Mat4] = {}
    for name, item in (result.get("images") or {}).items():  # type: ignore[union-attr]
        stem = Path(name).stem
        if stem.isdigit():
            by_idx[int(stem)] = invert_rigid(item["cam_from_world"])  # cam → world (SfM)
    registered = sorted(i for i in by_idx if i < num_frames)
    ratio = len(registered) / num_frames if num_frames else 0.0
    report: dict[str, object] = {
        "schema": "d2s-slam-report/1",
        "backend": "colmap",
        "camera_id": cam.camera_id,
        "camera_model": cam.model,
        "num_frames": num_frames,
        "registered_frames": len(registered),
        "registered_ratio": ratio,
        "num_models": result.get("num_models"),
        "num_points3D": result.get("num_points3D"),
        "mean_reproj_error_px": result.get("mean_reproj_error_px"),
        "pycolmap_version": result.get("pycolmap_version"),
        "timings_s": result.get("timings_s"),
        "params": params.to_dict(),
        "pose_convention": "ego → world, KITTI 12 số/dòng, khung 0 = đơn vị",
        "ego_frame": (
            "camera tham chiếu (không có extrinsics, cam = ego)"
            if cam.extrinsics_identity
            else "ego theo extrinsics camera → ego của nguồn"
        ),
        "rig_note": "chỉ ước lượng camera tham chiếu; camera khác lấy pose qua extrinsics",
        "ok": False,
    }
    report.update(extra or {})
    report_path = out_dir / REPORT_NAME
    if ratio < params.min_registered_ratio or len(registered) < 3:
        report["error"] = (
            f"chỉ đăng ký được {len(registered)}/{num_frames} khung "
            f"(cần ≥ {params.min_registered_ratio:.0%})"
        )
        report_path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        raise SlamError(str(report["error"]))

    seq: list[Optional[Mat4]] = [by_idx.get(i) for i in range(num_frames)]
    reg_poses = [by_idx[i] for i in registered]
    scale = _choose_scale(reg_poses, result, params)
    if params.scale != "none" and not scale["metric"]:
        raise SlamError("không tìm được mặt đường để lấy scale; không xuất pose metric")
    s = float(scale["value"])  # type: ignore[arg-type]
    filled, missing = interpolate_poses(seq)
    ego_from_cam = invert_rigid(cam.cam_to_ego)
    ego_to_world: list[Mat4] = []
    for pose in filled:
        scaled = [list(row) for row in pose]
        for k in range(3):
            scaled[k][3] *= s
        ego_to_world.append(mat_mul4(scaled, ego_from_cam))
    inv0 = invert_rigid(ego_to_world[0])
    ego_to_world = [mat_mul4(inv0, p) for p in ego_to_world]

    poses_path = out_dir / POSES_NAME
    lines = [" ".join(format_matrix4(p).split()[:12]) for p in ego_to_world]
    poses_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path_len = sum(
        sum((ego_to_world[i][k][3] - ego_to_world[i - 1][k][3]) ** 2 for k in range(3)) ** 0.5
        for i in range(1, len(ego_to_world))
    )
    report.update(
        {
            "ok": True,
            "interpolated_frames": missing,
            "scale": scale,
            "path_length_m": path_len if scale["metric"] else None,
            "path_length_sfm": path_len / s if s else None,
            "poses_file": str(poses_path),
            "timestamps_file": None,
        }
    )
    report_path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return report


def run(
    cam: SlamCamera,
    source: SlamSource,
    out_dir: Path,
    params: SlamParams,
    progress: Optional[Progress] = None,
) -> dict[str, object]:
    """Chạy backend ``colmap`` trọn gói cho một camera.

    Returns:
        Report đã ghi ra ``out_dir/slam_report.json``.
    """
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SlamError(f"thư mục kết quả không rỗng: {out_dir}; chọn output mới")
    work_dir = out_dir / "colmap"
    work_dir.mkdir(parents=True, exist_ok=True)
    if progress:
        progress(0, 3, "chuẩn bị ảnh")
    spec = prepare_spec(cam, source, work_dir, params)
    if progress:
        progress(1, 3, "COLMAP: trích đặc trưng, so khớp, dựng SfM")
    result = run_worker(work_dir / "spec.json", params)
    result["lidar_requested"] = "lidar" in spec
    if progress:
        progress(2, 3, "scale và ghi pose")
    names = spec["image_names"]
    extra = {
        "source_root": str(source.root),
        "lidar_available": bool(source.lidar_files),
        "source_had_poses": source.had_poses,
        "work_dir": str(work_dir),
    }
    report = postprocess(cam, result, params, out_dir, len(names), extra)  # type: ignore[arg-type]
    if progress:
        progress(3, 3, "xong")
    return report
