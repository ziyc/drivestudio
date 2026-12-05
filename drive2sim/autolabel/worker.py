"""Worker CenterPoint (OpenPCDet) cho ``prep.autolabel``, chạy trong môi trường riêng.

Giao thức ``d2s-worker`` (CONTRACTS mục 9.1)::

    python -m drive2sim.autolabel.worker --job job.json --result result.json

Worker đọc LiDAR theo bố cục cảnh chuẩn (như ``core/sensors.CanonicalSensorReader``: ``.bin`` 4,
5, 6 hoặc 14 cột; pose ``lidar_pose/`` nếu có, không thì ``ego_pose/``), gộp ``num_sweeps`` khung
trước về hệ cảm biến của khung hiện tại với cột thời gian lệch (giây) như dữ liệu nuScenes, dời
điểm theo z để mặt đất khớp độ cao LiDAR nuScenes (``ground_z``), chạy CenterPoint từng khung rồi
đổi box về world của cảnh. Kết quả ghi ``<output_dir>/detections_raw.json`` (lớp chuẩn nuScenes,
chưa có ID; tracking làm ở môi trường chính).

Phần đọc LiDAR, gộp sweep và đổi box chỉ cần numpy (test được trên CPU); OpenPCDet và PyTorch chỉ
nạp trong ``run_centerpoint``.

File này chứa ``read_points``, ``estimate_ground``, ``sweep_points``, ``boxes_to_world``,
``run_centerpoint``, ``main``.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import numpy as np

from drive2sim.core import files
from drive2sim.core.schema import SCHEMA_VERSIONS, ErrorInfo, JobResult, JobSpec, Manifest
from drive2sim.core.sensors import CanonicalSensorReader, infer_lidar_columns

DETECTIONS_RAW = "detections_raw.json"
# Repo OpenPCDet trong thư mục cài (envs/install_autolabel.sh).
OPENPCDET_ENV = "D2S_OPENPCDET_DIR"


def _emit(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, **fields}, ensure_ascii=False), flush=True)


def read_points(path: Path, dataset_hint: Optional[str] = None) -> "np.ndarray":
    """Đọc ``.bin`` thành mảng ``(N, 4)``: x, y, z, intensity ``[0, 1]`` (numpy)."""
    import numpy as np

    cols = infer_lidar_columns(path, dataset_hint)
    raw = np.fromfile(str(path), dtype=np.float32).reshape(-1, cols)
    if cols == 14:
        pts = np.concatenate([raw[:, 3:6], raw[:, 11:12]], axis=1)
    else:
        pts = raw[:, :4].copy()
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] and float(pts[:, 3].max()) > 1.5:
        pts[:, 3] = pts[:, 3] / 255.0
    return pts.astype(np.float32)


def estimate_ground(points: "np.ndarray", radius: float = 20.0) -> Optional[float]:
    """Cao độ mặt đất trong hệ cảm biến: phân vị 5 % của z các điểm trong bán kính ``radius``."""
    import numpy as np

    near = points[np.hypot(points[:, 0], points[:, 1]) < radius]
    if near.shape[0] < 50:
        return None
    return float(np.percentile(near[:, 2], 5))


def _matrix(m: list[list[float]]) -> "np.ndarray":
    import numpy as np

    return np.asarray(m, dtype=np.float64)


def sweep_points(
    reader: CanonicalSensorReader,
    frame: int,
    num_sweeps: int,
    timestamps_us: list[int],
) -> "np.ndarray":
    """Gộp khung ``frame`` và ``num_sweeps - 1`` khung trước về hệ cảm biến của ``frame``.

    Returns:
        Mảng ``(N, 5)``: x, y, z, intensity ``[0, 255]`` (thang nuScenes), thời gian lệch (giây,
        khung hiện tại là 0).
    """
    import numpy as np

    hint = reader.manifest.source.dataset
    center = _matrix(reader.read_lidar_pose(frame))
    inv_center = np.linalg.inv(center)
    chunks = []
    for k in range(num_sweeps):
        other = frame - k
        if other < 0:
            break
        path = reader.lidar_path(other)
        if path is None:
            continue
        pts = read_points(path, hint)
        if k:
            rel = inv_center @ _matrix(reader.read_lidar_pose(other))
            pts = pts.copy()
            pts[:, :3] = (pts[:, :3] @ rel[:3, :3].T + rel[:3, 3]).astype(np.float32)
        dt = 0.0
        if timestamps_us and other < len(timestamps_us) and frame < len(timestamps_us):
            dt = (timestamps_us[frame] - timestamps_us[other]) / 1e6
        else:
            dt = 0.1 * k
        lag = np.full((pts.shape[0], 1), dt, dtype=np.float32)
        out = np.concatenate([pts[:, :3], pts[:, 3:4] * 255.0, lag], axis=1)
        chunks.append(out)
    if not chunks:
        return np.zeros((0, 5), dtype=np.float32)
    return np.concatenate(chunks, axis=0).astype(np.float32)


def boxes_to_world(
    boxes: "np.ndarray", sensor_to_world: list[list[float]], z_shift: float
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
    """Đổi box OpenPCDet từ hệ cảm biến đã dời z sang world.

    Args:
        boxes: Mảng ``(N, >=7)``.
        sensor_to_world: ``T_sensor_world`` của khung.
        z_shift: Lượng đã cộng vào z của điểm trước khi chạy model (bị trừ lại ở đây).

    Returns:
        Danh sách ``(tâm, (dài, rộng, cao), yaw)`` trong world.
    """
    m = _matrix(sensor_to_world)
    base_yaw = math.atan2(m[1, 0], m[0, 0])
    out = []
    for row in boxes:
        x, y, z = float(row[0]), float(row[1]), float(row[2]) - z_shift
        center = m[:3, :3] @ [x, y, z] + m[:3, 3]
        yaw = math.atan2(math.sin(float(row[6]) + base_yaw), math.cos(float(row[6]) + base_yaw))
        out.append(
            (
                (float(center[0]), float(center[1]), float(center[2])),
                (float(row[3]), float(row[4]), float(row[5])),
                yaw,
            )
        )
    return out


def scene_ground_shift(reader: CanonicalSensorReader, target_z: float, samples: int = 5) -> float:
    """Lượng dời z (trung vị trên vài khung) để mặt đất của cảnh về ``target_z``."""
    total = reader.frame_count()
    step = max(1, total // samples)
    values = []
    for frame in range(0, total, step):
        path = reader.lidar_path(frame)
        if path is None:
            continue
        ground = estimate_ground(read_points(path, reader.manifest.source.dataset))
        if ground is not None:
            values.append(ground)
    if not values:
        return 0.0
    values.sort()
    return target_z - values[len(values) // 2]


def _read_timestamps(scene_root: Path) -> list[int]:
    path = scene_root / "timestamps.txt"
    if not path.is_file():
        return []
    out = []
    for token in path.read_text("utf-8").split():
        try:
            out.append(int(float(token)))
        except ValueError:
            continue
    return out


def run_centerpoint(job: JobSpec, root: Path) -> tuple[Path, int]:
    """Chạy CenterPoint trên mọi khung, ghi ``detections_raw.json``; trả đường dẫn và VRAM (MB)."""
    import numpy as np
    import torch

    params = job.params
    scene_root = root / job.inputs["scene"]
    out_dir = root / job.output_dir
    manifest = files.load(scene_root / "manifest.yaml", Manifest)
    reader = CanonicalSensorReader(scene_root, manifest)
    timestamps = _read_timestamps(scene_root)
    source = Path(os.environ.get(OPENPCDET_ENV, "")).expanduser()
    if not (source / "tools").is_dir():
        raise FileNotFoundError(f"không thấy OpenPCDet ({OPENPCDET_ENV}={source})")
    checkpoint = Path(str(params["checkpoint"]))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"không thấy checkpoint {checkpoint}")

    os.chdir(source / "tools")  # _BASE_CONFIG_ của OpenPCDet tính từ tools/
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import DatasetTemplate
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils

    config_path = source / str(params["config"])
    cfg_from_yaml_file(str(config_path), cfg)
    logger = common_utils.create_logger()
    dataset = DatasetTemplate(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        training=False,
        root_path=scene_root,
        logger=logger,
    )
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_params_from_file(filename=str(checkpoint), logger=logger, to_cpu=True)
    model.cuda().eval()

    z_shift = scene_ground_shift(reader, float(params.get("ground_z", -1.84)))
    _emit("log", level="info", message=f"dời z điểm {z_shift:+.2f} m cho khớp mặt đất nuScenes")
    num_sweeps = int(params.get("num_sweeps", 10))
    total = reader.frame_count()
    detections: list[dict[str, Any]] = []
    with torch.no_grad():
        for frame in range(total):
            if reader.lidar_path(frame) is None:
                continue
            pts = sweep_points(reader, frame, num_sweeps, timestamps)
            pts[:, 2] += z_shift
            data = dataset.prepare_data({"points": pts.astype(np.float32), "frame_id": frame})
            batch = dataset.collate_batch([data])
            load_data_to_gpu(batch)
            pred, _ = model.forward(batch)
            boxes = pred[0]["pred_boxes"].cpu().numpy()
            scores = pred[0]["pred_scores"].cpu().numpy()
            labels = pred[0]["pred_labels"].cpu().numpy()
            pose = reader.read_lidar_pose(frame)
            for (center, size, yaw), score, label in zip(
                boxes_to_world(boxes, pose, z_shift), scores, labels
            ):
                detections.append(
                    {
                        "frame": frame,
                        "class_name": cfg.CLASS_NAMES[int(label) - 1],
                        "score": round(float(score), 4),
                        "center": list(center),
                        "size": list(size),
                        "yaw": yaw,
                        "track_id": None,
                    }
                )
            _emit("progress", fraction=(frame + 1) / total, message=f"khung {frame + 1}/{total}")
    path = out_dir / DETECTIONS_RAW
    path.write_text(json.dumps({"detections": detections, "z_shift": z_shift}), "utf-8")
    peak = int(torch.cuda.max_memory_allocated() // (1024 * 1024))
    return path, peak


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def main(argv: Optional[list[str]] = None) -> int:
    """Điểm vào: đọc job, chạy, luôn ghi ``result.json``."""
    parser = argparse.ArgumentParser(description="worker CenterPoint của prep.autolabel")
    parser.add_argument("--job", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args(argv)
    started = time.monotonic()
    job = files.load(Path(args.job), JobSpec)
    root = Path(os.environ.get("D2S_WORKDIR", ".")).absolute()
    result_path = Path(args.result).absolute()
    try:
        path, peak = run_centerpoint(job, root)
        result = JobResult(
            schema_version=SCHEMA_VERSIONS["result"],
            job_id=job.job_id,
            status="succeeded",
            outputs={"detections": _relative(path, root)},
            duration_s=round(time.monotonic() - started, 3),
            peak_vram_mb=peak,
        )
        code = 0
    except Exception as error:  # noqa: BLE001
        code_name = (
            "env_missing"
            if isinstance(error, (ImportError, FileNotFoundError))
            else "stage_failed"
        )
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        result = JobResult(
            schema_version=SCHEMA_VERSIONS["result"],
            job_id=job.job_id,
            status="failed",
            duration_s=round(time.monotonic() - started, 3),
            peak_vram_mb=0,
            error=ErrorInfo(code=code_name, message=f"{type(error).__name__}: {error}"),
        )
        code = 1
    files.dump(result, result_path)
    return code


if __name__ == "__main__":
    sys.exit(main())
