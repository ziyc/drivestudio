"""Hậu xử lý chung của nhãn tự động: lọc, tracking, đổi lớp, ghi artifact ``instances``.

Mọi backend đi qua cùng một đường để artifact giống hệt cảnh có box GT (``custom_boxes``):

1. Lọc box theo ``score_threshold`` và ``classes`` (lớp chuẩn; rỗng là mọi lớp động).
2. Box chưa có ID → ``tracker.track_detections``.
3. Đổi lớp chuẩn sang từ vựng loader của dataset (``classes.loader_class``); với từ vựng KITTI
   chạy thêm ``custom_boxes.prepare_boxes`` để chuẩn hoá lớp như converter ``custom``.
4. Ghi ``instances/{instances_info.json, frame_instances.json}`` qua ``write_instances``.
   và ``dynamic_masks/{all,human,vehicle}/`` cho mọi camera, kể cả F-theta
   (``custom_boxes.write_dynamic_masks``).
5. Ghi ``detections_tracked.json`` (box có độ tin cậy, để chấm AP), ``provenance.json`` và
   ``report.json`` (thống kê; số liệu chấm điểm khi cảnh có box GT).

File này chứa ``PROVENANCE_FILE``, ``REPORT_FILE``, ``filter_detections``, ``camera_geometry``,
``ego_positions``, ``write_autolabel_artifact``.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from drive2sim.autolabel import evaluate
from drive2sim.autolabel.classes import STATIC_CLASSES, canonical_class, loader_class
from drive2sim.autolabel.detection import Detection, yaw_matrix
from drive2sim.autolabel.tracker import TrackerConfig, track_detections
from drive2sim.core.schema import Manifest
from drive2sim.core.sensors import CanonicalSensorReader
from drive2sim.ingest import custom_boxes
from drive2sim.ingest.readers.boxes import Box3D, write_instances

PROVENANCE_FILE = "provenance.json"
REPORT_FILE = "report.json"
KITTI_VOCAB_EXCLUDED = frozenset({"nuscenes", "waymo"})


def filter_detections(
    detections: Sequence[Detection], score_threshold: float, classes: Sequence[str]
) -> list[Detection]:
    """Giữ box đủ độ tin cậy và thuộc các lớp được chọn, mặc định bỏ vật tĩnh."""
    wanted = {canonical_class(c) or c for c in classes}
    out = []
    for det in detections:
        name = canonical_class(det.class_name) or det.class_name
        if det.score < score_threshold:
            continue
        if wanted and name not in wanted:
            continue
        if not wanted and name in STATIC_CLASSES:
            continue
        out.append(
            Detection(det.frame, name, det.score, det.center, det.size, det.yaw, det.track_id)
        )
    return out


def read_timestamps(scene_root: Path) -> list[int]:
    """Mốc thời gian (micro giây) từ ``timestamps.txt``; rỗng nếu không có."""
    path = scene_root / "timestamps.txt"
    if not path.is_file():
        return []
    values = []
    for line in path.read_text("utf-8").split():
        try:
            values.append(int(float(line)))
        except ValueError:
            continue
    return values


def camera_geometry(
    reader: CanonicalSensorReader, num_frames: int
) -> tuple[list[str], list[Any], list[Path], list[list[list[float]]], list[list[Any]]]:
    """Tham số cho ``custom_boxes.write_dynamic_masks`` đọc qua ``CanonicalSensorReader``.

    ``world_from_ego`` là ma trận đơn vị và ``camera_to_ego`` là pose camera → world từng khung,
    nên phép chiếu đúng với cả extrinsics cố định lẫn theo khung (nuScenes).
    """
    identity = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    cameras = reader.manifest.cameras
    models = [cam.model for cam in cameras]
    first = [reader.read_camera(0, cam.camera_id) for cam in cameras]
    intrinsics = [frame.intrinsics for frame in first]
    images = [frame.image_path for frame in first]
    cam_to_world = [
        [reader.read_camera(t, cam.camera_id).T_cam_world for cam in cameras]
        for t in range(num_frames)
    ]
    return models, intrinsics, images, [identity for _ in range(num_frames)], cam_to_world


def ego_positions(reader: CanonicalSensorReader, num_frames: int) -> list[tuple[float, float]]:
    """Vị trí cảm biến LiDAR (hoặc xe) trên mặt đất từng khung, để lọc theo bán kính khi chấm."""
    out = []
    for t in range(num_frames):
        m = reader.read_lidar_pose(t)
        out.append((m[0][3], m[1][3]))
    return out


PINHOLE_MODELS = frozenset({"opencv_pinhole", "ideal_pinhole"})


def camera_visibility(
    reader: CanonicalSensorReader, camera_ids: Sequence[str]
) -> Callable[[evaluate.EvalBox], bool]:
    """Hàm cho biết tâm một box GT có rơi vào ảnh của ít nhất một camera trong ``camera_ids``.

    Dùng khi chấm backend chỉ camera: GT nằm ngoài mọi ảnh mà backend thấy (phía sau xe với một
    camera trước) không thể phát hiện được nên không tính là bỏ sót. Chiếu pinhole không méo
    (camera FCOS3D dùng); camera mô hình khác bị bỏ qua.
    """
    cache: dict[tuple[int, str], Optional[tuple[list[list[float]], list[float], tuple[int, int]]]]
    cache = {}

    def camera(frame: int, camera_id: str):  # noqa: ANN202
        key = (frame, camera_id)
        if key not in cache:
            try:
                cam = reader.read_camera(frame, camera_id)
            except (OSError, ValueError, IndexError):
                cache[key] = None
                return None
            intr = cam.intrinsics
            if cam.model not in PINHOLE_MODELS or isinstance(intr, dict) or len(intr) < 4:
                cache[key] = None
                return None
            m = cam.T_cam_world
            rot_t = [[m[r][c] for r in range(3)] for c in range(3)]  # R^T: world → camera
            trans = [-sum(rot_t[i][k] * m[k][3] for k in range(3)) for i in range(3)]
            world_to_cam = [rot_t[i] + [trans[i]] for i in range(3)]
            cache[key] = (world_to_cam, [float(v) for v in intr[:4]], cam.size_wh)
        return cache[key]

    def visible(box: evaluate.EvalBox) -> bool:
        for camera_id in camera_ids:
            data = camera(box.frame, camera_id)
            if data is None:
                continue
            w2c, (fx, fy, cx, cy), (width, height) = data
            x, y, z = (
                sum(w2c[i][k] * box.center[k] for k in range(3)) + w2c[i][3] for i in range(3)
            )
            if z <= 0.1:
                continue
            u, v = fx * x / z + cx, fy * y / z + cy
            if 0 <= u < width and 0 <= v < height:
                return True
        return False

    return visible


def write_autolabel_artifact(
    scene_root: Path,
    manifest: Manifest,
    detections: Sequence[Detection],
    params: dict[str, Any],
    output_dir: Path,
    backend_name: str,
    backend_version: str,
    eval_cameras: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Ghi toàn bộ artifact ``instances`` vào ``output_dir`` và trả nội dung ``report.json``.

    Args:
        scene_root: Thư mục cảnh.
        manifest: Manifest.
        detections: Box thô của backend.
        params: Tham số stage (``score_threshold``, ``classes``, ``seed``, ``min_hits``,
            ``max_age``, ``max_range_m``).
        output_dir: Thư mục stage.
        backend_name: Tên backend.
        backend_version: Phiên bản backend.
        eval_cameras: Camera mà backend chỉ camera đã dùng; có thì chỉ chấm GT nằm trong ảnh
            của các camera này (``camera_visibility``). ``None``: chấm mọi GT (backend LiDAR).

    Returns:
        Nội dung ``report.json``.
    """
    num_frames = manifest.timeline.num_frames
    dataset = manifest.source.dataset
    kept = filter_detections(
        detections, float(params.get("score_threshold", 0.3)), params.get("classes") or []
    )
    timestamps = read_timestamps(scene_root)
    tracking_stats: dict[str, Any] = {"source": "backend"}
    if any(det.track_id is None for det in kept):
        config = TrackerConfig(
            min_hits=int(params.get("min_hits", 3)), max_age=int(params.get("max_age", 3))
        )
        tracker_name = params.get("tracker", "simpletrack")
        if tracker_name == "greedy":
            kept, tracking_stats = track_detections(kept, config, timestamps or None)
        else:
            import os

            from drive2sim.autolabel.backends import autolabel_dir, autolabel_python
            from drive2sim.autolabel.simpletrack import SIMPLETRACK_COMMIT
            from drive2sim.stages.commands import run_logged

            request_path = output_dir / "tracking_input.json"
            result_path = output_dir / "tracking_output.json"
            request_path.write_text(
                json.dumps(
                    {
                        "detections": [box.to_json() for box in kept],
                        "timestamps_us": timestamps,
                        "num_frames": num_frames,
                        "min_hits": config.min_hits,
                        "max_age": config.max_age,
                    }
                ),
                "utf-8",
            )
            py_bin = autolabel_python()
            if not py_bin.is_file():
                raise RuntimeError(
                    f"chưa cài môi trường SimpleTrack ({py_bin}): chạy bash "
                    "envs/install_autolabel.sh hoặc chọn tracker='greedy'"
                )
            run_logged(
                [
                    str(py_bin),
                    "-m",
                    "drive2sim.autolabel.simpletrack",
                    "--input",
                    str(request_path.absolute()),
                    "--output",
                    str(result_path.absolute()),
                ],
                output_dir / "tracking.log",
                env={
                    "D2S_SIMPLETRACK_DIR": os.environ.get(
                        "D2S_SIMPLETRACK_DIR", str(autolabel_dir() / "SimpleTrack")
                    ),
                },
            )
            data = json.loads(result_path.read_text("utf-8"))
            kept = [Detection.from_json(item) for item in data["detections"]]
            tracking_stats = {"upstream_commit": SIMPLETRACK_COMMIT}
        tracking_stats = {
            "source": str(tracker_name),
            "timestamp_source": "timestamps.txt" if timestamps else "assumed_10hz",
            **tracking_stats,
        }

    boxes: list[Box3D] = []
    dropped_static = 0
    for det in kept:
        name = loader_class(det.class_name, dataset)
        if name is None:
            dropped_static += 1
            continue
        boxes.append(
            Box3D(
                det.frame,
                str(det.track_id),
                name,
                det.size,
                yaw_matrix(det.yaw, det.center),
                True,
            )
        )
    box_stats: dict[str, Any] = {"boxes_in": len(boxes)}
    if dataset not in KITTI_VOCAB_EXCLUDED:
        boxes, box_stats = custom_boxes.prepare_boxes(boxes, timestamps)
    instances_dir = output_dir / "instances"
    write_instances(boxes, num_frames, instances_dir)
    info, _ = custom_boxes.load_instances(instances_dir)

    reader = CanonicalSensorReader(scene_root, manifest)
    try:
        geometry = camera_geometry(reader, num_frames)
        masks = custom_boxes.write_dynamic_masks(output_dir, info, *geometry)
    except (OSError, KeyError, ValueError, IndexError) as error:
        masks = {"written": False, "reason": f"không đọc được camera: {error}"}

    tracked = [d.to_json() for d in kept if loader_class(d.class_name, dataset) is not None]
    (output_dir / evaluate.DETECTIONS_FILE).write_text(
        json.dumps({"detections": tracked}), encoding="utf-8"
    )
    try:
        summary: Optional[dict[str, Any]] = asdict(reader.summarize(max_sample_frames=3))
    except (OSError, ValueError) as error:
        summary = {"error": str(error)}
    provenance = {
        "source": "fixture" if backend_name == "gt_noise" else "autolabel",
        "fixture_only": backend_name == "gt_noise",
        "backend": backend_name,
        "backend_version": backend_version,
        "seed": int(params.get("seed", 0)),
        "params": params,
        "sensor_summary": summary,
    }
    (output_dir / PROVENANCE_FILE).write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    max_range = params.get("max_range_m")
    metrics = evaluate.evaluate_artifact(
        scene_root,
        output_dir,
        ego_positions(reader, num_frames) if max_range else None,
        float(max_range) if max_range else None,
        camera_visibility(reader, eval_cameras) if eval_cameras else None,
        f"cameras:{','.join(eval_cameras)}" if eval_cameras else None,
    )
    report = {
        "backend": backend_name,
        "detections_in": len(detections),
        "detections_kept": len(kept),
        "dropped_static": dropped_static,
        "objects": len(info),
        "tracking": tracking_stats,
        "boxes": box_stats,
        "dynamic_masks": masks,
        "metrics": metrics,
    }
    (output_dir / REPORT_FILE).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
