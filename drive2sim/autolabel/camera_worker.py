"""Worker FCOS3D (MMDetection3D) chỉ dùng ảnh camera cho ``prep.autolabel`` (G3).

Giao thức ``d2s-worker`` (CONTRACTS mục 9.1)::

    python -m drive2sim.autolabel.camera_worker --job job.json --result result.json

Worker đọc ảnh và thông số camera từ cảnh chuẩn qua ``CanonicalSensorReader`` (chỉ các camera
pinhole ``opencv_pinhole`` hoặc ``ideal_pinhole``), chạy FCOS3D từng khung cho từng camera, đổi
box 3D từ hệ camera OpenCV về hệ world của cảnh, khử trùng lặp giữa các camera chồng trường nhìn
(cross-camera BEV NMS) rồi ghi ``<output_dir>/detections_raw.json`` để tầng hậu xử lý chung
(``postprocess.py``) nối track ID và chiếu ``dynamic_masks/``.

Phần hình học (``camera_box_to_world``, ``dedup_cross_camera_boxes``) viết thuần Python để kiểm
thử trên CPU không cần PyTorch hay MMDetection3D; thư viện nặng chỉ nạp trong ``run_fcos3d``.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

from drive2sim.autolabel.classes import canonical_class
from drive2sim.autolabel.detection import Detection
from drive2sim.core import files
from drive2sim.core.schema import SCHEMA_VERSIONS, ErrorInfo, JobResult, JobSpec, Manifest
from drive2sim.core.sensors import CameraFrame, CanonicalSensorReader

DETECTIONS_RAW = "detections_raw.json"
PINHOLE_MODELS = frozenset({"opencv_pinhole", "ideal_pinhole"})

# 10 lớp chuẩn nuScenes mà checkpoint FCOS3D nuScenes xuất ra theo đúng thứ tự chỉ số.
NUSCENES_MONO_CLASSES: tuple[str, ...] = (
    "car",
    "truck",
    "trailer",
    "bus",
    "construction_vehicle",
    "bicycle",
    "motorcycle",
    "pedestrian",
    "traffic_cone",
    "barrier",
)


def _emit(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, **fields}, ensure_ascii=False), flush=True)


def camera_matrix(camera: CameraFrame) -> list[list[float]]:
    """Đọc nội tham số pinhole không méo theo contract của bộ đọc cảm biến.

    Args:
        camera: Khung camera có nội tham số ``fx, fy, cx, cy, ...distortion``.

    Returns:
        Ma trận K 3×3 dùng với API mono của MMDetection3D 1.4.0.

    Raises:
        ValueError: Nếu camera không phải pinhole không méo hoặc thông số không hợp lệ.
    """
    values = camera.intrinsics
    if camera.model not in PINHOLE_MODELS or not isinstance(values, list) or len(values) < 4:
        raise ValueError("FCOS3D cần nội tham số pinhole fx, fy, cx, cy")
    if not all(math.isfinite(value) for value in values) or min(values[:2]) <= 0:
        raise ValueError("FCOS3D cần nội tham số hữu hạn và tiêu cự dương")
    if any(abs(value) > 1e-8 for value in values[4:]):
        raise ValueError("FCOS3D cần ảnh pinhole đã khử méo trước khi gán nhãn")
    fx, fy, cx, cy = values[:4]
    return [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]


def camera_box_to_world(
    center_cam: tuple[float, float, float],
    size_lwh: tuple[float, float, float],
    yaw_cam: float,
    cam_to_world: list[list[float]],
    *,
    center_is_bottom: bool = True,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Đổi một box 3D từ hệ camera OpenCV (quy ước ``CameraInstance3DBoxes``) sang hệ world.

    Trong quy ước OpenCV (``+X`` phải, ``+Y`` xuống, ``+Z`` trước) của MMDetection3D/KITTI:
    - Khi ``center_is_bottom=True``, tâm ``(x, y, z)`` nằm ở đáy giữa box nên tâm hình học là
      ``(x, y - h/2, z)``.
    - Góc ``yaw_cam`` quay quanh trục ``+Y`` xuống với hướng trước của vật là
      ``(cos(yaw_cam), 0, -sin(yaw_cam))``.

    Args:
        center_cam: Tâm box ``(x, y, z)`` trong hệ camera OpenCV (mét).
        size_lwh: Kích thước ``(dài, rộng, cao)`` theo mét.
        yaw_cam: Góc phương vị trong hệ camera (radian).
        cam_to_world: Ma trận SE(3) 4×4 ``T_cam_world`` đưa điểm từ camera sang world.
        center_is_bottom: ``True`` nếu ``center_cam`` là đáy giữa (mặc định của FCOS3D).

    Returns:
        Bộ ``(center_world, size_lwh, yaw_world)`` trong hệ world của cảnh.
    """
    length, width, height = float(size_lwh[0]), float(size_lwh[1]), float(size_lwh[2])
    cx = float(center_cam[0])
    cy = float(center_cam[1]) - (0.5 * height if center_is_bottom else 0.0)
    cz = float(center_cam[2])

    m = cam_to_world
    wx = m[0][0] * cx + m[0][1] * cy + m[0][2] * cz + m[0][3]
    wy = m[1][0] * cx + m[1][1] * cy + m[1][2] * cz + m[1][3]
    wz = m[2][0] * cx + m[2][1] * cy + m[2][2] * cz + m[2][3]

    # Vectơ hướng tiến của vật trong hệ camera OpenCV rồi xoay sang world
    dx_c = math.cos(float(yaw_cam))
    dz_c = -math.sin(float(yaw_cam))
    dx_w = m[0][0] * dx_c + m[0][2] * dz_c
    dy_w = m[1][0] * dx_c + m[1][2] * dz_c
    yaw_w = math.atan2(dy_w, dx_w)
    return (wx, wy, wz), (length, width, height), yaw_w


def _bev_aabb(det: Detection) -> tuple[float, float, float, float]:
    """Khung chữ nhật bao ngoài trên mặt phẳng XY (BEV) để tính IoU xấp xỉ nhanh."""
    c, s = abs(math.cos(det.yaw)), abs(math.sin(det.yaw))
    hx = 0.5 * (det.size[0] * c + det.size[1] * s)
    hy = 0.5 * (det.size[0] * s + det.size[1] * c)
    return det.center[0] - hx, det.center[1] - hy, det.center[0] + hx, det.center[1] + hy


def _bev_iou(a: Detection, b: Detection) -> float:
    ax0, ay0, ax1, ay1 = _bev_aabb(a)
    bx0, by0, bx1, by1 = _bev_aabb(b)
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1e-6, (bx1 - bx0) * (by1 - by0))
    return inter / (area_a + area_b - inter)


def dedup_cross_camera_boxes(
    detections: list[Detection], iou_threshold: float = 0.35
) -> list[Detection]:
    """Khử box trùng lặp khi cùng một vật xuất hiện trong vùng chồng của nhiều camera.

    Sắp giảm dần theo điểm tin cậy trong từng cặp ``(frame, class_name)`` và loại bỏ box trùng
    có BEV IoU lớn hơn hoặc bằng ``iou_threshold``.

    Args:
        detections: Danh sách box thô đã đổi sang hệ world từ tất cả các camera.
        iou_threshold: Ngưỡng BEV IoU coi là trùng lặp.

    Returns:
        Danh sách ``Detection`` đã khử trùng, sắp theo khung.
    """
    grouped: dict[tuple[int, str], list[Detection]] = {}
    for det in detections:
        grouped.setdefault((det.frame, det.class_name), []).append(det)

    kept: list[Detection] = []
    for key in sorted(grouped):
        candidates = sorted(grouped[key], key=lambda item: item.score, reverse=True)
        selected: list[Detection] = []
        for cand in candidates:
            if any(_bev_iou(cand, prev) >= iou_threshold for prev in selected):
                continue
            selected.append(cand)
        kept.extend(selected)
    return kept


def run_fcos3d(job: JobSpec, root: Path) -> tuple[Path, int]:
    """Chạy FCOS3D (MMDetection3D) trên các camera pinhole, ghi ``detections_raw.json``.

    Args:
        job: Đặc tả job ``d2s-worker`` chứa đường dẫn config, checkpoint và tham số lọc.
        root: Thư mục làm việc gốc (``D2S_WORKDIR``).

    Returns:
        Cặp ``(đường_dẫn_detections_raw, peak_vram_mb)``.

    Raises:
        FileNotFoundError: Nếu thiếu config hoặc checkpoint FCOS3D.
        ImportError: Nếu môi trường worker chưa cài ``mmdet3d`` hoặc ``torch``.
    """
    import tempfile

    import numpy as np
    import torch
    from mmdet3d.apis import inference_mono_3d_detector, init_model

    params = job.params
    scene_root = root / job.inputs["scene"]
    out_dir = root / job.output_dir
    manifest = files.load(scene_root / "manifest.yaml", Manifest)
    reader = CanonicalSensorReader(scene_root, manifest)

    config_path = Path(str(params["config"])).expanduser()
    checkpoint_path = Path(str(params["checkpoint"])).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"không thấy config FCOS3D: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"không thấy checkpoint FCOS3D: {checkpoint_path}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = init_model(str(config_path), str(checkpoint_path), device=device)

    wanted_cam = params.get("camera_id")
    score_min = float(params.get("score_threshold", 0.3))
    cameras = [
        cam.camera_id
        for cam in manifest.cameras
        if cam.model in PINHOLE_MODELS and (not wanted_cam or cam.camera_id == wanted_cam)
    ]
    if not cameras:
        raise RuntimeError("không có camera pinhole phù hợp cho FCOS3D trong cảnh này")

    total = reader.frame_count()
    raw_dets: list[Detection] = []
    with tempfile.TemporaryDirectory(prefix="d2s_fcos3d_") as tmp_dir:
        tmp_ann = Path(tmp_dir) / "ann.json"
        for frame in range(total):
            for cam_id in cameras:
                cal = reader.read_camera(frame, cam_id)
                if not cal.image_path.is_file():
                    continue
                k_mat = camera_matrix(cal)
                ann_payload = {
                    "data_list": [
                        {
                            "images": {
                                "CAM_FRONT": {
                                    "img_path": str(cal.image_path),
                                    "cam2img": k_mat,
                                }
                            },
                        }
                    ],
                }
                tmp_ann.write_text(json.dumps(ann_payload), encoding="utf-8")
                # API 1.4.0 đọc data_list/images/CAM_FRONT và trả một Det3DDataSample.
                # Nguồn: mmdetection3d/v1.4.0/mmdet3d/apis/inference.py.
                result = inference_mono_3d_detector(model, str(cal.image_path), str(tmp_ann))
                pred = result.pred_instances_3d
                boxes = pred.bboxes_3d.tensor.detach().cpu().numpy()
                scores = pred.scores_3d.detach().cpu().numpy()
                labels = pred.labels_3d.detach().cpu().numpy()
                for row, score, label in zip(boxes, scores, labels):
                    if float(score) < score_min:
                        continue
                    idx = int(label)
                    raw_name = (
                        NUSCENES_MONO_CLASSES[idx]
                        if 0 <= idx < len(NUSCENES_MONO_CLASSES)
                        else str(idx)
                    )
                    cname = canonical_class(raw_name)
                    if cname is None:
                        continue
                    # CameraInstance3DBoxes: [x, y, z, dx(l), dy(h), dz(w), yaw]
                    center_w, size_lwh, yaw_w = camera_box_to_world(
                        (float(row[0]), float(row[1]), float(row[2])),
                        (float(row[3]), float(row[5]), float(row[4])),
                        float(row[6]),
                        cal.T_cam_world,
                        center_is_bottom=True,
                    )
                    if not all(np.isfinite([*center_w, *size_lwh, yaw_w])):
                        continue
                    raw_dets.append(
                        Detection(
                            frame=frame,
                            class_name=cname,
                            score=round(float(score), 4),
                            center=center_w,
                            size=size_lwh,
                            yaw=yaw_w,
                            track_id=None,
                        )
                    )
            _emit(
                "progress",
                fraction=(frame + 1) / max(1, total),
                message=f"khung {frame + 1}/{total}",
            )

    deduped = dedup_cross_camera_boxes(raw_dets)
    out_path = out_dir / DETECTIONS_RAW
    out_path.write_text(
        json.dumps(
            {
                "detections": [det.to_json() for det in deduped],
                "cameras": cameras,
                "raw_count": len(raw_dets),
                "deduped_count": len(deduped),
            }
        ),
        encoding="utf-8",
    )
    peak = (
        int(torch.cuda.max_memory_allocated() // (1024 * 1024)) if torch.cuda.is_available() else 0
    )
    return out_path, peak


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def main(argv: Optional[list[str]] = None) -> int:
    """Điểm vào worker FCOS3D: đọc ``job.json``, chạy suy luận, luôn ghi ``result.json``."""
    parser = argparse.ArgumentParser(description="worker FCOS3D chỉ camera của prep.autolabel")
    parser.add_argument("--job", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args(argv)
    started = time.monotonic()
    job = files.load(Path(args.job), JobSpec)
    root = Path(os.environ.get("D2S_WORKDIR", ".")).absolute()
    result_path = Path(args.result).absolute()
    try:
        path, peak = run_fcos3d(job, root)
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
            error=ErrorInfo(code=code_name, message=str(error)),
        )
        code = 1
    files.dump(result, result_path)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
