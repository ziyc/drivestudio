"""Chuẩn hoá box 3D của dữ liệu tự thu cho OmniRe/Street GS, như converter KITTI-360 và PHENIKAA.

Converter ``custom`` nhận box từ nhiều định dạng (``readers/boxes.py``). Để cảnh ``custom`` đi qua
cùng đường với các dataset khác, file này làm ba việc mà converter KITTI-360/PHENIKAA đã làm:

1. **Lớp:** đổi tên lớp của nguồn sang lớp của loader (``normalize_class``); box có lớp lạ bị bỏ
   và được đếm trong báo cáo, vì loader tra ``OBJECT_CLASS_NODE_MAPPING`` trực tiếp và lỗi
   ``KeyError`` với tên khác.
2. **Tracking:** box không có ID theo dõi (``Box3D.tracked`` là ``False``) được nối qua các khung
   bằng thuật toán của ``phenikaa_tracking`` (Hungarian trên khoảng cách mặt đất, vận tốc không
   đổi, nội suy khung hụt, bỏ vật ngắn). Ngưỡng ghép của Phenikaa-X đo ở 10 Hz nên được nhân
   theo khoảng cách khung thực của cảnh. Box đã có ID giữ nguyên.
3. **Mặt nạ vật động:** ``dynamic_masks/{all,human,vehicle}/<khung>_<camera>.png`` vẽ bằng
   ``kitti360_boxes.dynamic_mask_rects`` (hình chữ nhật bao box chiếu lên ảnh, như script KITTI của
   DriveStudio). Trainer bật mặt nạ khi có thư mục ``dynamic_masks/`` nên mặt nạ phải đủ cho mọi
   khung và camera: cảnh có camera F-theta (chưa có phép chiếu) thì không ghi mặt nạ và báo lý do.

Tracking cần ``numpy`` và ``scipy`` (chỉ khi có box chưa có ID); phần còn lại chạy thuần Python.

File này chứa ``prepare_boxes``, ``normalize_instances``, ``write_dynamic_masks``.
"""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Optional, Union

from drive2sim.ingest import kitti360_boxes, phenikaa_tracking
from drive2sim.ingest.images import read_image_size, write_mask_png
from drive2sim.ingest.readers.boxes import LOADER_CLASSES, Box3D, normalize_class
from drive2sim.ingest.readers.geometry import Matrix4

# Ngưỡng ghép (m) theo lớp của loader ở 10 Hz, theo ``phenikaa_tracking.GATES``.
GATES = {
    "Car": 2.5,
    "Van": 2.5,
    "Truck": 2.5,
    "Tram": 2.5,
    "Cyclist": 1.5,
    "Pedestrian": 1.0,
    "Person_sitting": 1.0,
}
GATE_REFERENCE_INTERVAL_US = 100_000
# Mô hình camera → mô hình mà ``kitti360_boxes.project_rect`` chiếu được (bỏ qua méo của pinhole
# như script KITTI của DriveStudio).
PROJECTION_MODELS = {
    "opencv_pinhole": "opencv_pinhole",
    "ideal_pinhole": "opencv_pinhole",
    "opencv_fisheye": "opencv_fisheye",
    "ftheta": "ftheta",
}


def scaled_gates(timestamps_us: Sequence[int]) -> dict[str, float]:
    """``GATES`` nhân theo khoảng cách khung trung vị so với 10 Hz (không nhỏ hơn ngưỡng gốc)."""
    gaps = sorted(b - a for a, b in zip(timestamps_us, timestamps_us[1:]))
    interval = gaps[len(gaps) // 2] if gaps else GATE_REFERENCE_INTERVAL_US
    scale = max(1.0, interval / GATE_REFERENCE_INTERVAL_US)
    return {name: gate * scale for name, gate in GATES.items()}


def _yaw(matrix: Matrix4) -> float:
    return math.atan2(matrix[1][0], matrix[0][0])


def prepare_boxes(
    boxes: Sequence[Box3D], timestamps_us: Sequence[int]
) -> tuple[list[Box3D], dict]:
    """Chuẩn hoá lớp, bỏ lớp lạ và nối box chưa có ID thành vật.

    Args:
        boxes: Box trong world của cảnh (đã chuẩn hoá cùng pose khung 0), mỗi box một khung.
        timestamps_us: Mốc thời gian của các khung, để chỉnh ngưỡng ghép theo tần số.

    Returns:
        ``(boxes, stats)``: box có lớp của loader và ``track_id`` ổn định qua các khung (vật nối
        được có ID ``auto_<số>``, phép quay chỉ còn yaw như ``phenikaa_tracking``); ``stats`` ghi
        số box bỏ theo lớp và số liệu tracking.

    Raises:
        ImportError: Khi cần tracking mà thiếu ``numpy``/``scipy``.
    """
    kept: list[Box3D] = []
    unknown: dict[str, int] = {}
    for box in boxes:
        name = normalize_class(box.class_name)
        if name is None:
            unknown[box.class_name] = unknown.get(box.class_name, 0) + 1
            continue
        kept.append(
            Box3D(box.frame, box.track_id, name, box.size_lwh, box.obj_to_world, box.tracked)
        )
    stats: dict = {"boxes_in": len(boxes), "dropped_unknown_class": unknown}
    untracked = [box for box in kept if not box.tracked]
    result = [box for box in kept if box.tracked]
    if untracked:
        num_frames = max(box.frame for box in untracked) + 1
        labels: list[list[phenikaa_tracking.LabelBox]] = [[] for _ in range(num_frames)]
        for box in untracked:
            m = box.obj_to_world
            labels[box.frame].append(
                phenikaa_tracking.LabelBox(
                    [m[0][3], m[1][3], m[2][3]], _yaw(m), list(box.size_lwh), box.class_name
                )
            )
        gates = scaled_gates(timestamps_us)
        tracked, tracking = phenikaa_tracking.track(
            labels, gates=gates, class_map={name: name for name in LOADER_CLASSES}
        )
        for item in tracked:
            r, c = item.rotation, item.center
            result.append(
                Box3D(
                    frame=item.frames[0],
                    track_id=f"auto_{item.key[1]}",
                    class_name=item.class_name,
                    size_lwh=(item.size[0], item.size[1], item.size[2]),
                    obj_to_world=[
                        [r[0][0], r[0][1], r[0][2], c[0]],
                        [r[1][0], r[1][1], r[1][2], c[1]],
                        [r[2][0], r[2][1], r[2][2], c[2]],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    tracked=True,
                )
            )
        stats["tracking"] = tracking
    stats["boxes_out"] = len(result)
    return result, stats


def normalize_instances(info: dict, frame_instances: dict) -> tuple[dict, dict, dict]:
    """Chuẩn hoá lớp của ``instances/`` có sẵn, bỏ vật có lớp lạ và đánh lại ID liên tục từ 0.

    Loader dùng ID làm chỉ số mảng có ``len(instances_info)`` phần tử, nên sau khi bỏ vật phải
    đánh lại ID.

    Returns:
        ``(instances_info, frame_instances, stats)``.
    """
    new_id: dict[int, int] = {}
    out_info: dict[str, dict] = {}
    unknown: dict[str, int] = {}
    for key in sorted(info, key=int):
        value = info[key]
        name = normalize_class(str(value.get("class_name", "")))
        if name is None:
            label = str(value.get("class_name", ""))
            unknown[label] = unknown.get(label, 0) + 1
            continue
        new_id[int(key)] = len(new_id)
        out_info[str(new_id[int(key)])] = {**value, "id": new_id[int(key)], "class_name": name}
    out_frames = {
        frame: [new_id[i] for i in ids if i in new_id] for frame, ids in frame_instances.items()
    }
    return out_info, out_frames, {"objects_in": len(info), "dropped_unknown_class": unknown}


def write_dynamic_masks(
    scene_dir: Path,
    info: dict,
    models: Sequence[str],
    intrinsics: Sequence[Optional[Union[Sequence[float], dict[str, object]]]],
    image_paths: Sequence[Path],
    world_from_ego: Sequence[Matrix4],
    camera_to_ego: Sequence[Sequence[Matrix4]],
) -> dict:
    """Ghi ``dynamic_masks/{all,human,vehicle}/`` cho mọi khung và camera của cảnh.

    Args:
        scene_dir: Thư mục cảnh (hoặc thư mục tạm đang ghi).
        info: ``instances_info`` đã chuẩn hoá lớp.
        models: Mô hình camera theo chỉ số camera.
        intrinsics: Danh sách số ``intrinsics/<chỉ số>.txt`` hoặc dict JSON với F-theta.
        image_paths: Một ảnh của mỗi camera, để lấy kích thước.
        world_from_ego: Pose xe → world của từng khung.
        camera_to_ego: ``camera_to_ego[khung][camera]``: camera → xe ở từng khung.

    Returns:
        ``{"written": bool, ...}``: số ảnh mặt nạ, hoặc lý do không ghi.
    """
    if not info:
        return {"written": False, "reason": "không có box"}
    unsupported = sorted({m for m in models if m not in PROJECTION_MODELS})
    if unsupported:
        return {
            "written": False,
            "reason": f"chưa chiếu được box lên camera {', '.join(unsupported)}",
        }
    sizes = []
    for path in image_paths:
        size = read_image_size(path)
        if size is None:
            return {"written": False, "reason": f"không đọc được kích thước ảnh {path.name}"}
        sizes.append(size)
    for group in kitti360_boxes.MASK_GROUPS:
        (scene_dir / "dynamic_masks" / group).mkdir(parents=True, exist_ok=True)
    count = 0
    for t, ego in enumerate(world_from_ego):
        for index, model in enumerate(models):
            width, height = sizes[index]
            cam_intr = intrinsics[index]
            passed_intr: Union[Sequence[float], dict[str, object]] = (
                cam_intr if isinstance(cam_intr, dict) else list(cam_intr or ())
            )
            rects = kitti360_boxes.dynamic_mask_rects(
                info,
                t,
                [list(row) for row in ego],
                [list(row) for row in camera_to_ego[t][index]],
                PROJECTION_MODELS[model],
                passed_intr,
                width,
                height,
            )
            for group, group_rects in rects.items():
                write_mask_png(
                    scene_dir / "dynamic_masks" / group / f"{t:03d}_{index}.png",
                    width,
                    height,
                    group_rects,
                )
            count += 1
    return {"written": True, "images": count}


def load_instances(instances_dir: Path) -> tuple[dict, dict]:
    """Đọc ``instances_info.json`` và ``frame_instances.json``."""
    info = json.loads((instances_dir / "instances_info.json").read_text(encoding="utf-8"))
    frames = json.loads((instances_dir / "frame_instances.json").read_text(encoding="utf-8"))
    return info, frames
