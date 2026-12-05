"""Đọc và xuất box 3D (instances) từ các định dạng xe tự hành phổ biến sang chuẩn drive2sim.

Hỗ trợ:
- Bố cục chuẩn ``instances/`` (``instances_info.json`` + ``frame_instances.json``).
- KITTI ``label_2/*.txt`` (15 cột: ``type, trunc, occ, alpha, bbox2d(4), h, w, l, x, y, z, rot``).
- JSON box 3D dạng tổng quát hoặc ASAM OpenLABEL (``objects`` / ``frames`` chứa ``center``,
  ``translation``, ``size``, ``dimensions``, ``yaw``, ``rotation``, ``class``, ``track_id``).

Đầu ra tuân theo CONTRACTS mục 2.1: ``instances/instances_info.json`` và
``instances/frame_instances.json``.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from drive2sim.ingest.readers.geometry import (
    Matrix4,
    mat_mul,
    natural_sort_key,
    quat_to_matrix4,
)


@dataclass(frozen=True)
class Box3D:
    """Một đối tượng box 3D tại một khung trong hệ toạ độ thế giới (world).

    ``tracked`` là ``False`` khi nguồn không ghi ID theo dõi (KITTI ``label_2`` 15 cột, JSON không
    có ``track_id``/``id``): ``track_id`` khi đó chỉ là tên tạm của một box, converter phải nối box
    qua các khung (``custom_boxes.prepare_boxes``) trước khi ghi ``instances/``.
    """

    frame: int
    track_id: str
    class_name: str
    size_lwh: tuple[float, float, float]
    obj_to_world: Matrix4
    tracked: bool = True


# Lớp mà loader KITTI/chuẩn nhận (``OBJECT_CLASS_NODE_MAPPING`` của
# ``drive2sim/recon/data/loaders/kitti.py``); tên khác làm loader lỗi ``KeyError`` lúc train.
LOADER_CLASSES = ("Car", "Van", "Truck", "Tram", "Pedestrian", "Person_sitting", "Cyclist")
# Tên lớp thường gặp (chữ thường, ``-``/khoảng trắng thành ``_``) → lớp của loader. Cùng quy ước
# với ``kitti360_boxes.CLASS_MAP`` và ``phenikaa_tracking.CLASS_MAP``: xe lớn vào Truck (node
# cứng), người đi xe hai bánh và chính xe hai bánh vào Cyclist (node biến dạng).
CLASS_ALIASES = {
    **{name.lower(): name for name in LOADER_CLASSES},
    "vehicle": "Car",
    "sedan": "Car",
    "suv": "Car",
    "taxi": "Car",
    "police": "Car",
    "ambulance": "Car",
    "emergency": "Car",
    "pickup": "Truck",
    "bus": "Truck",
    "trailer": "Truck",
    "caravan": "Truck",
    "construction": "Truck",
    "construction_vehicle": "Truck",
    "train": "Tram",
    "pedestrian": "Pedestrian",
    "person": "Pedestrian",
    "human": "Pedestrian",
    "adult": "Pedestrian",
    "child": "Pedestrian",
    "walker": "Pedestrian",
    "construction_worker": "Pedestrian",
    "police_officer": "Pedestrian",
    "sitting_person": "Person_sitting",
    "rider": "Cyclist",
    "bicycle": "Cyclist",
    "bike": "Cyclist",
    "bicyclist": "Cyclist",
    "motorcycle": "Cyclist",
    "motorbike": "Cyclist",
    "motorcyclist": "Cyclist",
    "scooter": "Cyclist",
}


def normalize_class(name: str) -> Optional[str]:
    """Đổi tên lớp của nguồn sang lớp của loader (``LOADER_CLASSES``); ``None`` khi không biết.

    Tên phân cấp kiểu nuScenes (``vehicle.bus.rigid``, ``human.pedestrian.adult``) được thử từ phần
    cụ thể nhất tới phần chung nhất, nên ``vehicle.bicycle`` là Cyclist chứ không phải Car.
    """
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    for part in reversed(key.split(".")):
        if part in CLASS_ALIASES:
            return CLASS_ALIASES[part]
    return None


def _yaw_to_matrix4(yaw: float, center: tuple[float, float, float]) -> Matrix4:
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        [c, -s, 0.0, center[0]],
        [s, c, 0.0, center[1]],
        [0.0, 0.0, 1.0, center[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def is_canonical_instances_dir(directory: Path) -> bool:
    """Kiểm tra thư mục đã có đủ hai file ``instances_info.json`` và ``frame_instances.json``."""
    return (directory / "instances_info.json").is_file() and (
        directory / "frame_instances.json"
    ).is_file()


def looks_like_kitti_label_dir(directory: Path) -> bool:
    """Kiểm tra thư mục có chứa các file KITTI ``label_2/*.txt`` (15 trường/dòng) hay không."""
    txts = sorted(directory.glob("*.txt"))
    if not txts:
        return False
    for path in txts[:5]:
        try:
            lines = [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, UnicodeDecodeError):
            return False
        if not lines:
            continue
        parts = lines[0].split()
        if len(parts) in (15, 16) and not parts[0].replace(".", "", 1).isdigit():
            try:
                [float(v) for v in parts[1:15]]
                return True
            except ValueError:
                return False
    return False


def looks_like_boxes_json(path: Path) -> bool:
    """Kiểm tra file JSON có phải danh sách/cấu trúc box 3D (generic hoặc ASAM OpenLABEL) không."""
    if path.suffix.lower() != ".json":
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    if isinstance(data, dict):
        if "openlabel" in data:
            return True
        if isinstance(data.get("boxes"), list) and data["boxes"]:
            sample = data["boxes"][0]
            return isinstance(sample, dict) and ("center" in sample or "translation" in sample)
        if isinstance(data.get("annotations"), list) and data["annotations"]:
            sample = data["annotations"][0]
            return isinstance(sample, dict) and ("translation" in sample or "center" in sample)
    if isinstance(data, list) and data and isinstance(data[0], dict):
        keys = set(data[0])
        return bool(({"center", "size"} <= keys) or ({"translation", "size"} <= keys))
    return False


def read_kitti_labels(
    label_dir: Path,
    num_frames: int,
    ego_to_world: list[Matrix4],
    cam0_to_ego: Matrix4,
) -> list[Box3D]:
    """Đọc các file KITTI ``label_2/*.txt`` và chuyển box sang hệ world."""
    boxes: list[Box3D] = []
    txts = sorted(label_dir.glob("*.txt"), key=lambda p: natural_sort_key(p.name))
    for idx, path in enumerate(txts[:num_frames]):
        frame = int(path.stem) if path.stem.isdigit() and int(path.stem) < num_frames else idx
        cam0_to_world = mat_mul(ego_to_world[frame], cam0_to_ego)
        for obj_idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            parts = line.split()
            if len(parts) < 15 or parts[0].lower() == "dontcare":
                continue
            cls_name = parts[0]
            h, w, length = float(parts[8]), float(parts[9]), float(parts[10])
            x, y, z = float(parts[11]), float(parts[12]) - h * 0.5, float(parts[13])
            rot_y = float(parts[14])
            # KITTI camera frame: X phải, Y xuống, Z trước; xoay quanh trục Y.
            c, s = math.cos(rot_y), math.sin(rot_y)
            obj_to_cam: Matrix4 = [
                [c, 0.0, s, x],
                [0.0, 1.0, 0.0, y],
                [-s, 0.0, c, z],
                [0.0, 0.0, 0.0, 1.0],
            ]
            tracked = len(parts) >= 16
            track_id = parts[15] if tracked else f"f{frame}_o{obj_idx}"
            boxes.append(
                Box3D(
                    frame=frame,
                    track_id=track_id,
                    class_name=cls_name,
                    size_lwh=(length, w, h),
                    obj_to_world=mat_mul(cam0_to_world, obj_to_cam),
                    tracked=tracked,
                )
            )
    return boxes


def read_generic_boxes_json(
    path: Path, ego_to_world: Optional[list[Matrix4]] = None
) -> list[Box3D]:
    """Đọc box 3D từ JSON danh sách đối tượng hoặc cấu trúc ASAM OpenLABEL tối giản."""
    data = json.loads(path.read_text(encoding="utf-8"))
    entries: list[dict] = []
    if isinstance(data, list):
        entries = [item for item in data if isinstance(item, dict)]
    elif isinstance(data, dict) and "openlabel" in data:
        ol = data["openlabel"]
        obj_types = {
            oid: str(meta.get("type", "vehicle"))
            for oid, meta in (ol.get("objects") or {}).items()
            if isinstance(meta, dict)
        }
        for frame_key, frame_data in (ol.get("frames") or {}).items():
            if not str(frame_key).isdigit() or not isinstance(frame_data, dict):
                continue
            for oid, obj_entry in (frame_data.get("objects") or {}).items():
                cuboids = (obj_entry.get("object_data") or {}).get("cuboid") or []
                for cuboid in cuboids:
                    vals = cuboid.get("val") or []
                    if len(vals) == 10:
                        # OpenLABEL cuboid 10 số: x, y, z, qx, qy, qz, qw, sx, sy, sz
                        entries.append(
                            {
                                "frame": int(frame_key),
                                "track_id": str(oid),
                                "class_name": obj_types.get(str(oid), "vehicle"),
                                "translation": vals[0:3],
                                "quaternion_xyzw": vals[3:7],
                                "size": vals[7:10],
                            }
                        )
    elif isinstance(data, dict):
        raw_list = data.get("boxes") or data.get("annotations") or []
        entries = [item for item in raw_list if isinstance(item, dict)]

    boxes: list[Box3D] = []
    for idx, item in enumerate(entries):
        frame = int(item.get("frame", item.get("frame_index", 0)))
        tracked = "track_id" in item or "id" in item
        track_id = str(item.get("track_id", item.get("id", f"obj_{idx}")))
        cls_name = str(item.get("class_name", item.get("class", item.get("type", "vehicle"))))
        center_raw = item.get("center") or item.get("translation")
        size_raw = item.get("size") or item.get("dimensions")
        if not isinstance(center_raw, list) or len(center_raw) != 3:
            continue
        if not isinstance(size_raw, list) or len(size_raw) != 3:
            continue
        center = (float(center_raw[0]), float(center_raw[1]), float(center_raw[2]))
        size = (float(size_raw[0]), float(size_raw[1]), float(size_raw[2]))
        if isinstance(item.get("quaternion_xyzw"), list) and len(item["quaternion_xyzw"]) == 4:
            mat = quat_to_matrix4(item["quaternion_xyzw"], center, order="xyzw")
        elif isinstance(item.get("rotation"), list) and len(item["rotation"]) == 4:
            mat = quat_to_matrix4(item["rotation"], center, order="wxyz")
        else:
            yaw = float(item.get("yaw", item.get("heading", 0.0)))
            mat = _yaw_to_matrix4(yaw, center)
        if item.get("frame_coord") == "ego" and ego_to_world and 0 <= frame < len(ego_to_world):
            mat = mat_mul(ego_to_world[frame], mat)
        boxes.append(Box3D(frame, track_id, cls_name, size, mat, tracked))
    return boxes


def write_instances(boxes: list[Box3D], num_frames: int, instances_dir: Path) -> None:
    """Ghi danh sách ``Box3D`` ra ``instances/instances_info.json`` và ``frame_instances.json``."""
    instances_dir.mkdir(parents=True, exist_ok=True)
    by_track: dict[str, list[Box3D]] = {}
    for box in boxes:
        by_track.setdefault(box.track_id, []).append(box)

    instances_info: dict[str, dict[str, object]] = {}
    frame_instances: dict[str, list[int]] = {str(f): [] for f in range(num_frames)}

    for numeric_id, (_, track_boxes) in enumerate(sorted(by_track.items())):
        track_boxes.sort(key=lambda b: b.frame)
        sizes = [b.size_lwh for b in track_boxes]
        mean_size = [sum(s[i] for s in sizes) / len(sizes) for i in range(3)]
        frame_ids: list[int] = []
        obj_to_world: list[Matrix4] = []
        for box in track_boxes:
            if not (0 <= box.frame < num_frames):
                continue
            frame_ids.append(box.frame)
            obj_to_world.append(box.obj_to_world)
            frame_instances[str(box.frame)].append(numeric_id)
        if not frame_ids:
            continue
        instances_info[str(numeric_id)] = {
            "id": numeric_id,
            "class_name": track_boxes[0].class_name,
            "frame_annotations": {
                "frame_idx": frame_ids,
                "obj_to_world": obj_to_world,
                "box_size": [mean_size for _ in frame_ids],
            },
        }

    (instances_dir / "instances_info.json").write_text(
        json.dumps(instances_info, indent=2), encoding="utf-8"
    )
    (instances_dir / "frame_instances.json").write_text(
        json.dumps(frame_instances, indent=2), encoding="utf-8"
    )
