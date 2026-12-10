"""Lớp vật của nhãn tự động và ánh xạ sang từ vựng của loader DriveStudio theo dataset.

Backend trả box theo **lớp chuẩn** (10 lớp nuScenes detection, như CenterPoint của OpenPCDet).
Loader của từng dataset tra ``OBJECT_CLASS_NODE_MAPPING`` bằng tên lớp riêng (nuScenes:
``vehicle.car``; Waymo: ``Vehicle``; khung KITTI: ``Car``), nên khi ghi ``instances/`` phải đổi
sang đúng từ vựng của dataset của cảnh, nếu không loader lỗi ``KeyError`` lúc train.

File này chứa:
- ``CANONICAL_CLASSES``, ``STATIC_CLASSES``.
- ``canonical_class``: đổi tên lớp bất kỳ (GT của cảnh, đầu ra backend) về lớp chuẩn.
- ``loader_class``: lớp chuẩn → tên lớp của loader theo dataset; ``None`` nếu loader không dựng.
- ``eval_group``: nhóm lớp dùng khi chấm điểm (so GT với nhãn tự động khác từ vựng).
"""

from typing import Optional

from drive2sim.ingest.readers.boxes import normalize_class

CANONICAL_CLASSES: tuple[str, ...] = (
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "barrier",
    "traffic_cone",
)
# Vật tĩnh: không ghi vào instances/ (nền tĩnh đã dựng chúng).
STATIC_CLASSES = frozenset({"barrier", "traffic_cone"})

_ALIASES = {
    "vehicle.car": "car",
    "vehicle.emergency.police": "car",
    "vehicle.emergency.ambulance": "car",
    "vehicle.truck": "truck",
    "vehicle.bus.rigid": "bus",
    "vehicle.bus.bendy": "bus",
    "vehicle.trailer": "trailer",
    "vehicle.construction": "construction_vehicle",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "movable_object.barrier": "barrier",
    "movable_object.trafficcone": "traffic_cone",
    "car": "car",
    "van": "car",
    "vehicle": "car",
    "truck": "truck",
    "tram": "bus",
    "bus": "bus",
    "trailer": "trailer",
    "construction_vehicle": "construction_vehicle",
    "pedestrian": "pedestrian",
    "person_sitting": "pedestrian",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "cyclist": "bicycle",
    "barrier": "barrier",
    "traffic_cone": "traffic_cone",
}

_NUSCENES = {
    "car": "vehicle.car",
    "truck": "vehicle.truck",
    "bus": "vehicle.bus.rigid",
    "trailer": "vehicle.trailer",
    "construction_vehicle": "vehicle.construction",
    "pedestrian": "human.pedestrian.adult",
    "motorcycle": "vehicle.motorcycle",
    "bicycle": "vehicle.bicycle",
}
_WAYMO = {
    "car": "Vehicle",
    "truck": "Vehicle",
    "bus": "Vehicle",
    "trailer": "Vehicle",
    "construction_vehicle": "Vehicle",
    "pedestrian": "Pedestrian",
    "motorcycle": "Cyclist",
    "bicycle": "Cyclist",
}
_KITTI = {
    "car": "Car",
    "truck": "Truck",
    "bus": "Truck",
    "trailer": "Truck",
    "construction_vehicle": "Truck",
    "pedestrian": "Pedestrian",
    "motorcycle": "Cyclist",
    "bicycle": "Cyclist",
}
# Nhóm khi chấm điểm: từ vựng GT (ví dụ KITTI chỉ có Car/Truck/Pedestrian/Cyclist) thô hơn lớp
# chuẩn, nên so theo nhóm vehicle / pedestrian / cyclist.
_EVAL_GROUP = {
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "trailer": "vehicle",
    "construction_vehicle": "vehicle",
    "pedestrian": "pedestrian",
    "motorcycle": "cyclist",
    "bicycle": "cyclist",
}


def canonical_class(name: str) -> Optional[str]:
    """Đổi tên lớp của GT hoặc backend về lớp chuẩn; ``None`` nếu không biết.

    Thử tên đầy đủ (``vehicle.bus.rigid``), rồi tên lớp của loader KITTI qua ``normalize_class``.
    """
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key in _ALIASES:
        return _ALIASES[key]
    if key.startswith("human.pedestrian"):
        return "bicycle" if key.endswith("personal_mobility") else "pedestrian"
    kitti = normalize_class(name)
    if kitti is not None:
        return _ALIASES.get(kitti.lower())
    return None


def loader_class(canonical: str, dataset: str) -> Optional[str]:
    """Tên lớp ghi vào ``instances_info.json`` cho loader của ``dataset``.

    Args:
        canonical: Lớp chuẩn.
        dataset: ``manifest.source.dataset`` của cảnh.

    Returns:
        Tên lớp của loader, hoặc ``None`` khi lớp là vật tĩnh hoặc không biết.
    """
    if canonical in STATIC_CLASSES:
        return None
    table = _NUSCENES if dataset == "nuscenes" else _WAYMO if dataset == "waymo" else _KITTI
    return table.get(canonical)


def eval_group(name: str) -> Optional[str]:
    """Nhóm chấm điểm (``vehicle``, ``pedestrian``, ``cyclist``) của một tên lớp bất kỳ."""
    canonical = canonical_class(name)
    return _EVAL_GROUP.get(canonical) if canonical else None
