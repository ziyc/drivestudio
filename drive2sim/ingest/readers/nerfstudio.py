"""Đọc trực tiếp định dạng ``transforms.json`` của Nerfstudio / Instant-NGP.

``transforms.json`` lưu đường dẫn ảnh, thông số nội tại (toàn cục hoặc theo từng khung) và ma trận
``transform_matrix`` 4×4 theo quy ước camera OpenGL/Blender (+X phải, +Y lên, -Z trước). Module
này tự động đổi sang quy ước OpenCV (+X phải, +Y xuống, +Z trước) của ``drive2sim``.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from drive2sim.ingest.readers.geometry import (
    Matrix4,
    convert_pose_opengl_to_opencv,
    is_se3,
)


@dataclass(frozen=True)
class NerfstudioFrame:
    """Một khung đọc từ ``transforms.json`` với pose ``cam → world`` hệ OpenCV."""

    image_path: Path
    camera_id: str
    model: str
    intrinsics: list[float]
    cam_to_world: Matrix4
    timestamp_us: Optional[int] = None


def find_transforms_json(root: Path) -> Optional[Path]:
    """Tìm file ``transforms.json`` (hoặc ``transforms_train.json``) ở gốc thư mục."""
    for name in ("transforms.json", "transforms_train.json"):
        candidate = root / name
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and isinstance(data.get("frames"), list) and data["frames"]:
                if isinstance(data["frames"][0], dict) and "transform_matrix" in data["frames"][0]:
                    return candidate
    return None


def _frame_intrinsics(data: dict, frame: dict) -> tuple[str, list[float]]:
    """Đọc ``(model, intrinsics)`` từ mức khung hoặc kế thừa từ gốc ``transforms.json``."""

    def _get(key: str, default: Optional[float] = None) -> Optional[float]:
        val = frame.get(key, data.get(key, default))
        return float(val) if isinstance(val, (int, float)) else default

    fl_x = _get("fl_x")
    fl_y = _get("fl_y") or fl_x
    w = _get("w")
    h = _get("h")
    if fl_x is None and isinstance(data.get("camera_angle_x"), (int, float)) and w:
        fl_x = 0.5 * w / math.tan(0.5 * float(data["camera_angle_x"]))
        fl_y = fl_x
    if fl_x is None or fl_y is None or fl_x <= 0 or fl_y <= 0:
        raise ValueError("transforms.json thiếu tiêu cự fl_x/fl_y (hoặc camera_angle_x + w)")
    cx = _get("cx") if _get("cx") is not None else (w * 0.5 if w else 0.0)
    cy = _get("cy") if _get("cy") is not None else (h * 0.5 if h else 0.0)
    raw_model = str(frame.get("camera_model", data.get("camera_model", "OPENCV"))).upper()
    k1 = _get("k1", 0.0) or 0.0
    k2 = _get("k2", 0.0) or 0.0
    if "FISHEYE" in raw_model:
        k3 = _get("k3", 0.0) or 0.0
        k4 = _get("k4", 0.0) or 0.0
        return "opencv_fisheye", [fl_x, fl_y, cx, cy, k1, k2, k3, k4]
    p1 = _get("p1", 0.0) or 0.0
    p2 = _get("p2", 0.0) or 0.0
    k3 = _get("k3", 0.0) or 0.0
    if all(abs(v) < 1e-12 for v in (k1, k2, p1, p2, k3)):
        return "ideal_pinhole", [fl_x, fl_y, cx, cy]
    return "opencv_pinhole", [fl_x, fl_y, cx, cy, k1, k2, p1, p2, k3]


def read_nerfstudio_transforms(transforms_path: Path) -> list[NerfstudioFrame]:
    """Đọc toàn bộ khung hợp lệ từ ``transforms.json`` và đổi pose sang hệ OpenCV."""
    data = json.loads(transforms_path.read_text(encoding="utf-8"))
    base_dir = transforms_path.parent
    frames_raw = data.get("frames") or []
    result: list[NerfstudioFrame] = []
    for entry in frames_raw:
        if (
            not isinstance(entry, dict)
            or "file_path" not in entry
            or "transform_matrix" not in entry
        ):
            continue
        rel = str(entry["file_path"])
        img_path = (base_dir / rel).resolve()
        if not img_path.is_file():
            # Một số bản xuất NeRF bỏ đuôi mở rộng trong file_path
            for suffix in (".png", ".jpg", ".jpeg"):
                cand = (base_dir / f"{rel}{suffix}").resolve()
                if cand.is_file():
                    img_path = cand
                    break
        raw_mat = entry["transform_matrix"]
        if not isinstance(raw_mat, list) or len(raw_mat) not in (3, 4):
            raise ValueError(f"transform_matrix không hợp lệ ở {rel}")
        mat: Matrix4 = [[float(v) for v in row] for row in raw_mat]
        if len(mat) == 3:
            mat.append([0.0, 0.0, 0.0, 1.0])
        if not is_se3(mat):
            raise ValueError(f"transform_matrix không phải SE(3) ở {rel}")
        cam_to_world = convert_pose_opengl_to_opencv(mat)
        model, intr = _frame_intrinsics(data, entry)
        cam_id = str(entry.get("camera_id") or entry.get("camera_name") or "cam_0")
        ts = entry.get("time") or entry.get("timestamp")
        ts_us = int(round(float(ts) * 1e6)) if isinstance(ts, (int, float)) else None
        result.append(NerfstudioFrame(img_path, cam_id, model, intr, cam_to_world, ts_us))
    if not result:
        raise ValueError(f"transforms.json không có khung hợp lệ: {transforms_path}")
    return result
