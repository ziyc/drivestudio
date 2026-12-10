"""Đọc trực tiếp cấu trúc COLMAP (``sparse/0/cameras.{bin,txt}``, ``images.{bin,txt}``).

Hoạt động thuần Python (không cần pycolmap hay NumPy). Hỗ trợ cả hai định dạng nhị phân và văn
bản của COLMAP cùng các mô hình camera phổ biến (``SIMPLE_PINHOLE``, ``PINHOLE``,
``SIMPLE_RADIAL``, ``RADIAL``, ``OPENCV``, ``OPENCV_FISHEYE``, ``FULL_OPENCV``).

Quy ước COLMAP (https://colmap.github.io/format.html):
- Hệ trục camera theo OpenCV (+X phải, +Y xuống, +Z trước) — khớp 100% với ``drive2sim``.
- ``images.{bin,txt}`` lưu ``qvec = [qw, qx, qy, qz]`` và ``tvec`` là phép biến đổi
  ``world → cam``; module này đảo ngược sang ``cam → world``.
"""

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from drive2sim.ingest.readers.geometry import (
    Matrix4,
    invert_se3,
    natural_sort_key,
    quat_to_matrix4,
)

# Bảng mã camera COLMAP (colmap/src/colmap/sensor/models.h): id -> (tên, số tham số).
_COLMAP_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass(frozen=True)
class ColmapCamera:
    """Thông số một camera trong COLMAP đã quy đổi sang mô hình của ``drive2sim``."""

    colmap_id: int
    model: str  # "ideal_pinhole" | "opencv_pinhole" | "opencv_fisheye"
    width: int
    height: int
    intrinsics: list[float]


@dataclass(frozen=True)
class ColmapImage:
    """Một ảnh trong COLMAP kèm pose ``cam → world`` (hệ OpenCV)."""

    image_id: int
    camera_id: int
    name: str
    cam_to_world: Matrix4


def _map_colmap_model(model_name: str, params: list[float]) -> tuple[str, list[float]]:
    """Quy đổi mô hình camera COLMAP sang ``(model, intrinsics)`` của ``drive2sim``."""
    name = model_name.upper()
    if name == "SIMPLE_PINHOLE":
        f, cx, cy = params[0], params[1], params[2]
        return "ideal_pinhole", [f, f, cx, cy]
    if name == "PINHOLE":
        return "ideal_pinhole", [params[0], params[1], params[2], params[3]]
    if name == "SIMPLE_RADIAL":
        f, cx, cy, k1 = params[0], params[1], params[2], params[3]
        return "opencv_pinhole", [f, f, cx, cy, k1, 0.0, 0.0, 0.0, 0.0]
    if name == "RADIAL":
        f, cx, cy, k1, k2 = params[0], params[1], params[2], params[3], params[4]
        return "opencv_pinhole", [f, f, cx, cy, k1, k2, 0.0, 0.0, 0.0]
    if name == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = params[:8]
        return "opencv_pinhole", [fx, fy, cx, cy, k1, k2, p1, p2, 0.0]
    if name == "FULL_OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2, k3 = params[:9]
        return "opencv_pinhole", [fx, fy, cx, cy, k1, k2, p1, p2, k3]
    if name == "OPENCV_FISHEYE":
        return "opencv_fisheye", list(params[:8])
    if name == "SIMPLE_RADIAL_FISHEYE":
        f, cx, cy, k1 = params[:4]
        return "opencv_fisheye", [f, f, cx, cy, k1, 0.0, 0.0, 0.0]
    if name == "RADIAL_FISHEYE":
        f, cx, cy, k1, k2 = params[:5]
        return "opencv_fisheye", [f, f, cx, cy, k1, k2, 0.0, 0.0]
    raise ValueError(f"mô hình camera COLMAP chưa hỗ trợ: {model_name}")


def find_colmap_sparse_dir(root: Path) -> Optional[Path]:
    """Tìm thư mục chứa ``cameras.{bin,txt}`` và ``images.{bin,txt}`` của COLMAP."""
    for candidate in (root / "sparse" / "0", root / "sparse", root):
        has_cam = (candidate / "cameras.bin").is_file() or (candidate / "cameras.txt").is_file()
        has_img = (candidate / "images.bin").is_file() or (candidate / "images.txt").is_file()
        if has_cam and has_img:
            return candidate
    return None


def read_colmap_cameras(sparse_dir: Path) -> dict[int, ColmapCamera]:
    """Đọc ``cameras.bin`` hoặc ``cameras.txt`` của COLMAP."""
    bin_path = sparse_dir / "cameras.bin"
    if bin_path.is_file():
        raw = bin_path.read_bytes()
        offset = 0
        (num_cameras,) = struct.unpack_from("<Q", raw, offset)
        offset += 8
        cameras: dict[int, ColmapCamera] = {}
        for _ in range(num_cameras):
            cam_id, model_id, width, height = struct.unpack_from("<IiQQ", raw, offset)
            offset += 24
            if model_id not in _COLMAP_MODELS:
                raise ValueError(f"mã mô hình COLMAP không xác định: {model_id}")
            model_name, num_params = _COLMAP_MODELS[model_id]
            params = list(struct.unpack_from(f"<{num_params}d", raw, offset))
            offset += 8 * num_params
            d2s_model, intrinsics = _map_colmap_model(model_name, params)
            cameras[cam_id] = ColmapCamera(cam_id, d2s_model, int(width), int(height), intrinsics)
        return cameras

    txt_path = sparse_dir / "cameras.txt"
    cameras = {}
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cam_id = int(parts[0])
        model_name = parts[1]
        width, height = int(parts[2]), int(parts[3])
        params = [float(v) for v in parts[4:]]
        d2s_model, intrinsics = _map_colmap_model(model_name, params)
        cameras[cam_id] = ColmapCamera(cam_id, d2s_model, width, height, intrinsics)
    return cameras


def read_colmap_images(sparse_dir: Path) -> list[ColmapImage]:
    """Đọc ``images.bin`` hoặc ``images.txt`` của COLMAP và đổi sang ``cam → world``."""
    bin_path = sparse_dir / "images.bin"
    if bin_path.is_file():
        raw = bin_path.read_bytes()
        offset = 0
        (num_images,) = struct.unpack_from("<Q", raw, offset)
        offset += 8
        images: list[ColmapImage] = []
        for _ in range(num_images):
            img_id = struct.unpack_from("<I", raw, offset)[0]
            offset += 4
            qvec = struct.unpack_from("<4d", raw, offset)
            offset += 32
            tvec = struct.unpack_from("<3d", raw, offset)
            offset += 24
            cam_id = struct.unpack_from("<I", raw, offset)[0]
            offset += 4
            end_name = raw.index(b"\x00", offset)
            name = raw[offset:end_name].decode("utf-8")
            offset = end_name + 1
            (num_pts2d,) = struct.unpack_from("<Q", raw, offset)
            offset += 8 + num_pts2d * 24  # mỗi điểm 2D: (x: double, y: double, point3D_id: int64)
            w2c = quat_to_matrix4(qvec, tvec, order="wxyz")
            images.append(ColmapImage(int(img_id), int(cam_id), name, invert_se3(w2c)))
        images.sort(key=lambda img: natural_sort_key(img.name))
        return images

    txt_path = sparse_dir / "images.txt"
    lines = [
        line.strip()
        for line in txt_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    images = []
    # Mỗi ảnh trong images.txt chiếm đúng 2 dòng (dòng 1: pose + tên; dòng 2: điểm 2D).
    for idx in range(0, len(lines), 2):
        parts = lines[idx].split()
        img_id = int(parts[0])
        qvec = [float(v) for v in parts[1:5]]
        tvec = [float(v) for v in parts[5:8]]
        cam_id = int(parts[8])
        name = " ".join(parts[9:])
        w2c = quat_to_matrix4(qvec, tvec, order="wxyz")
        images.append(ColmapImage(img_id, cam_id, name, invert_se3(w2c)))
    images.sort(key=lambda img: img.name)
    return images


def read_colmap_points3d_xyz(sparse_dir: Path) -> list[tuple[float, float, float, float]]:
    """Đọc điểm thưa ``points3D.{bin,txt}`` (nếu có) thành danh sách ``(x, y, z, 0.5)``."""
    bin_path = sparse_dir / "points3D.bin"
    if bin_path.is_file():
        raw = bin_path.read_bytes()
        offset = 0
        (num_pts,) = struct.unpack_from("<Q", raw, offset)
        offset += 8
        points: list[tuple[float, float, float, float]] = []
        for _ in range(num_pts):
            offset += 8  # point3D_id (uint64)
            x, y, z = struct.unpack_from("<3d", raw, offset)
            offset += 24 + 3 + 8  # rgb (3B) + error (8B)
            (track_len,) = struct.unpack_from("<Q", raw, offset)
            offset += 8 + track_len * 8  # (image_id: uint32, point2D_idx: uint32)
            points.append((float(x), float(y), float(z), 0.5))
        return points

    txt_path = sparse_dir / "points3D.txt"
    if not txt_path.is_file():
        return []
    points = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 4:
            points.append((float(parts[1]), float(parts[2]), float(parts[3]), 0.5))
    return points
