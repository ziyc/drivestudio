"""Đọc, kiểm tra và chuẩn hoá các định dạng point cloud LiDAR phổ biến trong xe tự hành.

Hỗ trợ trực tiếp:
- ``.bin``: KITTI (4 float32: ``x,y,z,i``), nuScenes (5 float32: ``x,y,z,i,ring``), Boreas (6
  float32: ``x,y,z,i,ring,ts``) — tự suy số cột từ kích thước file và kiểm khoảng giá trị.
- ``.pcd``: định dạng PCL/ROS (``ASCII`` và ``binary`` không nén).
- ``.ply``: định dạng Stanford PLY (``ascii`` và ``binary_little_endian``).
- ``.las`` / ``.laz``: định dạng ASPRS LiDAR (đọc qua ``laspy`` trong ``drive2sim[ingest]``).

Tất cả đều chuẩn hoá về file nhị phân ``.bin`` gồm 4 ``float32`` little-endian mỗi điểm
``(x, y, z, intensity)`` theo CONTRACTS mục 2.1.
"""

import math
import os
import shutil
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

POINTCLOUD_SUFFIXES: frozenset[str] = frozenset({".bin", ".pcd", ".ply", ".las", ".laz"})
_PCD_TYPE_STRUCT = {
    ("F", 4): "f",
    ("F", 8): "d",
    ("I", 1): "b",
    ("I", 2): "h",
    ("I", 4): "i",
    ("U", 1): "B",
    ("U", 2): "H",
    ("U", 4): "I",
}
_PLY_TYPE_STRUCT = {
    "char": "b",
    "int8": "b",
    "uchar": "B",
    "uint8": "B",
    "short": "h",
    "int16": "h",
    "ushort": "H",
    "uint16": "H",
    "int": "i",
    "int32": "i",
    "uint": "I",
    "uint32": "I",
    "float": "f",
    "float32": "f",
    "double": "d",
    "float64": "d",
}


@dataclass(frozen=True)
class PointCloudInfo:
    """Thông tin tóm tắt một file point cloud sau khi kiểm tra nhanh phần đầu/mẫu."""

    format: str
    num_points: int
    fields_per_point: int
    valid: bool
    error: Optional[str] = None


def _looks_like_outdoor_xyz(points: Sequence[tuple[float, float, float]]) -> bool:
    """Kiểm tra mẫu điểm ``(x, y, z)`` hữu hạn và nằm trong tầm LiDAR ngoài trời hợp lý."""
    if not points:
        return False
    valid_count = 0
    for x, y, z in points:
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return False
        if abs(x) <= 500.0 and abs(y) <= 500.0 and abs(z) <= 200.0:
            valid_count += 1
    return valid_count >= max(1, int(0.8 * len(points)))


def _infer_bin_stride(path: Path) -> Optional[int]:
    """Tự suy số cột ``float32`` (4, 5 hoặc 6) của file LiDAR ``.bin`` bằng mẫu điểm thực."""
    size = path.stat().st_size
    if size == 0 or size % 4 != 0:
        return None
    sample_bytes = path.read_bytes()[: 4 * 6 * 64]
    candidates = [cols for cols in (4, 5, 6) if size % (cols * 4) == 0]
    for cols in candidates:
        count = min(len(sample_bytes) // (cols * 4), 64)
        if count == 0:
            continue
        pts = [struct.unpack_from("<3f", sample_bytes, i * cols * 4) for i in range(count)]
        if _looks_like_outdoor_xyz(pts):
            return cols
    return 4 if size % 16 == 0 else None


def _parse_pcd_header(raw: bytes) -> tuple[dict[str, list[str]], int]:
    """Đọc header văn bản của file ``.pcd``; trả về ``(header_dict, offset_dữ_liệu)``."""
    header: dict[str, list[str]] = {}
    pos = 0
    while pos < len(raw):
        newline = raw.find(b"\n", pos)
        end = len(raw) if newline == -1 else newline
        line = raw[pos:end].decode("ascii", errors="replace").strip()
        pos = end + 1
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        key = parts[0].upper()
        header[key] = parts[1:]
        if key == "DATA":
            return header, pos
    raise ValueError("file .pcd thiếu dòng DATA trong header")


def _read_pcd(
    path: Path, max_points: Optional[int] = None
) -> list[tuple[float, float, float, float]]:
    """Đọc điểm ``(x, y, z, intensity)`` từ file ``.pcd`` (ASCII hoặc binary không nén)."""
    raw = path.read_bytes()
    header, offset = _parse_pcd_header(raw)
    fields = [f.lower() for f in header.get("FIELDS", ())]
    if not {"x", "y", "z"} <= set(fields):
        raise ValueError(f"file .pcd thiếu trường x/y/z (có: {fields})")
    ix, iy, iz = fields.index("x"), fields.index("y"), fields.index("z")
    ii = next(
        (fields.index(name) for name in ("intensity", "i", "reflectivity") if name in fields), None
    )
    data_mode = (header.get("DATA") or [""])[0].lower()
    points: list[tuple[float, float, float, float]] = []

    if data_mode == "ascii":
        text = raw[offset:].decode("utf-8", errors="replace")
        for line in text.splitlines():
            parts = line.split()
            if len(parts) < len(fields):
                continue
            x, y, z = float(parts[ix]), float(parts[iy]), float(parts[iz])
            intensity = float(parts[ii]) if ii is not None else 0.0
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                points.append((x, y, z, intensity if math.isfinite(intensity) else 0.0))
                if max_points is not None and len(points) >= max_points:
                    break
        return points

    if data_mode == "binary":
        sizes = [int(v) for v in header.get("SIZE", ())]
        types = [v.upper() for v in header.get("TYPE", ())]
        counts = [int(v) for v in header.get("COUNT", ["1"] * len(fields))]
        if len(sizes) != len(fields) or len(types) != len(fields):
            raise ValueError("header .pcd không khớp FIELDS/SIZE/TYPE")
        fmt_parts = ["<"]
        field_offsets: list[int] = []
        col_index = 0
        for ftype, fsize, fcount in zip(types, sizes, counts):
            code = _PCD_TYPE_STRUCT.get((ftype, fsize))
            if code is None:
                raise ValueError(f"kiểu dữ liệu .pcd không hỗ trợ: {ftype}{fsize}")
            field_offsets.append(col_index)
            fmt_parts.append(f"{fcount}{code}" if fcount > 1 else code)
            col_index += fcount
        row_struct = struct.Struct("".join(fmt_parts))
        total_points = int((header.get("POINTS") or ["0"])[0])
        limit = min(total_points, max_points) if max_points is not None else total_points
        pos = offset
        for _ in range(limit):
            if pos + row_struct.size > len(raw):
                break
            row = row_struct.unpack_from(raw, pos)
            pos += row_struct.size
            x = float(row[field_offsets[ix]])
            y = float(row[field_offsets[iy]])
            z = float(row[field_offsets[iz]])
            intensity = float(row[field_offsets[ii]]) if ii is not None else 0.0
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                points.append((x, y, z, intensity if math.isfinite(intensity) else 0.0))
        return points

    raise ValueError(f"chế độ DATA của .pcd chưa hỗ trợ: {data_mode!r}")


def _read_ply(
    path: Path, max_points: Optional[int] = None
) -> list[tuple[float, float, float, float]]:
    """Đọc điểm ``(x, y, z, intensity)`` từ file ``.ply`` (ASCII hoặc binary_little_endian)."""
    raw = path.read_bytes()
    if not raw.startswith(b"ply"):
        raise ValueError("không phải file .ply hợp lệ")
    marker = raw.find(b"end_header")
    if marker == -1:
        raise ValueError("file .ply thiếu end_header")
    header_end = raw.find(b"\n", marker)
    offset = len(raw) if header_end == -1 else header_end + 1
    header_lines = raw[:marker].decode("ascii", errors="replace").splitlines()

    fmt = ""
    in_vertex = False
    vertex_count = 0
    props: list[tuple[str, str]] = []
    for line in header_lines:
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1].lower()
        elif parts[0] == "element" and len(parts) >= 3:
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                vertex_count = int(parts[2])
        elif parts[0] == "property" and in_vertex and len(parts) == 3:
            props.append((parts[1].lower(), parts[2].lower()))

    names = [name for _, name in props]
    if not {"x", "y", "z"} <= set(names):
        raise ValueError(f"file .ply thiếu thuộc tính x/y/z (có: {names})")
    ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
    ii = next(
        (
            names.index(k)
            for k in ("intensity", "scalar_intensity", "i", "reflectivity")
            if k in names
        ),
        None,
    )
    limit = min(vertex_count, max_points) if max_points is not None else vertex_count
    points: list[tuple[float, float, float, float]] = []

    if fmt == "ascii":
        for line in raw[offset:].decode("utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) < len(props):
                continue
            x, y, z = float(parts[ix]), float(parts[iy]), float(parts[iz])
            intensity = float(parts[ii]) if ii is not None else 0.0
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                points.append((x, y, z, intensity if math.isfinite(intensity) else 0.0))
                if len(points) >= limit:
                    break
        return points

    if fmt in ("binary_little_endian", "binary_big_endian"):
        endian = "<" if fmt == "binary_little_endian" else ">"
        codes = []
        for ptype, _ in props:
            code = _PLY_TYPE_STRUCT.get(ptype)
            if code is None:
                raise ValueError(f"kiểu thuộc tính .ply không hỗ trợ: {ptype}")
            codes.append(code)
        row_struct = struct.Struct(endian + "".join(codes))
        pos = offset
        for _ in range(limit):
            if pos + row_struct.size > len(raw):
                break
            row = row_struct.unpack_from(raw, pos)
            pos += row_struct.size
            x, y, z = float(row[ix]), float(row[iy]), float(row[iz])
            intensity = float(row[ii]) if ii is not None else 0.0
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                points.append((x, y, z, intensity if math.isfinite(intensity) else 0.0))
        return points

    raise ValueError(f"định dạng .ply không hỗ trợ: {fmt!r}")


def _read_las(
    path: Path, max_points: Optional[int] = None
) -> list[tuple[float, float, float, float]]:
    """Đọc điểm ``(x, y, z, intensity)`` từ ``.las``/``.laz`` bằng ``laspy`` (gói ``[ingest]``)."""
    try:
        import laspy  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError(
            'cần gói laspy để đọc LiDAR .las/.laz; cài: pip install "drive2sim[ingest]"'
        ) from error
    las = laspy.read(str(path))
    xs, ys, zs = las.x, las.y, las.z
    has_int = hasattr(las, "intensity")
    intensities = las.intensity if has_int else None
    total = len(xs) if max_points is None else min(len(xs), max_points)
    points: list[tuple[float, float, float, float]] = []
    for i in range(total):
        x, y, z = float(xs[i]), float(ys[i]), float(zs[i])
        inten = float(intensities[i]) if intensities is not None else 0.0
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            points.append((x, y, z, inten))
    return points


def inspect_pointcloud(path: Path) -> PointCloudInfo:
    """Kiểm tra nhanh một file point cloud có đúng định dạng và đọc được mẫu điểm không."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".bin":
            cols = _infer_bin_stride(path)
            if cols is None:
                return PointCloudInfo(
                    "bin", 0, 0, False, "không khớp cấu trúc float32 (4/5/6 cột)"
                )
            num_points = path.stat().st_size // (cols * 4)
            return PointCloudInfo("bin", num_points, cols, True)
        if suffix == ".pcd":
            pts = _read_pcd(path, max_points=64)
            header, _ = _parse_pcd_header(path.read_bytes()[:4096])
            total = int((header.get("POINTS") or [str(len(pts))])[0])
            return PointCloudInfo(
                "pcd", total, 4, bool(pts), None if pts else "không có điểm hợp lệ"
            )
        if suffix == ".ply":
            pts = _read_ply(path, max_points=64)
            return PointCloudInfo(
                "ply", len(pts), 4, bool(pts), None if pts else "không có điểm hợp lệ"
            )
        if suffix in (".las", ".laz"):
            raw = path.read_bytes()[:256]
            if not raw.startswith(b"LASF"):
                return PointCloudInfo(suffix.lstrip("."), 0, 0, False, "thiếu chữ ký LASF")
            # Legacy point count nằm ở byte 107..111 của header LAS 1.2-1.4.
            legacy_count = struct.unpack_from("<I", raw, 107)[0] if len(raw) >= 111 else 0
            return PointCloudInfo(suffix.lstrip("."), legacy_count, 4, True)
    except (OSError, ValueError, RuntimeError) as error:
        return PointCloudInfo(suffix.lstrip("."), 0, 0, False, str(error))
    return PointCloudInfo(suffix.lstrip("."), 0, 0, False, f"đuôi không hỗ trợ: {suffix}")


def read_pointcloud_xyzi(
    path: Path, max_points: Optional[int] = None
) -> list[tuple[float, float, float, float]]:
    """Đọc danh sách điểm ``(x, y, z, intensity)`` từ ``.bin``, ``.pcd``, ``.ply``, ``.las``."""
    suffix = path.suffix.lower()
    if suffix == ".bin":
        cols = _infer_bin_stride(path)
        if cols is None:
            raise ValueError(f"file LiDAR .bin không hợp lệ: {path}")
        raw = path.read_bytes()
        stride = cols * 4
        total = len(raw) // stride
        limit = min(total, max_points) if max_points is not None else total
        points: list[tuple[float, float, float, float]] = []
        for i in range(limit):
            x, y, z, intensity = struct.unpack_from("<4f", raw, i * stride)
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                points.append((x, y, z, intensity if math.isfinite(intensity) else 0.0))
        return points
    if suffix == ".pcd":
        return _read_pcd(path, max_points=max_points)
    if suffix == ".ply":
        return _read_ply(path, max_points=max_points)
    if suffix in (".las", ".laz"):
        return _read_las(path, max_points=max_points)
    raise ValueError(f"định dạng LiDAR chưa hỗ trợ: {suffix}")


def write_lidar_bin(points: Sequence[Sequence[float]], target: Path) -> None:
    """Ghi danh sách điểm ``(x, y, z, intensity)`` ra file ``.bin`` float32 little-endian."""
    with target.open("wb") as handle:
        for point in points:
            if len(point) < 3:
                raise ValueError(
                    f"mỗi điểm LiDAR cần ít nhất 3 toạ độ (x, y, z), nhận {len(point)}"
                )
            x, y, z = float(point[0]), float(point[1]), float(point[2])
            intensity = float(point[3]) if len(point) >= 4 else 0.0
            handle.write(struct.pack("<4f", x, y, z, intensity))


def convert_pointcloud_to_bin(source: Path, target: Path, copy_files: bool = False) -> None:
    """Chuyển bất kỳ file point cloud hỗ trợ nào thành ``target`` dạng 4 float32 ``.bin``.

    Nếu ``source`` đã là file ``.bin`` chuẩn 4 cột float32 thì hard link/chép trực tiếp không cần
    giải mã từng điểm.
    """
    if source.suffix.lower() == ".bin" and _infer_bin_stride(source) == 4:
        if not copy_files:
            try:
                os.link(source, target)
                return
            except OSError:
                pass
        shutil.copy2(source, target)
        return
    write_lidar_bin(read_pointcloud_xyzi(source), target)
