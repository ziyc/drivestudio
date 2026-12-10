"""Đọc quỹ đạo ``ego_pose`` và mốc thời gian ``timestamps`` từ nhiều định dạng xe tự hành.

Hỗ trợ:
- Thư mục chứa file ma trận 4×4 hoặc 3×4 theo khung (``ego_pose/000.txt``, ``poses/000000.txt``).
- Một file văn bản nhiều dòng kiểu KITTI (12 hoặc 16 số mỗi dòng, tuỳ chọn chỉ số khung ở đầu).
- Một file TUM (``timestamp tx ty tz qx qy qz qw``).
- File CSV có tiêu đề cột (``x,y,z,qx,qy,qz,qw`` hoặc ``qw,qx,qy,qz``); tự phát hiện và báo lỗi
  rõ nếu là toạ độ GPS ``lat/lon`` chưa chiếu sang hệ mét.
- File JSON danh sách pose (kiểu nuScenes ``ego_pose.json`` hoặc danh sách ma trận 4×4).
- File ``timestamps`` 1 cột số: tự suy đơn vị (s, ms, us, ns) về micro-giây.
"""

import csv
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from drive2sim.ingest.readers.geometry import (
    Matrix4,
    flat_to_matrix4,
    is_se3,
    natural_sort_key,
    quat_to_matrix4,
)


@dataclass(frozen=True)
class ParsedPoses:
    """Kết quả đọc chuỗi pose từ một file hoặc thư mục."""

    source: Path
    format: str
    poses: list[Matrix4]
    timestamps_us: Optional[list[int]] = None
    frame_keys: Optional[list[str]] = None
    error: Optional[str] = None


def normalize_timestamps_to_us(raw_values: Sequence[float]) -> list[int]:
    """Chuẩn hoá dãy mốc thời gian (s / ms / us / ns hoặc số hiệu khung) sang micro-giây nguyên."""
    if not raw_values:
        return []
    first = abs(raw_values[0])
    # Phân loại theo bậc độ lớn phổ biến của Unix epoch hoặc thời gian chạy thực:
    # - >= 1e17: nano-giây (19 chữ số, vd. 1712345678000000000)
    # - >= 1e14: micro-giây (16 chữ số, vd. 1712345678000000)
    # - >= 1e11: mili-giây (13 chữ số, vd. 1712345678000)
    # - khác: coi là giây (float hoặc int) nếu có phần thập phân / bước < 1000, nhân 1e6.
    if first >= 1e17:
        scale = 1e-3
    elif first >= 1e14:
        scale = 1.0
    elif first >= 1e11:
        scale = 1e3
    elif first >= 1e8:
        scale = 1e6
    else:
        # Thời gian tương đối từ 0: xem bước trung vị
        if len(raw_values) >= 2:
            diffs = [abs(raw_values[i] - raw_values[i - 1]) for i in range(1, len(raw_values))]
            med = sorted(diffs)[len(diffs) // 2]
            if med >= 1e6:
                scale = 1e-3
            elif med >= 1e3:
                scale = 1.0
            elif med >= 10.0:
                scale = 1e3
            else:
                scale = 1e6
        else:
            scale = 1e6
    return [int(round(v * scale)) for v in raw_values]


def parse_timestamps_file(path: Path) -> Optional[list[int]]:
    """Đọc file mốc thời gian 1 cột số tăng ngặt; trả ``None`` nếu không phải file timestamps."""
    if path.suffix.lower() not in (".txt", ".csv"):
        return None
    try:
        lines = [
            line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    except (OSError, UnicodeDecodeError):
        return None
    if len(lines) < 2:
        return None
    start = 0
    try:
        float(lines[0].split(",")[0].split()[0])
    except ValueError:
        start = 1  # bỏ dòng tiêu đề CSV nếu có
    values: list[float] = []
    for line in lines[start:]:
        parts = line.replace(",", " ").split()
        if len(parts) != 1:
            return None
        try:
            num = float(parts[0])
        except ValueError:
            return None
        if not math.isfinite(num):
            return None
        values.append(num)
    if len(values) < 2:
        return None
    if any(values[i] <= values[i - 1] for i in range(1, len(values))):
        return None
    return normalize_timestamps_to_us(values)


def parse_pose_directory(directory: Path) -> Optional[ParsedPoses]:
    """Đọc thư mục chứa nhiều file ma trận pose ``*.txt`` (mỗi khung một file)."""
    txt_files = sorted(directory.glob("*.txt"), key=lambda p: natural_sort_key(p.name))
    if not txt_files:
        return None
    poses: list[Matrix4] = []
    keys: list[str] = []
    for path in txt_files:
        try:
            tokens = path.read_text(encoding="utf-8").split()
            vals = [float(t) for t in tokens]
        except (OSError, UnicodeDecodeError, ValueError):
            return None
        if len(vals) not in (12, 16):
            return None
        mat = flat_to_matrix4(vals)
        if not is_se3(mat):
            return ParsedPoses(directory, "dir_matrix", [], error=f"{path.name} không phải SE(3)")
        poses.append(mat)
        keys.append(path.stem)
    return ParsedPoses(directory, "dir_matrix", poses, frame_keys=keys)


def _parse_pose_csv(path: Path) -> Optional[ParsedPoses]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    rows = list(csv.DictReader(text.splitlines()))
    if not rows or not rows[0]:
        return None
    cols = {k.strip().lower(): k for k in rows[0] if k is not None}
    if {"lat", "lon"} <= set(cols) or {"latitude", "longitude"} <= set(cols):
        return ParsedPoses(
            path,
            "gps_csv",
            [],
            error="file CSV chứa toạ độ GPS (lat/lon) chưa chiếu sang hệ mét (ENU/UTM)",
        )
    if not ({"x", "y", "z"} <= set(cols) or {"tx", "ty", "tz"} <= set(cols)):
        return None
    kx = cols.get("x") or cols["tx"]
    ky = cols.get("y") or cols["ty"]
    kz = cols.get("z") or cols["tz"]
    if not {"qx", "qy", "qz", "qw"} <= set(cols):
        return None
    ts_key = next((cols[k] for k in ("timestamp", "timestamp_us", "time", "t") if k in cols), None)
    poses: list[Matrix4] = []
    raw_ts: list[float] = []
    for row in rows:
        try:
            trans = [float(row[kx]), float(row[ky]), float(row[kz])]
            quat = [
                float(row[cols["qx"]]),
                float(row[cols["qy"]]),
                float(row[cols["qz"]]),
                float(row[cols["qw"]]),
            ]
            poses.append(quat_to_matrix4(quat, trans, order="xyzw"))
            if ts_key is not None:
                raw_ts.append(float(row[ts_key]))
        except (ValueError, KeyError):
            return ParsedPoses(
                path, "csv_quat", [], error="dòng CSV pose chứa giá trị không hợp lệ"
            )
    ts_us = normalize_timestamps_to_us(raw_ts) if len(raw_ts) == len(poses) and raw_ts else None
    return ParsedPoses(path, "csv_quat", poses, timestamps_us=ts_us)


def _parse_pose_json(path: Path) -> Optional[ParsedPoses]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    items = data.get("poses") or data.get("ego_poses") if isinstance(data, dict) else data
    if not isinstance(items, list) or len(items) < 2:
        return None
    poses: list[Matrix4] = []
    raw_ts: list[float] = []
    for item in items:
        if (
            isinstance(item, list)
            and len(item) == 4
            and all(isinstance(r, list) and len(r) == 4 for r in item)
        ):
            mat = [[float(v) for v in r] for r in item]
            if not is_se3(mat):
                return ParsedPoses(
                    path, "json_pose", [], error="ma trận pose trong JSON không phải SE(3)"
                )
            poses.append(mat)
        elif isinstance(item, dict):
            if "translation" in item and "rotation" in item:
                trans = item["translation"]
                rot = item["rotation"]
                if (
                    isinstance(trans, list)
                    and len(trans) == 3
                    and isinstance(rot, list)
                    and len(rot) == 4
                ):
                    try:
                        poses.append(quat_to_matrix4(rot, trans, order="wxyz"))
                    except ValueError as error:
                        return ParsedPoses(path, "json_pose", [], error=str(error))
                    if isinstance(item.get("timestamp"), (int, float)):
                        raw_ts.append(float(item["timestamp"]))
                    continue
            return None
        else:
            return None
    ts_us = normalize_timestamps_to_us(raw_ts) if len(raw_ts) == len(poses) and raw_ts else None
    return ParsedPoses(path, "json_pose", poses, timestamps_us=ts_us)


def parse_pose_file(path: Path) -> Optional[ParsedPoses]:
    """Đọc chuỗi pose từ một file ``.txt``, ``.csv`` hoặc ``.json``."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _parse_pose_csv(path)
    if suffix == ".json":
        return _parse_pose_json(path)
    if suffix != ".txt":
        return None
    try:
        lines = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    except (OSError, UnicodeDecodeError):
        return None
    if len(lines) < 2:
        return None

    poses: list[Matrix4] = []
    raw_ts: list[float] = []
    keys: list[str] = []
    detected_format: Optional[str] = None
    for line in lines:
        parts = line.split()
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            return None
        if len(vals) == 8:
            # TUM: timestamp tx ty tz qx qy qz qw
            detected_format = detected_format or "tum"
            try:
                poses.append(quat_to_matrix4(vals[4:8], vals[1:4], order="xyzw"))
            except ValueError as error:
                return ParsedPoses(path, "tum", [], error=str(error))
            raw_ts.append(vals[0])
        elif len(vals) in (12, 16):
            detected_format = detected_format or "kitti_pose"
            mat = flat_to_matrix4(vals)
            if not is_se3(mat):
                return ParsedPoses(
                    path, "kitti_pose", [], error="dòng pose không phải ma trận SE(3)"
                )
            poses.append(mat)
        elif len(vals) in (13, 17) and parts[0].isdigit():
            # KITTI-360 style: <frame_id> <12 hoặc 16 số>
            detected_format = detected_format or "indexed_pose"
            mat = flat_to_matrix4(vals[1:])
            if not is_se3(mat):
                return ParsedPoses(
                    path, "indexed_pose", [], error="dòng pose không phải ma trận SE(3)"
                )
            poses.append(mat)
            keys.append(parts[0])
        else:
            return None

    ts_us = normalize_timestamps_to_us(raw_ts) if len(raw_ts) == len(poses) and raw_ts else None
    return ParsedPoses(
        path,
        detected_format or "txt_pose",
        poses,
        timestamps_us=ts_us,
        frame_keys=keys or None,
    )
