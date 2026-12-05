"""Đưa bản đồ làn của cảnh (``map/lanes.json``) vào gói xem trước của một run.

Bản đồ của cảnh nằm trong hệ của ``ego_pose/<khung>.txt`` (với nuPlan là UTM), còn mọi thứ trong
gói nằm trong hệ world của run. Với dataset mà loader DriveStudio lấy world là pose xe ở khung đầu
của run (``WORLD_FROM_FIRST_EGO_DATASETS``, ví dụ ``recon/data/loaders/nuplan.py``:
``inv(ego_to_world_start) @ ego_to_world_current``), phép đổi là ``inv(ego_pose[start_timestep])``.

File này chứa:
- ``to_run_world``: đổi bản đồ của cảnh sang hệ world của run.
- ``crop_near``: giữ làn và đoạn nối có điểm gần quỹ đạo.
- ``package_road_map``: đọc bản đồ của cảnh, đổi hệ, cắt quanh quỹ đạo camera; stage
  ``export.preview`` gọi rồi ghi kết quả thành ``map_lanes.json`` của gói (CONTRACTS mục 7).

Chỉ dùng Python thuần để chạy được cả trong môi trường nhẹ (Studio, test ``.venv``).
"""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from drive2sim.core import files
from drive2sim.core.schema import SCHEMA_VERSIONS, RoadMap
from drive2sim.ingest.readers.geometry import invert_se3

SCENE_MAP_FILE = Path("map") / "lanes.json"
PACKAGE_MAP_FILE = "map_lanes.json"
DEFAULT_RADIUS_M = 50.0
# Dataset mà world của run là pose xe ở khung đầu (loader DriveStudio của dataset đó)
WORLD_FROM_FIRST_EGO_DATASETS = frozenset({"nuplan"})

Matrix4 = list[list[float]]


def _transform_line(line: Sequence[Sequence[float]], matrix: Matrix4, z: float) -> list:
    """Đổi các điểm ``[x, y]`` (đặt ở độ cao ``z``) bằng ``matrix``, giữ lại ``[x, y]`` mới."""
    out = []
    for x, y in line:
        row0, row1 = matrix[0], matrix[1]
        out.append(
            [
                row0[0] * x + row0[1] * y + row0[2] * z + row0[3],
                row1[0] * x + row1[1] * y + row1[2] * z + row1[3],
            ]
        )
    return out


def to_run_world(road_map: RoadMap, first_ego_pose: Matrix4) -> RoadMap:
    """Đổi bản đồ từ hệ ``ego_pose`` của cảnh sang hệ world của run.

    Args:
        road_map: Bản đồ của cảnh (``frame`` là ``ego_pose``).
        first_ego_pose: ``ego_pose/<start_timestep>.txt`` của cảnh (xe → hệ ``ego_pose``, 4×4).

    Returns:
        Bản đồ mới có ``frame`` là ``world``. Điểm bản đồ là 2D nên được đặt ở độ cao của xe ở
        khung đầu trước khi đổi hệ; độ nghiêng của xe lúc đó chỉ làm lệch vài cm ở xa 50 m.

    Raises:
        ValueError: Nếu bản đồ không ở hệ ``ego_pose``.
    """
    if road_map.frame != "ego_pose":
        raise ValueError(f"bản đồ đã ở hệ {road_map.frame}, không phải ego_pose")
    matrix = invert_se3(first_ego_pose)
    z = first_ego_pose[2][3]
    data = road_map.model_dump()
    data["frame"] = "world"
    for item in data["lanes"] + data["connectors"]:
        item["centerline"] = _transform_line(item["centerline"], matrix, z)
    return RoadMap.model_validate(data)


def _near(
    line: Sequence[Sequence[float]], points: Sequence[Sequence[float]], radius: float
) -> bool:
    """``True`` nếu có điểm của ``line`` cách một điểm trong ``points`` không quá ``radius``."""
    limit = radius * radius
    for x, y in line:
        for px, py in points:
            if (x - px) ** 2 + (y - py) ** 2 <= limit:
                return True
    return False


def _thin(points: Sequence[Sequence[float]], spacing: float) -> list:
    """Bỏ bớt điểm quỹ đạo gần nhau hơn ``spacing`` (m) để việc cắt bản đồ nhanh hơn."""
    kept: list = []
    for point in points:
        if not kept or math.dist(point[:2], kept[-1][:2]) >= spacing:
            kept.append(list(point[:2]))
    return kept


def crop_near(
    road_map: RoadMap, trajectory_xy: Sequence[Sequence[float]], radius: float
) -> RoadMap:
    """Giữ làn và đoạn nối có ít nhất một điểm cách quỹ đạo không quá ``radius`` mét.

    Ảnh của cảnh dựng lại chỉ đúng gần chỗ camera đã đi qua, nên đường xa hơn chỉ giúp xe CARLA
    chạy vào chỗ không vẽ được; cắt cũng giữ ``map.xodr`` nhỏ.

    Args:
        road_map: Bản đồ, cùng hệ với ``trajectory_xy``.
        trajectory_xy: Các điểm ``[x, y, ...]`` của quỹ đạo.
        radius: Bán kính giữ lại (m).

    Returns:
        Bản đồ đã cắt; đoạn nối giữ lại vẫn có thể trỏ tới làn bị cắt (nơi dựng ``map.xodr`` bỏ
        liên kết đó).
    """
    points = _thin(trajectory_xy, max(radius / 10, 1.0))
    data = road_map.model_dump()
    data["lanes"] = [ln for ln in data["lanes"] if _near(ln["centerline"], points, radius)]
    data["connectors"] = [c for c in data["connectors"] if _near(c["centerline"], points, radius)]
    return RoadMap.model_validate(data)


def package_road_map(
    scene_dir: Path,
    dataset: str,
    start_timestep: int,
    trajectory_xy: Sequence[Sequence[float]],
    radius: float = DEFAULT_RADIUS_M,
) -> Optional[RoadMap]:
    """Bản đồ làn cho gói xem trước của một run: hệ world của run, cắt quanh quỹ đạo.

    Args:
        scene_dir: Thư mục ``data/<scene_id>/``.
        dataset: ``manifest.source.dataset`` của cảnh.
        start_timestep: ``data.start_timestep`` của run (khung đầu, gốc của hệ world).
        trajectory_xy: Vị trí camera trong hệ world của run (từ ``cameras.json``).
        radius: Bán kính cắt (m).

    Returns:
        Bản đồ đã đổi hệ và cắt, hoặc ``None`` khi cảnh không có ``map/lanes.json``, dataset
        chưa biết cách đổi sang world của run, thiếu ``ego_pose`` của khung đầu, hoặc không còn
        làn nào gần quỹ đạo.
    """
    path = scene_dir / SCENE_MAP_FILE
    pose_path = scene_dir / "ego_pose" / f"{start_timestep:03d}.txt"
    if not path.is_file() or dataset not in WORLD_FROM_FIRST_EGO_DATASETS:
        return None
    if not pose_path.is_file():
        return None
    values = [float(v) for v in pose_path.read_text(encoding="utf-8").split()]
    if len(values) != 16:
        return None
    first_pose = [values[i * 4 : i * 4 + 4] for i in range(4)]
    road_map = files.load(path, RoadMap)
    cropped = crop_near(to_run_world(road_map, first_pose), trajectory_xy, radius)
    if not cropped.lanes:
        return None
    return cropped.model_copy(update={"schema_version": SCHEMA_VERSIONS["map"]})
