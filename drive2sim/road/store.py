"""Tìm, đọc và biến đổi lớp đường (``road/``) của một cảnh, thuần Python.

File này chứa:
- ``ROAD_FILE``, ``XODR_FILE``, ``REPORT_FILE``: tên file trong thư mục artifact ``road``.
- ``find_road``: thư mục ``road`` dùng cho một cảnh: bản mới nhất trong ``cache/<scene_id>/``
  (do ``prep.road`` ghi), không có thì ``data/<scene_id>/road/`` nếu có ``road.json``.
- ``load_road``: đọc ``road.json`` thành ``RoadFile``.
- ``transform_road``: đưa đường sang hệ khác bằng phép quay quanh trục z cộng tịnh tiến (dùng khi
  ghép đường vào ``scene.usdz`` có hệ world khác hệ của cảnh).
- ``road_summary``: tóm tắt ngắn cho CLI, Studio.

Xem docs/drive2sim/ROAD_DATA.md.
"""

import json
import math
from pathlib import Path
from typing import Optional

from drive2sim.core import files
from drive2sim.core.schema import RoadFile

ROAD_FILE = "road.json"
XODR_FILE = "map.xodr"
REPORT_FILE = "report.json"
_ARTIFACT_FILE = "artifact.json"


def find_road(workdir_root: Path, scene_id: str) -> Optional[Path]:
    """Thư mục ``road`` của cảnh, ``None`` nếu chưa có.

    Args:
        workdir_root: Thư mục làm việc (chứa ``cache/``, ``data/``).
        scene_id: Định danh cảnh.

    Returns:
        Thư mục chứa ``road.json`` (bản cache mới nhất theo ``created_utc``), hoặc
        ``data/<scene_id>/road`` nếu có ``road.json``.
    """
    best: Optional[tuple[str, Path]] = None
    scene_cache = Path(workdir_root) / "cache" / scene_id
    if scene_cache.is_dir():
        for entry in scene_cache.iterdir():
            record = entry / _ARTIFACT_FILE
            if entry.name.endswith(".partial") or not (entry / ROAD_FILE).is_file():
                continue
            try:
                data = json.loads(record.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if data.get("artifact_type") != "road":
                continue
            stamp = str(data.get("created_utc", ""))
            if best is None or stamp > best[0]:
                best = (stamp, entry)
    if best is not None:
        return best[1]
    scene_road = Path(workdir_root) / "data" / scene_id / "road"
    return scene_road if (scene_road / ROAD_FILE).is_file() else None


def load_road(road_dir: Path) -> RoadFile:
    """Đọc ``road.json`` trong ``road_dir``."""
    return files.load(Path(road_dir) / ROAD_FILE, RoadFile)


def transform_road(road: RoadFile, yaw: float, tx: float, ty: float, tz: float) -> RoadFile:
    """Bản sao của ``road`` sau phép quay ``yaw`` quanh trục z rồi tịnh tiến ``(tx, ty, tz)``.

    Args:
        road: Lớp đường gốc.
        yaw: Góc quay (rad).
        tx: Tịnh tiến x.
        ty: Tịnh tiến y.
        tz: Tịnh tiến z.

    Returns:
        ``RoadFile`` mới; bề rộng, id làn, ``lane_offset`` giữ nguyên.
    """
    c, s = math.cos(yaw), math.sin(yaw)

    def move(x: float, y: float, z: float) -> tuple[float, float, float]:
        return c * x - s * y + tx, s * x + c * y + ty, z + tz

    stations = []
    for st in road.reference_line:
        x, y, z = move(st.x, st.y, st.z)
        heading = math.atan2(math.sin(st.heading + yaw), math.cos(st.heading + yaw))
        stations.append(st.model_copy(update={"x": x, "y": y, "z": z, "heading": heading}))
    lanes = [
        lane.model_copy(update={"centerline": [move(*p) for p in lane.centerline]})
        for lane in road.lanes
    ]
    return road.model_copy(update={"reference_line": stations, "lanes": lanes})


def road_summary(road: RoadFile) -> dict[str, object]:
    """Tóm tắt ngắn: chiều dài, số làn theo chiều, bề rộng, độ phủ, kiểm xodr."""
    q = road.quality
    return {
        "scene_id": road.scene_id,
        "backend": road.provenance.backend,
        "length_m": q.length_m,
        "driving_lanes": q.driving_lanes,
        "forward_lanes": q.forward_lanes,
        "backward_lanes": q.backward_lanes,
        "lane_width_m": q.lane_width_m,
        "lane_width_source": q.lane_width_source,
        "ego_in_surface": q.ego_in_surface,
        "surface_coverage": q.surface_coverage,
        "track_in_lane": q.track_in_lane,
        "track_in_same_direction_lane": q.track_in_same_direction_lane,
        "xodr_valid": road.validation.valid if road.validation else None,
    }
