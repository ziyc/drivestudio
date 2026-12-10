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


def road_for_run(
    workdir_root: Path, run_dir: Path, cache_key: str, camera_poses: dict[str, object]
) -> RoadFile:
    """Căn artifact đường được chọn với world của run bằng các camera chung.

    Kiểm các mốc đầu, giữa và cuối của mọi camera chung để từ chối sai split hoặc phép căn
    không cứng. OpenDRIVE dùng world z-up nên không nhận phép căn đổi trục trọng lực.

    Args:
        workdir_root: Thư mục chứa cảnh và cache.
        run_dir: Run có split xác định thứ tự khung.
        cache_key: Khoá artifact road cùng cảnh, không chọn ngầm bản mới nhất.
        camera_poses: Pose camera → world của run, mỗi camera có N ma trận 4×4.

    Returns:
        RoadFile trong world của run, kèm khoá nguồn và phép căn trong provenance.params.

    Raises:
        ValueError: Nếu sai artifact, camera, số khung hoặc hệ world không tương thích.
    """
    import numpy as np

    from drive2sim.core.schema import ArtifactRecord, RunRecord
    from drive2sim.core.sensors import CanonicalSensorReader
    from drive2sim.engine.cache import CacheStore
    from drive2sim.engine.workdir import Workdir

    workdir = Workdir(workdir_root)
    run = files.load(run_dir / "d2s" / "run.json", RunRecord)
    split = workdir.load_split(run.scene_id, run.split_id)
    if not cache_key.startswith(run.scene_id + "/"):
        raise ValueError("artifact đường không thuộc cảnh của run")
    path = CacheStore(workdir.cache_dir).lookup(cache_key)
    if path is None:
        raise ValueError("artifact đường chưa hoàn tất hoặc không tồn tại")
    artifact = files.load(path / _ARTIFACT_FILE, ArtifactRecord)
    road = load_road(path)
    if (
        artifact.artifact_type != "road"
        or artifact.cache_key != cache_key
        or road.scene_id != run.scene_id
    ):
        raise ValueError("artifact không đúng loại đường của cảnh này")
    scene = workdir.load_scene(run.scene_id)
    reader = CanonicalSensorReader(scene.root, scene.manifest)
    first, last = split.frame_range
    count = last - first + 1
    alignment = None
    max_error = 0.0
    for name in sorted(set(split.cameras) & set(camera_poses)):
        poses = np.asarray(camera_poses[name], dtype=float).reshape(-1, 4, 4)
        if len(poses) != count:
            raise ValueError("quỹ đạo camera không khớp số khung của split")
        for offset in sorted({0, count // 2, count - 1}):
            source = np.asarray(reader.read_camera(first + offset, name).T_cam_world)
            target = poses[offset]
            candidate = target @ np.linalg.inv(source)
            if alignment is None:
                alignment = candidate
            expected = alignment @ source
            error = float(np.linalg.norm(expected[:3, 3] - target[:3, 3]))
            max_error = max(max_error, error)
            if error > 0.05 or not np.allclose(expected[:3, :3], target[:3, :3], atol=1e-3):
                raise ValueError(
                    "camera của run không cùng phép căn cứng với cảnh; không gắn road"
                )
    if alignment is None:
        raise ValueError("không có camera chung để căn road với run")
    rotation = alignment[:3, :3]
    if (
        not np.isfinite(alignment).all()
        or not np.allclose(alignment[3], [0, 0, 0, 1], atol=1e-5)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4)
        or not np.allclose(rotation[2], [0, 0, 1], atol=1e-4)
    ):
        raise ValueError("world của run không giữ trục z-up; chưa thể gắn road OpenDRIVE an toàn")
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    result = transform_road(road, yaw, *alignment[:3, 3].tolist())
    result.provenance.params = {
        **result.provenance.params,
        "source_cache_key": cache_key,
        "T_scene_run": alignment.tolist(),
        "alignment_max_error_m": max_error,
    }
    return result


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
