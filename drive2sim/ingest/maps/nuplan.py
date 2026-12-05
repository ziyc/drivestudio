"""Đọc làn đường của bản đồ nuPlan quanh quỹ đạo của một cảnh, ghi ``map/lanes.json``.

nuPlan có bản đồ HD riêng cho từng thành phố (``maps/<vùng>/<phiên bản>/map.gpkg``, GeoPackage).
File này lấy ra những gì CARLA cần để dựng mạng đường (CONTRACTS mục 2.3):

- tâm làn: bảng ``baseline_paths`` (một đường cho mỗi làn ``lane_fid`` hoặc đoạn nối
  ``lane_connector_fid``), theo chiều xe chạy;
- nhóm làn cùng chiều: ``lanes_polygons.lane_group_fid``;
- nối làn: ``lane_connectors`` (``exit_lane_fid`` → ``entry_lane_fid``, ``intersection_fid``);
- bề rộng: diện tích polygon của làn (``lanes_polygons``) hoặc của đoạn nối
  (``gen_lane_connectors_scaled_width_polygons``) chia chiều dài tâm. Trường ``width`` và
  ``max_speed`` của ``lanes_polygons`` không dùng được: mọi làn ở cả Las Vegas, Singapore và
  Boston đều ghi 12 và 25, trong khi bề rộng đo từ polygon là 3,5–4,6 m (đo 04/12/2026).

Hình học trong bản đồ là kinh độ, vĩ độ (EPSG:4326); pose xe trong log (``ego_pose``) và trong
cảnh đã ingest (``ego_pose/<khung>.txt``) là UTM với mã EPSG ghi ở cột ``ego_pose.epsg``, nên bản
đồ được chiếu sang UTM đó (``projection.py``). Chỉ giữ làn trong ``SCENE_RADIUS_M`` quanh quỹ đạo
của cảnh; gói xem trước cắt tiếp quanh quỹ đạo của run (``sim/road_map.py``).

File này chứa:
- ``find_log_db``, ``find_map_file``: tìm file log và bản đồ trong thư mục nuPlan gốc.
- ``read_lanes``: đọc làn quanh các vị trí cho trước, trả ``RoadMap``.
- ``write_scene_map``: hàm chính, gọi khi ingest cảnh nuPlan và bởi ``d2s scene map``.

Chỉ cần thư viện chuẩn (``sqlite3``), không cần nuplan-devkit.
"""

import math
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from drive2sim.core import files
from drive2sim.core.schema import SCHEMA_VERSIONS, Manifest, RoadMap
from drive2sim.ingest.maps.geopackage import parse_geometry
from drive2sim.ingest.maps.projection import lonlat_to_utm, utm_zone_from_epsg
from drive2sim.sim.road_map import SCENE_MAP_FILE

SCENE_RADIUS_M = 100.0
DEFAULT_WIDTH_M = 3.5
LONLAT_SRS = 4326

Point = tuple[float, float]


class MapNotFoundError(FileNotFoundError):
    """Không tìm thấy file log hoặc bản đồ nuPlan cần cho cảnh."""


def find_log_db(raw_dir: Path, log_name: str) -> Path:
    """Tìm file ``<log_name>.db`` trong thư mục nuPlan gốc.

    Thử ``nuplan-v1.1/splits/<split>/`` (cách ``scene ingest`` đọc) rồi tìm ở mọi thư mục con
    (bản tải về giải nén ra ``data/cache/<split>/``).

    Raises:
        MapNotFoundError: Không có file.
    """
    for pattern in (f"nuplan-v1.1/splits/*/{log_name}.db", f"**/{log_name}.db"):
        found = sorted(raw_dir.glob(pattern))
        if found:
            return found[0]
    raise MapNotFoundError(f"không thấy {log_name}.db trong {raw_dir}")


def find_map_file(raw_dir: Path, map_version: str) -> Path:
    """Tìm ``map.gpkg`` của vùng ``map_version`` (cột ``log.map_version``) trong thư mục gốc.

    Bản đồ nằm ở ``maps/<map_version>/<phiên bản>/map.gpkg`` (``maps`` cạnh ``nuplan-v1.1`` như
    ``map_root`` của script DriveStudio); có nhiều phiên bản thì lấy phiên bản mới nhất theo tên.

    Raises:
        MapNotFoundError: Không có file.
    """
    found = sorted((raw_dir / "maps" / map_version).glob("*/map.gpkg"))
    if not found:
        raise MapNotFoundError(
            f"không thấy maps/{map_version}/<phiên bản>/map.gpkg trong {raw_dir}"
        )
    return found[-1]


def _length(line: Sequence[Point]) -> float:
    """Chiều dài đường gấp khúc (m)."""
    return sum(math.dist(line[i], line[i + 1]) for i in range(len(line) - 1))


def _area(ring: Sequence[Point]) -> float:
    """Diện tích vòng đa giác (công thức shoelace, m²)."""
    total = 0.0
    for i in range(len(ring)):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % len(ring)]
        total += x0 * y1 - x1 * y0
    return abs(total) / 2


def read_lanes(
    db_path: Path,
    map_path: Path,
    positions: Sequence[Sequence[float]],
    radius: float = SCENE_RADIUS_M,
) -> RoadMap:
    """Đọc làn và đoạn nối có điểm cách ``positions`` không quá ``radius`` mét.

    Args:
        db_path: File log nuPlan (``.db``), để lấy mã EPSG và tên bản đồ.
        map_path: ``map.gpkg`` của vùng.
        positions: Vị trí xe ``[x, y, ...]`` theo UTM của log (ví dụ cột dời của
            ``ego_pose/<khung>.txt``).
        radius: Bán kính giữ làn (m).

    Returns:
        ``RoadMap`` ở hệ ``ego_pose`` (UTM của log), toạ độ ``[x, y]`` theo mét.

    Raises:
        ValueError: Nếu log không có ``ego_pose`` hoặc bản đồ dùng hệ toạ độ chưa hỗ trợ.
    """
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as log_db:
        row = log_db.execute("SELECT epsg FROM ego_pose LIMIT 1").fetchone()
        map_version = log_db.execute("SELECT map_version FROM log").fetchone()[0]
    if row is None:
        raise ValueError(f"{db_path.name} không có ego_pose")
    zone, north = utm_zone_from_epsg(int(row[0]))
    thinned: list[Point] = []
    for position in positions:
        point = (float(position[0]), float(position[1]))
        if not thinned or math.dist(point, thinned[-1]) >= 2.0:
            thinned.append(point)
    limit = radius * radius

    def near(line: Sequence[Point]) -> bool:
        return any(
            (x - px) ** 2 + (y - py) ** 2 <= limit
            for x, y in line[::4] + [line[-1]]
            for px, py in thinned
        )

    with sqlite3.connect(f"file:{map_path}?mode=ro", uri=True) as gpkg:
        srs = gpkg.execute(
            "SELECT srs_id FROM gpkg_geometry_columns WHERE table_name = 'baseline_paths'"
        ).fetchone()[0]

        def to_utm(blob: bytes) -> list[Point]:
            line = parse_geometry(blob)[0]
            if srs == LONLAT_SRS:
                return [lonlat_to_utm(lon, lat, zone, north) for lon, lat in line]
            if srs == int(row[0]):
                return line
            raise ValueError(f"bản đồ dùng hệ toạ độ EPSG:{srs}, chưa hỗ trợ")

        group_of = dict(gpkg.execute("SELECT lane_fid, lane_group_fid FROM lanes_polygons"))
        links = {
            fid: (exit_lane, entry_lane, intersection)
            for fid, exit_lane, entry_lane, intersection in gpkg.execute(
                "SELECT fid, exit_lane_fid, entry_lane_fid, intersection_fid FROM lane_connectors"
            )
        }
        centerlines: dict[tuple[str, int], list[Point]] = {}
        for blob, lane_fid, connector_fid in gpkg.execute(
            "SELECT geom, lane_fid, lane_connector_fid FROM baseline_paths"
        ):
            line = to_utm(blob)
            if len(line) >= 2 and near(line):
                key = ("lane", lane_fid) if lane_fid is not None else ("connector", connector_fid)
                centerlines[key] = line
        areas: dict[tuple[str, int], float] = {}
        for blob, lane_fid in gpkg.execute("SELECT geom, lane_fid FROM lanes_polygons"):
            if ("lane", lane_fid) in centerlines:
                areas[("lane", lane_fid)] = _area(to_utm(blob))
        for blob, connector_fid in gpkg.execute(
            "SELECT geom, lane_connector_fid FROM gen_lane_connectors_scaled_width_polygons"
        ):
            if ("connector", connector_fid) in centerlines:
                areas[("connector", connector_fid)] = _area(to_utm(blob))

    def width(key: tuple[str, int]) -> float:
        length = _length(centerlines[key])
        if key not in areas or length < 1.0:
            return DEFAULT_WIDTH_M
        # đoạn rất ngắn hay polygon lạ cho bề rộng vô lý: giữ trong khoảng làn thật
        return round(min(max(areas[key] / length, 2.5), 6.0), 3)

    lanes, connectors = [], []
    for key, line in centerlines.items():
        kind, fid = key
        points = [[round(x, 3), round(y, 3)] for x, y in line]
        if kind == "lane":
            group = group_of.get(fid)
            lanes.append(
                {
                    "id": str(fid),
                    "group": None if group is None else str(group),
                    "centerline": points,
                    "width": width(key),
                }
            )
        elif fid in links:
            exit_lane, entry_lane, intersection = links[fid]
            connectors.append(
                {
                    "id": str(fid),
                    "from_lane": str(exit_lane),
                    "to_lane": str(entry_lane),
                    "intersection": None if intersection is None else str(intersection),
                    "centerline": points,
                    "width": width(key),
                }
            )
    return RoadMap.model_validate(
        {
            "schema_version": SCHEMA_VERSIONS["map"],
            "source": "nuplan",
            "map_version": f"{map_version}/{map_path.parent.name}",
            "frame": "ego_pose",
            "lanes": lanes,
            "connectors": connectors,
        }
    )


def _ego_positions(scene_dir: Path) -> list[list[float]]:
    """Vị trí xe (cột dời của ``ego_pose/<khung>.txt``) của mọi khung trong cảnh."""
    positions = []
    for path in sorted((scene_dir / "ego_pose").glob("*.txt")):
        values = [float(v) for v in path.read_text(encoding="utf-8").split()]
        if len(values) == 16:
            positions.append([values[3], values[7], values[11]])
    return positions


def write_scene_map(scene_dir: Path, raw_dir: Path, radius: float = SCENE_RADIUS_M) -> dict:
    """Ghi ``map/lanes.json`` cho cảnh nuPlan đã ingest.

    Args:
        scene_dir: Thư mục ``data/<scene_id>/`` (cần ``manifest.yaml`` và ``ego_pose/``).
        raw_dir: Thư mục nuPlan gốc (có file log ``.db`` và ``maps/``).
        radius: Bán kính giữ làn quanh quỹ đạo của cảnh (m).

    Returns:
        ``{"path", "map_version", "lanes", "connectors"}``.

    Raises:
        ValueError: Cảnh không phải nuPlan hoặc không có ``ego_pose``.
        MapNotFoundError: Thiếu file log hoặc bản đồ.
    """
    manifest = files.load(scene_dir / "manifest.yaml", Manifest)
    if manifest.source.dataset != "nuplan":
        raise ValueError(f"cảnh {manifest.scene_id} không phải nuPlan ({manifest.source.dataset})")
    positions = _ego_positions(scene_dir)
    if not positions:
        raise ValueError(f"cảnh {manifest.scene_id} không có ego_pose/")
    db_path = find_log_db(raw_dir, manifest.source.sequence_id)
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as log_db:
        map_version = log_db.execute("SELECT map_version FROM log").fetchone()[0]
    road_map = read_lanes(db_path, find_map_file(raw_dir, map_version), positions, radius)
    out = scene_dir / SCENE_MAP_FILE
    out.parent.mkdir(exist_ok=True)
    files.dump(road_map, out)
    return {
        "path": str(out),
        "map_version": road_map.map_version,
        "lanes": len(road_map.lanes),
        "connectors": len(road_map.connectors),
    }


def scene_map_optional(scene_dir: Path, raw_dir: Path) -> Optional[dict]:
    """Như ``write_scene_map`` nhưng trả ``None`` khi thiếu bản đồ (ingest không dừng vì thiếu)."""
    try:
        return write_scene_map(scene_dir, raw_dir)
    except MapNotFoundError:
        return None
