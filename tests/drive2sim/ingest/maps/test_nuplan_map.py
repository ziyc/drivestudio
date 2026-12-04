"""Kiểm tra đọc làn nuPlan từ file log và ``map.gpkg`` dựng nhỏ bằng sqlite3."""

import sqlite3
import struct
from pathlib import Path

import pytest

from drive2sim.ingest.maps import nuplan

EPSG = 32611
ORIGIN = (664000.0, 3996000.0)


def _blob(code: int, body: bytes) -> bytes:
    return b"GP\0\x01" + struct.pack("<i", EPSG) + b"\x01" + struct.pack("<I", code) + body


def _line(points: list[tuple[float, float]]) -> bytes:
    body = struct.pack("<I", len(points)) + b"".join(struct.pack("<dd", *p) for p in points)
    return _blob(2, body)


def _rectangle(x0: float, x1: float, y0: float, y1: float) -> bytes:
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    body = struct.pack("<II", 1, len(ring)) + b"".join(struct.pack("<dd", *p) for p in ring)
    return _blob(3, body)


def write_raw(root: Path) -> Path:
    """Thư mục nuPlan gốc nhỏ: log ``demo`` ở Las Vegas, bản đồ có 3 làn và 1 đoạn nối.

    Làn 1 và 2 cùng nhóm 10 (song song, cách 3,5 m), làn 3 nối sau làn 1 qua đoạn nối 50 trong
    ngã tư 7; làn 4 nằm xa 1 km. Hình học ở UTM (``srs_id`` 32611) để không phải chiếu.
    """
    x, y = ORIGIN
    split = root / "nuplan-v1.1" / "splits" / "mini"
    split.mkdir(parents=True)
    with sqlite3.connect(split / "demo.db") as log_db:
        log_db.execute("CREATE TABLE log (map_version TEXT)")
        log_db.execute("INSERT INTO log VALUES ('us-nv-las-vegas-strip')")
        log_db.execute("CREATE TABLE ego_pose (x REAL, y REAL, epsg INTEGER)")
        log_db.execute("INSERT INTO ego_pose VALUES (?, ?, ?)", (x, y, EPSG))
    gpkg_dir = root / "maps" / "us-nv-las-vegas-strip" / "9.15.1915"
    gpkg_dir.mkdir(parents=True)
    with sqlite3.connect(gpkg_dir / "map.gpkg") as gpkg:
        gpkg.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, srs_id INTEGER)")
        gpkg.execute("INSERT INTO gpkg_geometry_columns VALUES ('baseline_paths', ?)", (EPSG,))
        gpkg.execute("CREATE TABLE lanes_polygons (geom BLOB, lane_fid INT, lane_group_fid INT)")
        gpkg.execute(
            "CREATE TABLE baseline_paths (geom BLOB, lane_fid INT, lane_connector_fid INT)"
        )
        gpkg.execute(
            "CREATE TABLE lane_connectors (fid INT, exit_lane_fid INT, entry_lane_fid INT, "
            "intersection_fid INT)"
        )
        gpkg.execute(
            "CREATE TABLE gen_lane_connectors_scaled_width_polygons "
            "(geom BLOB, lane_connector_fid INT)"
        )
        lanes = {
            1: (10, y, (x, x + 20)),
            2: (10, y - 3.5, (x, x + 20)),
            3: (11, y, (x + 30, x + 50)),
            4: (12, y + 1000, (x, x + 20)),
        }
        for fid, (group, center_y, (x0, x1)) in lanes.items():
            gpkg.execute(
                "INSERT INTO lanes_polygons VALUES (?, ?, ?)",
                (_rectangle(x0, x1, center_y - 1.75, center_y + 1.75), fid, group),
            )
            gpkg.execute(
                "INSERT INTO baseline_paths VALUES (?, ?, NULL)",
                (_line([(x0, center_y), (x1, center_y)]), fid),
            )
        gpkg.execute(
            "INSERT INTO baseline_paths VALUES (?, NULL, 50)",
            (_line([(x + 20, y), (x + 30, y)]),),
        )
        gpkg.execute("INSERT INTO lane_connectors VALUES (50, 1, 3, 7)")
        gpkg.execute(
            "INSERT INTO gen_lane_connectors_scaled_width_polygons VALUES (?, 50)",
            (_rectangle(x + 20, x + 30, y - 1.5, y + 1.5),),
        )
    return root


def test_read_lanes_keeps_nearby_lanes_with_groups_links_and_polygon_widths(
    tmp_path: Path,
) -> None:
    raw = write_raw(tmp_path)
    db = nuplan.find_log_db(raw, "demo")
    gpkg = nuplan.find_map_file(raw, "us-nv-las-vegas-strip")
    road_map = nuplan.read_lanes(db, gpkg, [[ORIGIN[0] + 5, ORIGIN[1], 0.0]], radius=100.0)
    assert road_map.frame == "ego_pose"
    assert road_map.map_version == "us-nv-las-vegas-strip/9.15.1915"
    lanes = {lane.id: lane for lane in road_map.lanes}
    assert set(lanes) == {"1", "2", "3"}  # làn 4 cách 1 km bị bỏ
    assert lanes["1"].group == lanes["2"].group == "10"
    assert lanes["1"].width == pytest.approx(3.5, abs=1e-3)
    assert lanes["1"].centerline[0] == pytest.approx([ORIGIN[0], ORIGIN[1]])
    (connector,) = road_map.connectors
    assert (connector.from_lane, connector.to_lane, connector.intersection) == ("1", "3", "7")
    assert connector.width == pytest.approx(3.0, abs=1e-3)


def test_find_files_report_missing_log_and_map(tmp_path: Path) -> None:
    with pytest.raises(nuplan.MapNotFoundError, match="nope.db"):
        nuplan.find_log_db(tmp_path, "nope")
    with pytest.raises(nuplan.MapNotFoundError, match="map.gpkg"):
        nuplan.find_map_file(tmp_path, "sg-one-north")
