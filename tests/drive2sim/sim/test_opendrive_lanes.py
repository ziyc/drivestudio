"""Kiểm tra dựng ``map.xodr`` nhiều làn từ bản đồ làn và nối vào ``scene.usdz`` của gói."""

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from drive2sim.sim import carla_package  # noqa: E402
from drive2sim.sim.opendrive_lanes import resample, road_map_opendrive  # noqa: E402


def road_map() -> dict:
    """Nhóm ``A`` hai làn song song (cách 3,6 m) dài 40 m, đoạn nối sang làn ``3`` ở nhóm ``B``."""
    return {
        "schema_version": "d2s-map/0.1",
        "source": "nuplan",
        "frame": "world",
        "lanes": [
            # làn phải khai báo trước: thứ tự trái → phải phải tự suy từ hình học
            {"id": "2", "group": "A", "centerline": [[0, -3.6], [40, -3.6]], "width": 3.6},
            {"id": "1", "group": "A", "centerline": [[0, 0], [40, 0]], "width": 3.6},
            {"id": "3", "group": "B", "centerline": [[60, 0], [100, 0]], "width": 3.4},
        ],
        "connectors": [
            {
                "id": "9",
                "from_lane": "1",
                "to_lane": "3",
                "intersection": "x",
                "centerline": [[40, 0], [60, 0]],
                "width": 3.5,
            },
            {
                "id": "8",
                "from_lane": "1",
                "to_lane": "gone",
                "centerline": [[40, 0], [45, 9]],
                "width": 3.5,
            },
        ],
    }


GROUND = np.array([[x, 0.0, 0.3] for x in range(0, 101, 5)], dtype=float)


def test_resample_spacing_and_short_lines() -> None:
    out = resample(np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0]]), step=2.0)
    assert len(out) == 6 and np.allclose(np.diff(out[:, 0]), 2.0)
    assert resample(np.array([[0.0, 0.0], [0.01, 0.0]])).shape == (0, 2)


def test_group_becomes_one_road_with_ordered_lanes_and_measured_widths() -> None:
    xodr, stats = road_map_opendrive(road_map(), GROUND, "demo")
    root = ET.fromstring(xodr)
    roads = {road.get("name"): road for road in root.iter("road")}
    group = roads["group_A"]
    right = group.find("lanes/laneSection/right")
    assert [lane.get("id") for lane in right] == ["-1", "-2"]
    widths = [float(w.get("a")) for w in right[0].findall("width")]
    assert widths == pytest.approx([3.6] * len(widths), abs=1e-3)
    # đường tham chiếu là tâm làn trái (id 1, y = 0); làn -1 dời sang trái nửa bề rộng
    assert float(group.find("planView/geometry").get("y")) == pytest.approx(0.0, abs=1e-6)
    assert float(group.find("lanes/laneOffset").get("a")) == pytest.approx(1.8, abs=1e-3)
    assert right[0].find("roadMark").get("type") == "broken"
    assert right[1].find("roadMark").get("type") == "solid"
    for road in roads.values():  # thiếu roadMark ở làn giữa thì CARLA 1.0 treo
        assert road.find("lanes/laneSection/center/lane/roadMark") is not None
    elevation = group.find("elevationProfile/elevation")
    assert float(elevation.get("a")) == pytest.approx(0.3)
    assert stats["multi_lane_roads"] == 1 and stats["lanes"] == 3


def test_connectors_sit_in_junction_and_link_lanes() -> None:
    xodr, stats = road_map_opendrive(road_map(), GROUND, "demo")
    root = ET.fromstring(xodr)
    roads = {road.get("name"): road for road in root.iter("road")}
    group_a, group_b = roads["group_A"], roads["group_B"]
    connector = roads["connector_9"]
    junction = connector.get("junction")
    assert junction != "-1" and roads["connector_8"].get("junction") == junction
    assert connector.find("link/predecessor").get("elementId") == group_a.get("id")
    assert connector.find("link/successor").get("elementId") == group_b.get("id")
    assert group_a.find("link/successor").get("elementId") == junction
    assert group_b.find("link/predecessor").get("elementId") == junction
    lane_link = connector.find("lanes/laneSection/right/lane/link")
    assert lane_link.find("predecessor").get("id") == "-1"  # làn "1" là làn -1 của nhóm A
    assert lane_link.find("successor").get("id") == "-1"
    assert roads["connector_8"].find("link/successor") is None  # làn "gone" bị cắt
    connections = root.findall(f"junction[@id='{junction}']/connection")
    assert {c.get("connectingRoad") for c in connections} == {
        connector.get("id"),
        roads["connector_8"].get("id"),
    }
    assert stats["junctions"] == 1


def test_empty_map_raises() -> None:
    with pytest.raises(ValueError):
        road_map_opendrive({"lanes": [], "connectors": []}, GROUND, "demo")


def test_package_with_map_lanes_builds_lane_network(tmp_path: Path) -> None:
    from tests.drive2sim.sim.test_carla_package import write_package

    package = write_package(tmp_path)
    (package / carla_package.MAP_FILE).write_text(json.dumps(road_map()))
    stats = carla_package.write_package_usdz(package, tmp_path / "scene.usdz", "s")
    assert stats["map"] == "lanes" and stats["multi_lane_roads"] == 1
    with zipfile.ZipFile(tmp_path / "scene.usdz") as archive:
        assert "group_A" in archive.read("map.xodr").decode()
