"""Kiểm tra đưa bản đồ làn của cảnh vào gói: đổi sang hệ world của run, cắt quanh quỹ đạo."""

import json
import math
from pathlib import Path

import pytest

from drive2sim.core.schema import SCHEMA_VERSIONS, RoadMap
from drive2sim.sim import road_map as rm


def scene_map(lanes: list[dict]) -> RoadMap:
    return RoadMap.model_validate(
        {
            "schema_version": SCHEMA_VERSIONS["map"],
            "source": "nuplan",
            "frame": "ego_pose",
            "lanes": lanes,
        }
    )


def lane(lane_id: str, points: list[list[float]]) -> dict:
    return {"id": lane_id, "group": "g", "centerline": points, "width": 3.5}


def pose(x: float, y: float, yaw: float, z: float = 600.0) -> list[list[float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def test_to_run_world_puts_first_ego_at_origin_facing_x() -> None:
    first = pose(1000.0, 2000.0, math.pi / 2)  # xe hướng lên +y của UTM
    road_map = scene_map([lane("1", [[1000.0, 2000.0], [1000.0, 2010.0]])])
    world = rm.to_run_world(road_map, first)
    assert world.frame == "world"
    assert world.lanes[0].centerline[0] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert world.lanes[0].centerline[1] == pytest.approx([10.0, 0.0], abs=1e-9)
    with pytest.raises(ValueError):
        rm.to_run_world(world, first)


def test_crop_near_keeps_lanes_close_to_trajectory() -> None:
    road_map = scene_map(
        [lane("near", [[0.0, 5.0], [10.0, 5.0]]), lane("far", [[0.0, 500.0], [10.0, 500.0]])]
    )
    cropped = rm.crop_near(road_map, [[0.0, 0.0], [1.0, 0.0]], radius=50.0)
    assert [item.id for item in cropped.lanes] == ["near"]


def write_scene(root: Path, dataset_map: bool = True) -> Path:
    scene = root / "scene"
    (scene / "ego_pose").mkdir(parents=True)
    for frame, x in enumerate([1000.0, 1002.0]):
        values = [v for row in pose(x, 2000.0, 0.0) for v in row]
        (scene / "ego_pose" / f"{frame:03d}.txt").write_text(" ".join(map(str, values)))
    if dataset_map:
        (scene / "map").mkdir()
        data = scene_map([lane("1", [[1000.0, 2000.0], [1050.0, 2000.0]])]).model_dump()
        (scene / "map" / "lanes.json").write_text(json.dumps(data))
    return scene


def test_package_road_map_uses_run_start_frame_and_only_known_datasets(tmp_path: Path) -> None:
    scene = write_scene(tmp_path)
    packaged = rm.package_road_map(scene, "nuplan", 1, [[0.0, 0.0]], radius=50.0)
    assert packaged is not None and packaged.frame == "world"
    # gốc là xe ở khung 1 (x = 1002), nên đầu làn ở x = -2
    assert packaged.lanes[0].centerline[0] == pytest.approx([-2.0, 0.0], abs=1e-9)
    assert rm.package_road_map(scene, "waymo", 1, [[0.0, 0.0]]) is None
    assert rm.package_road_map(scene, "nuplan", 9, [[0.0, 0.0]]) is None  # thiếu ego_pose/009
    assert rm.package_road_map(scene, "nuplan", 0, [[5000.0, 0.0]]) is None  # không làn nào gần
    assert rm.package_road_map(write_scene(tmp_path / "b", False), "nuplan", 0, [[0, 0]]) is None
