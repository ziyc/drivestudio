"""Kiểm tra stage ``export.preview`` ghi ``map_lanes.json`` vào gói khi cảnh có HD map."""

import json
from pathlib import Path

from drive2sim.core import files
from drive2sim.core.schema import SCHEMA_VERSIONS, RoadMap
from drive2sim.stages.export.preview import add_road_map


def setup(tmp_path: Path, start: int) -> tuple[Path, Path, Path]:
    scene, model, package = tmp_path / "scene", tmp_path / "train", tmp_path / "pkg"
    for folder in (scene / "ego_pose", scene / "map", model, package):
        folder.mkdir(parents=True)
    for frame in range(3):
        pose = [1, 0, 0, 100.0 + frame, 0, 1, 0, 50.0, 0, 0, 1, 0, 0, 0, 0, 1]
        (scene / "ego_pose" / f"{frame:03d}.txt").write_text(" ".join(map(str, pose)))
    lanes = {
        "schema_version": SCHEMA_VERSIONS["map"],
        "source": "nuplan",
        "frame": "ego_pose",
        "lanes": [{"id": "1", "centerline": [[100.0, 50.0], [140.0, 50.0]], "width": 3.5}],
    }
    (scene / "map" / "lanes.json").write_text(json.dumps(lanes))
    (model / "config.yaml").write_text(f"data:\n  start_timestep: {start}\n")
    camera_pose = [1, 0, 0, 0.0, 0, 1, 0, 0.0, 0, 0, 1, 1.5, 0, 0, 0, 1]
    cameras = {"cameras": [{"name": "front", "c2w": [camera_pose], "K": []}]}
    (package / "cameras.json").write_text(json.dumps(cameras))
    return scene, model, package


def test_add_road_map_writes_world_frame_map(tmp_path: Path) -> None:
    scene, model, package = setup(tmp_path, start=2)
    assert add_road_map(package, model, scene, "nuplan", 50.0) == {"lanes": 1, "connectors": 0}
    road_map = files.load(package / "map_lanes.json", RoadMap)
    assert road_map.frame == "world"
    assert road_map.lanes[0].centerline[0] == [-2.0, 0.0]  # gốc: xe ở khung 2 (x = 102)


def test_add_road_map_skips_scenes_without_map(tmp_path: Path) -> None:
    scene, model, package = setup(tmp_path, start=0)
    (scene / "map" / "lanes.json").unlink()
    assert add_road_map(package, model, scene, "nuplan", 50.0) is None
    assert not (package / "map_lanes.json").exists()
