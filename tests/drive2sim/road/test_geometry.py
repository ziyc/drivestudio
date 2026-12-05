"""Kiểm tra đất LiDAR, chiều làn và hình học OpenDRIVE bằng dữ liệu tổng hợp."""

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from drive2sim.core.schema import RoadFile, RoadLane, RoadProvenance, RoadStation  # noqa: E402
from drive2sim.road.lidar_traj import LaneSample, ground_points, lane_layout  # noqa: E402
from drive2sim.road.xodr import build_xodr, validate_xodr  # noqa: E402


def test_ground_rejects_elevated_objects() -> None:
    x, y = np.meshgrid(np.linspace(-10, 10, 50), np.linspace(-8, 8, 40))
    ground = np.column_stack([x.ravel(), y.ravel(), (0.02 * x - 1.6).ravel()])
    objects = ground.copy()
    objects[:, 2] += 1.5
    result = ground_points(np.concatenate([ground, objects]), -1.6, 30, 0.15)
    assert len(result) > 1500
    assert np.max(np.abs(result[:, 2] - 0.02 * result[:, 0] + 1.6)) < 1e-8


def test_no_opposite_lane_is_invented_by_default() -> None:
    layout = lane_layout(LaneSample(np.zeros(0), np.zeros(0, dtype=bool)), 40, 3.5)
    assert len(layout.lanes) == 1
    assert layout.lanes[0][2:4] == ("forward", "observed")
    assert layout.width_source == "default"


def test_opposing_tracks_infer_width_and_direction() -> None:
    samples = LaneSample(np.array([3.7, 3.8, 3.9, 3.8]), np.zeros(4, dtype=bool))
    layout = lane_layout(samples, 40, 3.5)
    assert layout.width == 3.8
    assert layout.width_source == "data"
    assert [(lane[0], lane[2]) for lane in layout.lanes] == [(-1, "forward"), (1, "backward")]


def test_curved_opendrive_is_continuous_and_has_no_invented_markings() -> None:
    road = RoadFile(
        schema_version="d2s-road/0.1",
        scene_id="custom_test",
        reference_line=[
            RoadStation(s=0, x=0, y=0, z=0, heading=0),
            RoadStation(s=10, x=10, y=1, z=0.1, heading=0.2),
            RoadStation(s=20, x=20, y=4, z=0.2, heading=0.4),
        ],
        lanes=[RoadLane(id=-1, offset=0, width=3.5)],
        provenance=RoadProvenance(backend="lidar_traj", version="0.1.0"),
    )
    text = build_xodr(road)
    assert validate_xodr(text).valid
    assert 'type="broken"' not in text
    assert 'type="solid"' not in text
    assert "paramPoly3" in text


def test_carla_usdz_uses_explicit_road_and_records_provenance(tmp_path: Path) -> None:
    import json
    import zipfile

    from drive2sim.sim.carla_scene import write_usdz

    road = RoadFile(
        schema_version="d2s-road/0.1",
        scene_id="custom_test",
        reference_line=[
            RoadStation(s=0, x=0, y=0, z=0, heading=0),
            RoadStation(s=10, x=10, y=0, z=0, heading=0),
        ],
        lanes=[RoadLane(id=-1, offset=0, width=3.2)],
        provenance=RoadProvenance(backend="lidar_traj", version="0.1.0"),
    )
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, 0, 3] = 10
    output = tmp_path / "scene.usdz"
    write_usdz(output, "custom_test", poses, [0, 100000], {}, 0, road_file=road)
    with zipfile.ZipFile(output) as archive:
        assert archive.read("map.xodr").decode() == build_xodr(road)
        assert "road.json" in archive.namelist()
        info = json.loads(archive.read("data_info.json"))
        assert info["road_source"]["backend"] == "lidar_traj"


def test_noisy_opposite_track_cannot_remove_ego_lane() -> None:
    samples = LaneSample(np.full(100, 0.5), np.zeros(100, dtype=bool))
    layout = lane_layout(samples, 2, 3.5)
    assert layout.lanes[0][2] == "forward"
