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


@pytest.mark.parametrize("uses_hd_map", [False, True])
def test_carla_usdz_uses_explicit_road_and_records_provenance(
    tmp_path: Path, uses_hd_map: bool
) -> None:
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
    hd_map = None
    if uses_hd_map:
        hd_map = {
            "lanes": [{"id": "1", "group": "A", "centerline": [[0, 0], [10, 0]], "width": 3.6}],
            "connectors": [],
        }
    write_usdz(output, "custom_test", poses, [0, 100000], {}, 0, road_file=road, road_map=hd_map)
    with zipfile.ZipFile(output) as archive:
        info = json.loads(archive.read("data_info.json"))
        if uses_hd_map:
            assert "group_A" in archive.read("map.xodr").decode()
            assert "road.json" not in archive.namelist()
            assert info["road_source"]["backend"] == "dataset_hd_map"
        else:
            assert archive.read("map.xodr").decode() == build_xodr(road)
            assert "road.json" in archive.namelist()
            assert info["road_source"]["backend"] == "lidar_traj"


def test_noisy_opposite_track_cannot_remove_ego_lane() -> None:
    samples = LaneSample(np.full(100, 0.5), np.zeros(100, dtype=bool))
    layout = lane_layout(samples, 2, 3.5)
    assert layout.lanes[0][2] == "forward"


def test_run_road_alignment_rejects_wrong_camera_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from drive2sim.core import files, sensors
    from drive2sim.engine.cache import CacheStore
    from drive2sim.engine.workdir import Workdir
    from drive2sim.road.store import road_for_run

    key = "custom_test/prep.road@0.1.0-1234abcd"
    road = RoadFile(
        schema_version="d2s-road/0.1",
        scene_id="custom_test",
        reference_line=[
            RoadStation(s=0, x=0, y=0, z=0, heading=0),
            RoadStation(s=10, x=10, y=0, z=0, heading=0),
        ],
        lanes=[RoadLane(id=-1, width=3.5, offset=0)],
        provenance=RoadProvenance(backend="lidar_traj", version="0.1.0"),
    )

    def load(path: Path, model: type) -> object:
        if model.__name__ == "RunRecord":
            return SimpleNamespace(scene_id="custom_test", split_id="all")
        if model.__name__ == "ArtifactRecord":
            return SimpleNamespace(artifact_type="road", cache_key=key)
        assert model is RoadFile
        return road

    class Reader:
        def __init__(self, *args: object) -> None:
            pass

        def read_camera(self, frame: int, name: str) -> object:
            pose = np.eye(4)
            pose[0, 3] = frame
            return SimpleNamespace(T_cam_world=pose)

    monkeypatch.setattr(files, "load", load)
    monkeypatch.setattr(CacheStore, "lookup", lambda self, k: tmp_path)
    monkeypatch.setattr(
        Workdir, "load_split", lambda *args: SimpleNamespace(cameras=["front"], frame_range=(0, 2))
    )
    monkeypatch.setattr(
        Workdir, "load_scene", lambda *args: SimpleNamespace(root=tmp_path, manifest=None)
    )
    monkeypatch.setattr(sensors, "CanonicalSensorReader", Reader)
    poses = np.array([Reader().read_camera(frame, "front").T_cam_world for frame in range(3)])
    poses[:, 1, 3] += 5
    aligned = road_for_run(tmp_path, tmp_path, key, {"front": poses})
    assert aligned.reference_line[0].y == pytest.approx(5)
    assert aligned.provenance.params["source_cache_key"] == key
    poses[-1, 0, 3] += 1
    with pytest.raises(ValueError, match="căn cứng"):
        road_for_run(tmp_path, tmp_path, key, {"front": poses})
