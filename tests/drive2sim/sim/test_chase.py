"""Kiểm tra ``drive2sim.sim.chase``: trục lên, độ cao mặt đường, pose chase camera, FOV."""

import math

import pytest

np = pytest.importorskip("numpy")

from drive2sim.sim import chase  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])


def _front_pose(x: float, height: float = 2.0) -> np.ndarray:
    """Camera trước nhìn theo +x của world (Waymo: trục lên +z), đặt ở (x, 0, height)."""
    pose = np.eye(4)
    pose[:3, 0] = [0.0, -1.0, 0.0]  # x camera: sang phải = -y world
    pose[:3, 1] = [0.0, 0.0, -1.0]  # y camera: xuống
    pose[:3, 2] = [1.0, 0.0, 0.0]  # z camera: nhìn tới
    pose[:3, 3] = [x, 0.0, height]
    return pose


def test_up_axis_follows_camera_minus_y() -> None:
    cams = {"cameras": [{"c2w": [_front_pose(0).tolist(), _front_pose(1).tolist()]}]}
    assert np.allclose(chase.up_axis(cams), [0, 0, 1])
    with pytest.raises(ValueError):
        chase.up_axis({"cameras": []})


def test_ground_points_and_road_heights_recover_a_flat_road() -> None:
    pose = _front_pose(0.0, height=2.0)
    width, height = 64, 48
    K = np.array([[40.0, 0, 32], [0, 40.0, 24], [0, 0, 1]])
    ys, _ = np.mgrid[0:height, 0:width]
    # Mặt đường z = 0: tia qua hàng v cắt mặt đường ở độ sâu z_cam = 2 / ((v + 0.5 - cy) / fy).
    below = (ys + 0.5 - 24) / 40.0
    depth = np.where(below > 0, 2.0 / np.maximum(below, 1e-6), np.inf).astype(np.float32)
    points = chase.ground_points(depth, K, pose)
    assert len(points) > 50
    assert np.allclose(points[:, 2], 0.0, atol=1e-6)

    positions = np.stack([_front_pose(x)[:3, 3] for x in range(10)])
    heights, assumed = chase.road_heights(positions, {0: points, 9: points + [9, 0, 0]}, UP)
    assert not assumed
    assert np.allclose(heights, 0.0, atol=1e-6)


def test_road_heights_falls_back_to_camera_height_without_samples() -> None:
    positions = np.stack([_front_pose(x, height=2.5)[:3, 3] for x in range(3)])
    heights, assumed = chase.road_heights(positions, {}, UP, fallback_camera_height_m=1.6)
    assert assumed
    assert np.allclose(heights, 0.9)


def test_chase_pose_sits_behind_and_above_the_car_looking_down() -> None:
    source = [(i, _front_pose(float(i))) for i in range(30)]  # 1 m mỗi khung ở 10 Hz: 10 m/s
    poses = chase.chase_poses(source, np.zeros(30), UP, hz=10.0)
    assert [frame for frame, _ in poses] == list(range(30))
    rig = chase.ChaseRig()
    frame, pose = poses[15]
    camera = pose[:3, 3]
    pivot = np.array([15.0 - rig.pivot_back_m, 0.0, rig.pivot_up_m])
    distance = rig.distance_m * (1 + rig.speed_gain * 10.0)
    elevation = math.radians(rig.elevation_deg)
    assert camera[0] == pytest.approx(pivot[0] - distance * math.cos(elevation), abs=1e-6)
    assert camera[2] == pytest.approx(pivot[2] + distance * math.sin(elevation), abs=1e-6)
    assert camera[1] == pytest.approx(0.0, abs=1e-9)
    look = pose[:3, 2]
    pitch = math.degrees(math.asin(look @ UP))
    assert pitch == pytest.approx(-(rig.elevation_deg - rig.tilt_up_deg), abs=1e-6)
    # Trục OpenCV: x camera nằm ngang, y camera hướng xuống.
    assert abs(pose[:3, 0] @ UP) < 1e-9
    assert pose[:3, 1] @ UP < 0


def test_chase_poses_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        chase.chase_poses([], np.zeros(0), UP, hz=10.0)
    with pytest.raises(ValueError):
        chase.chase_poses([(0, _front_pose(0))], np.zeros(2), UP, hz=10.0)


def test_horizontal_fov_of_a_16_9_image() -> None:
    hfov = chase.horizontal_fov(50.0, 1024, 576)
    expected = 2 * math.degrees(math.atan(math.tan(math.radians(25)) * 1024 / 576))
    assert hfov == pytest.approx(expected)
    assert chase.horizontal_fov(50.0, 100, 100) == pytest.approx(50.0)
