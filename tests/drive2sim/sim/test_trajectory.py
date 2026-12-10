"""Kiểm tra ``drive2sim/sim/trajectory.py``: ``offset_pose``, ``build`` và khứ hồi file."""

import math

import pytest


def test_offset_pose_shift_and_yaw_pitch() -> None:
    np = pytest.importorskip("numpy")
    from drive2sim.sim.trajectory import Offset, offset_pose

    # Camera gốc tại (10, 20, 30), quay 90 độ quanh z so với world để kiểm chứng cục bộ thật
    base = np.eye(4, dtype=np.float64)
    base[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    base[:3, 3] = [10.0, 20.0, 30.0]

    # Dời 1 m sang phải (+x của camera) và 2 m lên trên (-y của camera)
    shifted = offset_pose(base, Offset(shift_right_m=1.0, shift_up_m=2.0))
    expected_t = base[:3, 3] + 1.0 * base[:3, 0] - 2.0 * base[:3, 1]
    assert np.allclose(shifted[:3, 3], expected_t, atol=1e-12)
    assert np.allclose(shifted[:3, :3], base[:3, :3], atol=1e-12)

    # Yaw +90 độ (quay trái quanh -y): trục nhìn (+z mới) trùng -x cũ của camera
    yawed = offset_pose(np.eye(4), Offset(yaw_deg=90.0))
    assert np.allclose(yawed[:3, 2], [-1.0, 0.0, 0.0], atol=1e-12)

    # Pitch +90 độ (ngẩng lên quanh +x): trục nhìn (+z mới) trùng -y cũ của camera
    pitched = offset_pose(np.eye(4), Offset(pitch_deg=90.0))
    assert np.allclose(pitched[:3, 2], [0.0, -1.0, 0.0], atol=1e-12)


def test_build_and_file_roundtrip_real_and_synthetic() -> None:
    np = pytest.importorskip("numpy")
    from drive2sim.sim.trajectory import Offset, build, from_file, to_file

    c2w_list = []
    for i in range(4):
        m = np.eye(4, dtype=np.float64)
        m[:3, 3] = [0.0, 0.0, float(i)]
        c2w_list.append(m.reshape(-1).tolist())
    cameras_json = {
        "cameras": [{"name": "CAM_FRONT", "width": 800, "height": 450, "c2w": c2w_list}]
    }

    poses = build(
        cameras_json,
        "CAM_FRONT",
        frames=range(1, 3),
        offset=Offset(shift_right_m=1.5, yaw_deg=15.0),
    )
    assert [f for f, _ in poses] == [1, 2]
    assert poses[0][1][0, 3] == pytest.approx(1.5)
    assert poses[1][1][2, 3] == pytest.approx(2.0)

    # Khứ hồi với mốc thời gian thật
    timeline = [1000, 2000, 3000, 4000]
    cam_info = {
        "source_camera_id": "CAM_FRONT",
        "model": "opencv_pinhole",
        "width": 800,
        "height": 450,
    }
    doc = to_file(poses, cam_info, fps=10.0, frame="drivestudio_world", timeline_us=timeline)
    assert [p["timestamp_us"] for p in doc["poses"]] == [2000, 3000]
    cam_out, fps_out, poses_out = from_file(doc, expected_frame="drivestudio_world")
    assert cam_out == cam_info
    assert fps_out == pytest.approx(10.0)
    assert [f for f, _ in poses_out] == [1, 2]
    for (_, expected_m), (_, loaded_m) in zip(poses, poses_out):
        assert np.allclose(loaded_m, expected_m, atol=1e-10)

    # Mốc giả -> không ghi trường timestamp_us
    doc_syn = to_file(poses, cam_info, fps=10.0, frame="drivestudio_world", timeline_us=None)
    assert all("timestamp_us" not in p for p in doc_syn["poses"])
    _, _, poses_syn = from_file(doc_syn, expected_frame="drivestudio_world")
    assert len(poses_syn) == 2

    # Sai hệ toạ độ -> báo lỗi
    with pytest.raises(ValueError, match="không khớp"):
        from_file(doc, expected_frame="ncore_world")

    # Kiểm tra độ dài góc quay trên pose đã đọc lại
    angle = math.degrees(math.acos(np.clip(poses_out[0][1][2, 2], -1.0, 1.0)))
    assert angle == pytest.approx(15.0, abs=1e-6)


def _straight_source(count: int = 30) -> list:
    np = pytest.importorskip("numpy")
    poses = []
    for i in range(count):
        pose = np.eye(4)
        pose[:3, 0], pose[:3, 1], pose[:3, 2] = [0, -1, 0], [0, 0, -1], [1, 0, 0]
        pose[:3, 3] = [float(i), 0.0, 2.0]
        poses.append((i, pose))
    return poses


def test_chase_trajectory_without_offset_equals_chase_poses() -> None:
    np = pytest.importorskip("numpy")
    from drive2sim.sim import chase
    from drive2sim.sim.trajectory import chase_trajectory

    source, up, ground = _straight_source(), np.array([0.0, 0.0, 1.0]), np.zeros(30)
    expected = chase.chase_poses(source, ground, up, 10.0)
    got = chase_trajectory(source, ground, up, 10.0)
    assert [f for f, _ in got] == [f for f, _ in expected]
    assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(got, expected))


def test_chase_trajectory_applies_rig_and_camera_offset() -> None:
    np = pytest.importorskip("numpy")
    from drive2sim.sim import chase
    from drive2sim.sim.trajectory import Offset, chase_trajectory

    source, up, ground = _straight_source(), np.array([0.0, 0.0, 1.0]), np.zeros(30)
    rig = chase.ChaseRig(distance_m=12.0, elevation_deg=24.0)  # rig chưa thấy (notebook 19)
    base = chase.chase_poses(source, ground, up, 10.0, rig=rig)
    got = chase_trajectory(source, ground, up, 10.0, rig=rig, offset=Offset(shift_right_m=1.5))
    for (_, a), (_, b) in zip(base, got):
        assert np.allclose(b[:3, 3], a[:3, 3] + 1.5 * a[:3, 0], atol=1e-9)
        assert np.allclose(b[:3, :3], a[:3, :3])
