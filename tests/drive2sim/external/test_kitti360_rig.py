"""Kiểm tra hệ rig nằm ngang và world theo trọng lực của converter KITTI-360 → NCore.

- ``level_cam0_to_rig``: rig lấy trục của hệ pose (FLU), gốc ở camera 0; camera chúc xuống 5° so
  với thân xe thì nhìn xuống 5° trong hệ rig, không còn bị coi là nằm ngang.
- ``world_anchor``: chế độ nằm ngang giữ ``+z`` của world KITTI, chỉ xoay theo hướng xe ở khung
  đầu; chế độ cũ trả nguyên pose rig khung đầu.
- ``lidar_to_pose_from_calibration``: đọc ``calib_cam_to_pose.txt`` và ``calib_cam_to_velo.txt``
  như ``drive2sim.ingest.kitti360.T_velo_pose``; thiếu file thì trả ``None``.
"""

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from drive2sim.external.nurec.tools import kitti360_rig as rig  # noqa: E402

# Camera OpenCV (x phải, y xuống, z tới) → FLU (x tới, y trái, z lên), như converter
R_CAM_TO_FLU = np.array(
    [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64
)


def rot_y(deg: float) -> np.ndarray:
    """Xoay quanh trục y của FLU (trục trái): góc dương làm trục x (tới) chúc xuống."""
    a = np.radians(deg)
    m = np.eye(4)
    m[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    return m


def rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    m = np.eye(4)
    m[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    return m


def translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = [x, y, z]
    return m


def test_level_rig_sees_the_camera_pitch() -> None:
    # camera 0 → pose: chúc xuống 5°, đặt cao 1,6 m và lệch tới 0,8 m; Velodyne trùng hệ pose
    cam0_to_pose = translate(0.8, 0.0, 1.6) @ rot_y(5.0) @ R_CAM_TO_FLU
    lidar_to_pose = np.eye(4)
    lidar_to_cam0 = np.linalg.inv(cam0_to_pose) @ lidar_to_pose
    cam0_to_rig = rig.level_cam0_to_rig(lidar_to_cam0, lidar_to_pose)
    assert np.allclose(cam0_to_rig[:3, 3], 0.0)  # gốc rig vẫn ở camera 0
    forward = cam0_to_rig[:3, 2]  # trục z của camera trong hệ rig
    assert np.degrees(np.arcsin(-forward[2])) == pytest.approx(5.0)
    # cách cũ coi camera là nằm ngang
    assert R_CAM_TO_FLU[2, 2] == 0.0


def test_level_rig_rotation_is_exactly_orthonormal() -> None:
    cam0_to_pose = translate(0.8, 0.0, 1.6) @ rot_y(5.0) @ R_CAM_TO_FLU
    cam0_to_pose[:3, :3] *= 1.0 + 1e-6  # calibration làm tròn 7 chữ số
    lidar_to_pose = np.eye(4)
    lidar_to_cam0 = np.linalg.inv(cam0_to_pose) @ lidar_to_pose
    rotation = rig.level_cam0_to_rig(lidar_to_cam0, lidar_to_pose)[:3, :3]
    assert np.abs(rotation.T @ rotation - np.eye(3)).max() < 1e-12
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_level_world_keeps_kitti_up() -> None:
    first = translate(10.0, -4.0, 2.0) @ rot_z(30.0) @ rot_y(4.0)  # rig khung đầu, xe chúc 4°
    anchor = rig.world_anchor(first, level=True)
    assert np.allclose(anchor[:3, 2], [0, 0, 1])  # +z của world NCore là trục lên của KITTI
    assert np.allclose(anchor[:3, 3], first[:3, 3])
    heading = anchor[:3, 0]
    assert np.degrees(np.arctan2(heading[1], heading[0])) == pytest.approx(30.0)
    rig_in_world = np.linalg.inv(anchor) @ first
    assert np.allclose(rig_in_world[:3, 3], 0.0)
    assert np.degrees(np.arcsin(-rig_in_world[2, 0])) == pytest.approx(4.0)  # độ chúc giữ lại
    assert np.allclose(rig.world_anchor(first, level=False), first)


def test_lidar_to_pose_from_calibration_files(tmp_path: Path) -> None:
    assert rig.lidar_to_pose_from_calibration(tmp_path) is None
    calib = tmp_path / "calibration"
    calib.mkdir()
    cam0_to_pose = translate(1.0, 0.2, 1.5) @ rot_y(5.0) @ R_CAM_TO_FLU
    cam0_to_velo = translate(0.3, 0.0, -0.1) @ R_CAM_TO_FLU

    def row(m: np.ndarray) -> str:
        return " ".join(f"{v:.12f}" for v in m[:3].ravel())

    (calib / "calib_cam_to_pose.txt").write_text(
        f"image_00: {row(cam0_to_pose)}\nimage_01: {row(np.eye(4))}\n"
    )
    (calib / "calib_cam_to_velo.txt").write_text(row(cam0_to_velo) + "\n")
    got = rig.lidar_to_pose_from_calibration(tmp_path)
    assert got is not None
    assert np.allclose(got, cam0_to_pose @ np.linalg.inv(cam0_to_velo))


def test_rig_rotation_is_exact_so_rigid_inverse_matches() -> None:
    # R_rect_00 của KITTI-360 chỉ trực chuẩn tới ~1e-6; Instant NuRec nghịch đảo pose bằng R^T, sai
    # số đó nhân quãng đường ~1 km làm hỏng bước gộp đoạn (T_world_base lệch quá 1e-3).
    skew = np.eye(3) + np.array([[0, 2e-6, 0], [0, 0, 0], [1e-6, 0, 0]])
    rotation = rig.orthonormal(skew)
    assert np.abs(rotation.T @ rotation - np.eye(3)).max() < 1e-12
    assert np.linalg.det(rotation) > 0
    assert np.abs(rotation - skew).max() < 1e-5
    lidar_to_pose = np.eye(4)
    lidar_to_pose[:3, :3] = skew
    out = rig.level_cam0_to_rig(np.eye(4), lidar_to_pose)[:3, :3]
    assert np.abs(out.T @ out - np.eye(3)).max() < 1e-12
