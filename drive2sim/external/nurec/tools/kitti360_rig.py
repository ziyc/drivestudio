"""(drive2sim) Hệ rig nằm ngang và world theo trọng lực cho ``kitti360_to_ncore.py``.

Converter cũ lấy trục camera ``image_00`` làm trục rig. Camera này chúc xuống khoảng 5° so với thân
xe, nên ``+z`` của world NCore (pose rig ở khung đầu) nghiêng theo, và công cụ coi ``+z`` là trục
lên (``ncore_render_chase.py``) dựng Reality View nghiêng 4–8°. Ở đây rig lấy trục của hệ pose
GPS/IMU của KITTI-360 (FLU, nằm ngang theo thân xe), gốc vẫn ở camera 0; world giữ ``+z`` của
world KITTI-360 (trọng lực) và chỉ xoay quanh nó theo hướng xe ở khung đầu.

Chỉ dùng numpy, để test không cần ``nvidia-ncore``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def read_kitti_records(path: Path) -> dict[str, np.ndarray]:
    """Read a KITTI-360 calibration file of ``key: numbers`` lines (or bare numbers, key '')."""
    out = {}
    for line in path.read_text().splitlines():
        key, _, rest = line.rpartition(":") if ":" in line else ("", "", line)
        values = [float(v) for v in rest.split()]
        if values:
            out[key.strip()] = np.array(values, dtype=np.float64)
    return out


def as_4x4(values: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :] = values.reshape(3, 4)
    return m


def lidar_to_pose_from_calibration(data: Path) -> Optional[np.ndarray]:
    """Velodyne -> pose frame from the official calibration/, or None if the files are missing.

    ``cam_to_pose[image_00] @ inv(cam0_to_velo)`` (both for the unrectified camera 0), as in
    kitti360Scripts and drive2sim.ingest.kitti360.T_velo_pose.
    """
    to_pose, to_velo = data / "calibration/calib_cam_to_pose.txt", data / "calibration/calib_cam_to_velo.txt"
    if not (to_pose.is_file() and to_velo.is_file()):
        return None
    cam0_to_pose = as_4x4(read_kitti_records(to_pose)["image_00"])
    cam0_to_velo = as_4x4(read_kitti_records(to_velo)[""])
    return cam0_to_pose @ np.linalg.inv(cam0_to_velo)


def orthonormal(rotation: np.ndarray) -> np.ndarray:
    """Nearest rotation matrix (SVD).

    KITTI-360 calibration and poses are rotations only to about 1e-6 (R_rect_00, 7-digit poses);
    Instant NuRec inverts poses as rigid transforms (R^T), so the residual times a ~1 km trajectory
    broke its chunk merge check (atol 1e-3 on T_world_base).
    """
    u, _, vt = np.linalg.svd(rotation)
    out = u @ vt
    if np.linalg.det(out) < 0:
        u[:, -1] *= -1
        out = u @ vt
    return out


def level_cam0_to_rig(lidar_to_cam0: np.ndarray, lidar_to_pose: np.ndarray) -> np.ndarray:
    """Rectified camera 0 -> rig, where the rig has the pose frame's axes and camera 0's origin.

    The pose frame (GPS/IMU) is already FLU and level with the car body, so only the rotation of
    ``cam0 -> pose`` is kept; the translation is dropped to keep the rig origin at camera 0.
    """
    cam0_to_pose = lidar_to_pose @ np.linalg.inv(lidar_to_cam0)
    out = np.eye(4)
    out[:3, :3] = orthonormal(cam0_to_pose[:3, :3])
    return out


def world_anchor(rig_to_kworld0: np.ndarray, level: bool) -> np.ndarray:
    """World frame (as a pose in KITTI's world) for the first rig pose.

    ``level``: keep KITTI's +z as up and only turn about it to the first rig heading, so the NCore
    world is gravity-level; otherwise the full first rig pose (old behaviour).
    """
    if not level:
        return rig_to_kworld0
    forward = rig_to_kworld0[:3, 0]
    yaw = np.arctan2(forward[1], forward[0])
    c, s = np.cos(yaw), np.sin(yaw)
    anchor = np.eye(4)
    anchor[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    anchor[:3, 3] = rig_to_kworld0[:3, 3]
    return anchor
