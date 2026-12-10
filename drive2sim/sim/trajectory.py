"""Dựng, đọc và ghi quỹ đạo camera mới cho render L2 (CONTRACTS mục 8.1).

File này chứa:
- ``Offset``: độ dịch và góc quay tương đối trong hệ camera OpenCV (x phải, y xuống, z nhìn tới).
- ``offset_pose``: áp ``Offset`` lên một pose ``T_camera_world``.
- ``recorded_poses``: đọc các ma trận ``c2w`` của một camera từ ``cameras.json``.
- ``build``: dựng chuỗi ``(frame, pose)`` bằng cách áp ``Offset`` lên quỹ đạo camera gốc.
- ``chase_trajectory``: quỹ đạo chase camera (``chase.chase_poses``) cộng ``Offset`` tuỳ chọn; dùng
  chung cho ``render.novel`` và ``render.nurec_video``.
- ``to_file``, ``from_file``: chuyển qua lại định dạng ``trajectory.json``
  (``d2s-trajectory/0.1``); không ghi ``timestamp_us`` khi dùng mốc thời gian giả.

Chỉ phụ thuộc numpy, ``drive2sim.core`` và ``drive2sim.sim.chase`` (không nạp PyTorch). Xem
ARCHITECTURE mục 2.20, 4.8.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from drive2sim.core.pose import matrix_to_transform, transform_to_matrix
from drive2sim.core.schema import SCHEMA_VERSIONS, Trajectory
from drive2sim.sim import chase


@dataclass(frozen=True)
class Offset:
    """Độ dời và xoay quanh pose gốc, tính trong hệ camera OpenCV (x phải, y xuống, z tới).

    Attributes:
        shift_right_m: Dời sang phải theo trục ``+x`` của camera, mét.
        shift_up_m: Dời lên trên theo trục ``-y`` của camera, mét.
        yaw_deg: Quay ngang quanh trục ``-y`` của camera, độ; dương là quay trái.
        pitch_deg: Quay dọc quanh trục ``+x`` của camera, độ; dương là ngẩng lên.
    """

    shift_right_m: float = 0.0
    shift_up_m: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0


def offset_pose(T_camera_world: np.ndarray, offset: Offset) -> np.ndarray:
    """Áp dịch chuyển và xoay ``offset`` trong hệ cục bộ của camera lên ``T_camera_world``.

    Công thức: ``T' = T · [R_yaw · R_pitch | t_local]`` với
    ``t_local = (shift_right, -shift_up, 0)``.
    Trong hệ OpenCV (x phải, y xuống, z tới):
    - Quay trái (``yaw > 0``) là quay tay phải quanh trục ``-y``, tức ``R_y(-yaw)``: trục nhìn
      ``+z`` xoay về ``-x`` (sang trái).
    - Ngẩng lên (``pitch > 0``) là quay tay phải quanh trục ``+x``, tức ``R_x(+pitch)``: trục
      nhìn ``+z`` xoay về ``-y`` (lên trên).

    Args:
        T_camera_world: Ma trận 4×4 đưa điểm từ hệ camera sang world (``c2w``).
        offset: Độ dịch và xoay cần áp.

    Returns:
        Ma trận 4×4 ``float64`` của pose mới.
    """
    base = np.asarray(T_camera_world, dtype=np.float64).reshape(4, 4)
    yaw = math.radians(offset.yaw_deg)
    pitch = math.radians(offset.pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # R_y(-yaw): trục +z quay sang -x khi yaw > 0 (quay trái)
    R_yaw = np.array(
        [[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]],
        dtype=np.float64,
    )
    # R_x(+pitch): trục +z quay sang -y khi pitch > 0 (ngẩng lên)
    R_pitch = np.array(
        [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]],
        dtype=np.float64,
    )
    delta = np.eye(4, dtype=np.float64)
    delta[:3, :3] = R_yaw @ R_pitch
    delta[:3, 3] = [offset.shift_right_m, -offset.shift_up_m, 0.0]
    return base @ delta


def _find_camera(cameras_json: dict[str, Any], camera_id: str) -> dict[str, Any]:
    """Tìm mục camera theo tên trong ``cameras.json``."""
    cameras = cameras_json.get("cameras", [])
    for entry in cameras:
        if entry.get("name") == camera_id:
            return entry
    available = [entry.get("name", "?") for entry in cameras]
    raise KeyError(f"cameras.json không có camera {camera_id!r}; có: {', '.join(available)}")


def recorded_poses(
    cameras_json: dict[str, Any], camera_id: str, frames: Optional[range] = None
) -> list[np.ndarray]:
    """Đọc các pose ``c2w`` (4×4) của một camera từ ``cameras.json``.

    Args:
        cameras_json: Nội dung đã parse của ``cameras.json`` (CONTRACTS mục 7).
        camera_id: Tên camera, ví dụ ``"CAM_FRONT"``.
        frames: Đoạn chỉ số khung của run cần lấy; ``None`` lấy mọi khung có trong file.

    Returns:
        Danh sách ma trận 4×4 ``float64`` theo thứ tự của ``frames``.

    Raises:
        KeyError: Nếu ``camera_id`` không có trong ``cameras.json``.
        IndexError: Nếu có chỉ số khung nằm ngoài ``0 .. len(c2w) - 1``.
    """
    entry = _find_camera(cameras_json, camera_id)
    c2w_list = entry.get("c2w", [])
    selected = range(len(c2w_list)) if frames is None else frames
    poses: list[np.ndarray] = []
    for idx in selected:
        if idx < 0 or idx >= len(c2w_list):
            raise IndexError(
                f"khung {idx} nằm ngoài phạm vi của camera {camera_id} (0..{len(c2w_list) - 1})"
            )
        poses.append(np.asarray(c2w_list[idx], dtype=np.float64).reshape(4, 4))
    return poses


def build(
    cameras_json: dict[str, Any],
    camera_id: str,
    frames: Optional[range],
    offset: Offset,
) -> list[tuple[int, np.ndarray]]:
    """Dựng quỹ đạo mới ``[(frame, pose), ...]`` từ quỹ đạo camera gốc và ``offset``.

    Args:
        cameras_json: Nội dung ``cameras.json`` của run.
        camera_id: Camera nguồn.
        frames: Đoạn khung của run; ``None`` lấy mọi khung của camera.
        offset: Độ dời và xoay cần áp lên từng pose.

    Returns:
        Danh sách cặp ``(frame_idx, T_camera_world)``.
    """
    entry = _find_camera(cameras_json, camera_id)
    selected = range(len(entry.get("c2w", []))) if frames is None else frames
    poses = recorded_poses(cameras_json, camera_id, selected)
    return [(frame_idx, offset_pose(pose, offset)) for frame_idx, pose in zip(selected, poses)]


def to_file(
    poses: Sequence[tuple[int, np.ndarray]],
    camera: dict[str, Any],
    fps: float,
    frame: str,
    timeline_us: Optional[Sequence[int]],
) -> dict[str, Any]:
    """Chuyển danh sách ``(frame, pose)`` sang dict hợp lệ của ``trajectory.json``.

    Khi ``timeline_us`` là ``None`` (cảnh chưa có ``timestamps.txt`` thật), bỏ hẳn trường
    ``timestamp_us`` khỏi từng phần tử thay vì ghi mốc giả (CONTRACTS mục 8.1).

    Args:
        poses: Danh sách cặp ``(frame_idx, T_camera_world 4×4)``.
        camera: Dict thông số camera ảo (``source_camera_id``, ``model``, ``width``, ``height``,
            ``fov_deg``).
        fps: Số khung hình mỗi giây.
        frame: Tên hệ toạ độ của pose, ví dụ ``"drivestudio_world"``.
        timeline_us: Dòng thời gian thật của run (µs), hoặc ``None`` nếu dùng mốc giả.

    Returns:
        Dict đã kiểm tra qua schema ``Trajectory`` (``d2s-trajectory/0.1``).
    """
    pose_entries: list[dict[str, Any]] = []
    for frame_idx, matrix in poses:
        item: dict[str, Any] = {
            "frame": int(frame_idx),
            "T_camera_world": matrix_to_transform(matrix).model_dump(mode="json"),
        }
        if timeline_us is not None:
            item["timestamp_us"] = int(timeline_us[frame_idx])
        pose_entries.append(item)
    payload = {
        "schema_version": SCHEMA_VERSIONS["trajectory"],
        "frame": frame,
        "camera": {k: v for k, v in camera.items() if v is not None},
        "fps": float(fps),
        "poses": pose_entries,
    }
    validated = Trajectory.model_validate(payload)
    return validated.model_dump(mode="json", exclude_none=True)


def from_file(
    data: dict[str, Any], expected_frame: str
) -> tuple[dict[str, Any], float, list[tuple[int, np.ndarray]]]:
    """Đọc và kiểm tra nội dung ``trajectory.json``.

    Args:
        data: Dict JSON đọc từ file quỹ đạo.
        expected_frame: Hệ toạ độ mà renderer mong đợi (``renderer.world_frame``).

    Returns:
        Bộ ``(camera_dict, fps, [(frame, T_camera_world), ...])``.

    Raises:
        ValueError: Nếu ``data`` sai schema hoặc ``frame`` không khớp ``expected_frame``.
    """
    traj = Trajectory.model_validate(data)
    if traj.frame != expected_frame:
        raise ValueError(
            f"hệ toạ độ quỹ đạo {traj.frame!r} không khớp hệ của renderer ({expected_frame!r})"
        )
    camera = traj.camera.model_dump(mode="json", exclude_none=True)
    poses = [(item.frame, transform_to_matrix(item.T_camera_world)) for item in traj.poses]
    return camera, float(traj.fps), poses


def chase_trajectory(
    source: Sequence[tuple[int, np.ndarray]],
    ground: np.ndarray,
    up: np.ndarray,
    hz: float,
    rig: Optional[chase.ChaseRig] = None,
    offset: Optional[Offset] = None,
) -> list[tuple[int, np.ndarray]]:
    """Quỹ đạo chase camera, có thể đổi rig và dời, xoay thêm trong hệ camera chase.

    Dùng chung cho ``render.novel`` (``render_video``) và ``render.nurec_video``, để hai đường
    render cho cùng pose khi cùng quỹ đạo nguồn: ``chase.chase_poses`` rồi ``offset_pose``.

    Args:
        source: ``[(frame, T_camera_world), ...]`` của camera nguồn.
        ground: Độ cao mặt đường dưới camera nguồn, một số cho mỗi khung của ``source``.
        up: Trục lên đơn vị của world.
        hz: Tần số khung của cảnh (khung/giây).
        rig: Hằng số chase camera; ``None`` dùng mặc định (``chase.ChaseRig()``).
        offset: Dời, xoay áp lên pose chase (hệ camera chase); ``None`` là không đổi.

    Returns:
        ``[(frame, T_camera_world), ...]`` của chase camera.
    """
    poses = chase.chase_poses(source, ground, up, hz, rig=rig)
    if offset is None:
        return poses
    return [(frame, offset_pose(pose, offset)) for frame, pose in poses]
