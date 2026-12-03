"""Quỹ đạo "chase camera" (camera bay sau xe, kiểu dashsplat / Tesla Reality View) cho render L2.

File này chứa:
- ``ChaseRig``: các hằng số của chase camera (khoảng cách, góc nâng, góc ngẩng, FOV dọc...).
- ``up_axis``: trục lên của hệ world, suy từ pose camera trong ``cameras.json``.
- ``ground_points``: điểm 3D của dải ảnh sát đáy (phần mặt đường trước xe) từ ảnh độ sâu.
- ``road_heights``: độ cao mặt đường dưới camera nguồn ở từng khung, từ các điểm đó.
- ``chase_poses``: pose chase camera ở từng khung từ quỹ đạo camera nguồn và độ cao mặt đường.
- ``horizontal_fov``: đổi FOV dọc sang FOV ngang theo tỉ lệ ảnh (``fov_deg`` của ``CameraSpec``
  là FOV ngang).

``drive2sim.sim.render_video`` dùng file này khi ``render.novel`` có ``preset: chase``. Chỉ cần
numpy. Công thức lấy từ ``viewer/README.md`` của repo R44VC0RP/dashsplat (commit 56c652f): pivot
0,8 m trên mặt đường, camera cách pivot 16,2 m cộng 0,4 % mỗi m/s tốc độ (tối đa 25 m/s), góc
nâng 16,9°, ngẩng thêm 5,3° (pitch −11,6°), hướng xe làm mượt Gaussian σ 0,25 s, FOV dọc 50°.
Xem ARCHITECTURE mục 2.20, CONTRACTS mục 8.1.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

AXES: dict[str, tuple[float, float, float]] = {
    "+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0), "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0), "+z": (0.0, 0.0, 1.0), "-z": (0.0, 0.0, -1.0),
}  # fmt: skip
DEFAULT_CAMERA_HEIGHT_M = 1.6


@dataclass(frozen=True)
class ChaseRig:
    """Hằng số của chase camera (mặc định theo dashsplat).

    Attributes:
        distance_m: Khoảng cách từ pivot tới camera khi xe đứng yên, mét.
        speed_gain: Tỉ lệ tăng khoảng cách theo mỗi m/s tốc độ (0,004 là 0,4 %).
        speed_cap_mps: Tốc độ tối đa được tính vào khoảng cách, m/s.
        elevation_deg: Góc nâng của camera nhìn từ pivot, độ.
        tilt_up_deg: Camera ngẩng thêm so với hướng nhìn thẳng vào pivot, độ.
        pivot_up_m: Pivot cao hơn mặt đường, mét.
        pivot_back_m: Pivot lùi sau camera nguồn (camera trước gắn gần đầu xe), mét.
        heading_sigma_s: Độ lệch chuẩn của bộ làm mượt hướng xe, giây.
        vfov_deg: Góc nhìn dọc của chase camera, độ.
    """

    distance_m: float = 16.2
    speed_gain: float = 0.004
    speed_cap_mps: float = 25.0
    elevation_deg: float = 16.9
    tilt_up_deg: float = 5.3
    pivot_up_m: float = 0.8
    pivot_back_m: float = 1.0
    heading_sigma_s: float = 0.25
    vfov_deg: float = 50.0


def up_axis(cameras_json: dict[str, Any]) -> np.ndarray:
    """Trục lên của hệ world (vector đơn vị theo một trục toạ độ), suy từ pose camera.

    Camera gắn trên xe gần thẳng đứng, nên cộng hướng lên (``-y`` của camera OpenCV) của mọi
    camera, mọi khung rồi chọn trục gần nhất, như ``up_axis_from_cameras`` của
    ``recon/tools/export_ply.py``.

    Args:
        cameras_json: Nội dung ``cameras.json`` của run (CONTRACTS mục 7).

    Returns:
        Vector ``float64[3]``, ví dụ ``(0, 0, 1)`` với Waymo, ``(0, -1, 0)`` với nuScenes.

    Raises:
        ValueError: Nếu file không có pose camera nào.
    """
    total = np.zeros(3)
    for camera in cameras_json.get("cameras", []):
        for c2w in camera.get("c2w", []):
            total -= np.asarray(c2w, dtype=np.float64).reshape(4, 4)[:3, 1]
    if not total.any():
        raise ValueError("cameras.json không có pose camera nào để suy trục lên")
    index = int(np.argmax(np.abs(total)))
    axis = np.zeros(3)
    axis[index] = 1.0 if total[index] > 0 else -1.0
    return axis


def ground_points(
    depth: np.ndarray, K: np.ndarray, T_camera_world: np.ndarray, band: float = 0.25
) -> np.ndarray:
    """Điểm 3D (hệ world) của dải ảnh sát đáy, phần giữa, nơi thường là mặt đường trước xe.

    Args:
        depth: Ảnh độ sâu ``float[H, W]`` (mét, theo trục ``z`` camera) của camera nguồn.
        K: Ma trận nội 3×3 đúng kích thước của ``depth``.
        T_camera_world: Pose camera → world 4×4.
        band: Phần chiều cao ảnh tính từ đáy được lấy (bỏ 5 % sát đáy, nơi hay có nắp ca-pô).

    Returns:
        Mảng ``float64[N, 3]``; bỏ pixel có độ sâu không hữu hạn hoặc không dương.
    """
    height, width = depth.shape
    rows = slice(int(height * (0.95 - band)), int(height * 0.95))
    cols = slice(int(width * 0.3), int(width * 0.7))
    ys, xs = np.mgrid[rows, cols]
    z = np.asarray(depth[rows, cols], dtype=np.float64)
    good = np.isfinite(z) & (z > 0)
    x = (xs[good] + 0.5 - K[0, 2]) / K[0, 0] * z[good]
    y = (ys[good] + 0.5 - K[1, 2]) / K[1, 1] * z[good]
    cam = np.stack([x, y, z[good]], 1)
    return cam @ T_camera_world[:3, :3].T + T_camera_world[:3, 3]


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Làm mượt theo trục 0 bằng nhân Gaussian; biên lặp lại giá trị đầu, cuối."""
    if sigma <= 0 or len(values) < 2:
        return values.copy()
    radius = int(math.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate(
        [np.repeat(values[:1], radius, 0), values, np.repeat(values[-1:], radius, 0)]
    )
    columns = [np.convolve(padded[:, i], kernel, "valid") for i in range(values.shape[1])]
    return np.stack(columns, 1)


def road_heights(
    camera_positions: np.ndarray,
    samples: dict[int, np.ndarray],
    up: np.ndarray,
    fallback_camera_height_m: float = DEFAULT_CAMERA_HEIGHT_M,
) -> tuple[np.ndarray, bool]:
    """Độ cao mặt đường (theo ``up``) dưới camera nguồn ở mọi khung.

    Với mỗi khung có mẫu, lấy trung vị độ cao của các điểm thấp hơn camera từ 0,5 tới 4 m; khung
    không có mẫu (hoặc dưới 20 điểm) được nội suy từ khung khác, rồi làm mượt (σ 5 khung).

    Args:
        camera_positions: Vị trí camera nguồn ``float[F, 3]`` theo thứ tự khung cần dựng.
        samples: ``{chỉ số trong camera_positions: điểm[N, 3]}`` từ ``ground_points``.
        up: Trục lên đơn vị.
        fallback_camera_height_m: Độ cao camera giả định khi không khung nào có mẫu.

    Returns:
        ``(độ cao mặt đường float[F], có dùng giá trị giả định hay không)``.
    """
    count = len(camera_positions)
    cam_heights = camera_positions @ up
    heights = np.full(count, np.nan)
    for index, points in samples.items():
        if len(points) == 0:
            continue
        h = points @ up
        below = (h < cam_heights[index] - 0.5) & (h > cam_heights[index] - 4.0)
        if below.sum() >= 20:
            heights[index] = float(np.median(h[below]))
    known = np.nonzero(~np.isnan(heights))[0]
    if len(known) == 0:
        return cam_heights - fallback_camera_height_m, True
    heights = np.interp(np.arange(count), known, heights[known])
    return _smooth(heights[:, None], 5.0)[:, 0], False


def _look_pose(position: np.ndarray, forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Pose OpenCV (x phải, y xuống, z nhìn tới) từ vị trí, hướng nhìn và trục lên của world."""
    z = forward / np.linalg.norm(forward)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, y, z, position
    return pose


def chase_poses(
    source: Sequence[tuple[int, np.ndarray]],
    ground: np.ndarray,
    up: np.ndarray,
    hz: float,
    rig: Optional[ChaseRig] = None,
) -> list[tuple[int, np.ndarray]]:
    """Pose chase camera ở từng khung của quỹ đạo camera nguồn.

    Hướng xe là trục nhìn của camera nguồn chiếu lên mặt phẳng ngang, làm mượt theo thời gian;
    tốc độ tính từ quãng đường giữa hai khung liên tiếp nhân ``hz``.

    Args:
        source: ``[(frame, T_camera_world), ...]`` của camera nguồn (thường camera trước).
        ground: Độ cao mặt đường dưới camera nguồn, cùng thứ tự với ``source``.
        up: Trục lên đơn vị của world.
        hz: Tần số khung của cảnh (khung/giây), để đổi σ và tốc độ.
        rig: Hằng số của chase camera; ``None`` dùng ``ChaseRig()``.

    Returns:
        ``[(frame, T_camera_world), ...]`` của chase camera, cùng các ``frame`` với ``source``.

    Raises:
        ValueError: Nếu ``source`` rỗng hoặc ``ground`` khác độ dài.
    """
    rig = rig or ChaseRig()
    if not source:
        raise ValueError("quỹ đạo camera nguồn rỗng")
    if len(ground) != len(source):
        raise ValueError("ground phải có đúng một độ cao cho mỗi khung của source")
    frames = [int(frame) for frame, _ in source]
    poses = np.stack([np.asarray(pose, dtype=np.float64).reshape(4, 4) for _, pose in source])
    positions = poses[:, :3, 3]
    forward = poses[:, :3, 2] - np.outer(poses[:, :3, 2] @ up, up)
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    forward = _smooth(forward, rig.heading_sigma_s * hz)
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    gaps = np.maximum(np.diff(frames), 1) if len(frames) > 1 else np.ones(0)
    speed = np.r_[0.0, steps / gaps * hz] if len(frames) > 1 else np.zeros(1)
    if len(speed) > 1:
        speed[0] = speed[1]
    speed = _smooth(speed[:, None], 0.5 * hz)[:, 0]
    elevation = math.radians(rig.elevation_deg)
    pitch = -(elevation - math.radians(rig.tilt_up_deg))
    out: list[tuple[int, np.ndarray]] = []
    for i, frame in enumerate(frames):
        foot = positions[i] - (positions[i] @ up - ground[i]) * up
        pivot = foot + rig.pivot_up_m * up - rig.pivot_back_m * forward[i]
        distance = rig.distance_m * (1 + rig.speed_gain * min(float(speed[i]), rig.speed_cap_mps))
        position = (
            pivot
            - forward[i] * distance * math.cos(elevation)
            + up * distance * math.sin(elevation)
        )
        look = forward[i] * math.cos(pitch) + up * math.sin(pitch)
        out.append((frame, _look_pose(position, look, up)))
    return out


def horizontal_fov(vfov_deg: float, width: int, height: int) -> float:
    """FOV ngang (độ) của camera pinhole có FOV dọc ``vfov_deg`` và cỡ ``width`` × ``height``."""
    half = math.atan(math.tan(math.radians(vfov_deg) / 2) * width / height)
    return math.degrees(2 * half)
