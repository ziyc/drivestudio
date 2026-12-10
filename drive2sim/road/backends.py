"""Registry backend của ``prep.road`` (G4).

File này chứa:
- ``RoadBackend``: một backend: năng lực cảm biến (``BackendCapabilities``) và hàm dựng
  ``RoadFile``.
- ``ROAD_BACKENDS``, ``get_backend``: bảng backend theo tên; backend đầu tiên là ``lidar_traj``
  (làn từ quỹ đạo xe mình và track xe khác, mặt đường từ đất LiDAR).

Hàm dựng nạp module numpy khi được gọi, nên import file này không cần numpy (``d2s`` nạp mọi
stage lúc khởi động). Thêm backend: viết module dựng ``RoadFile`` rồi thêm một mục vào
``ROAD_BACKENDS``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from drive2sim.core.schema import Manifest, RoadFile
from drive2sim.core.sensors import BackendCapabilities

ProgressFn = Callable[[float, str], None]
BuildFn = Callable[
    [str, Path, Manifest, Optional[Path], str, dict, str, Optional[ProgressFn], Optional[Path]],
    RoadFile,
]


@dataclass(frozen=True)
class RoadBackend:
    """Một backend dựng lớp đường.

    Attributes:
        capabilities: Yêu cầu cảm biến.
        build: ``(scene_id, scene_dir, manifest, instances_dir, instances_source, params,
            version, progress) -> RoadFile``.
        description: Mô tả ngắn tiếng Việt.
    """

    capabilities: BackendCapabilities
    build: BuildFn
    description: str


def _build_lidar_traj(
    scene_id: str,
    scene_dir: Path,
    manifest: Manifest,
    instances_dir: Optional[Path],
    instances_source: str,
    params: dict,
    version: str,
    progress: Optional[ProgressFn] = None,
    depth_dir: Optional[Path] = None,
) -> RoadFile:
    from drive2sim.road import lidar_traj

    return lidar_traj.build_road(
        scene_id,
        scene_dir,
        manifest,
        instances_dir,
        instances_source,
        lidar_traj.LidarTrajParams.model_validate(params),
        version,
        progress,
        depth_dir,
    )


ROAD_BACKENDS: dict[str, RoadBackend] = {
    "lidar_traj": RoadBackend(
        # LiDAR không bắt buộc: thiếu thì vẫn dựng đường từ quỹ đạo, chỉ không có mặt đường
        capabilities=BackendCapabilities(name="lidar_traj"),
        build=_build_lidar_traj,
        description="làn từ quỹ đạo xe mình và track xe khác, mặt đường từ đất LiDAR",
    ),
}


def get_backend(name: str) -> RoadBackend:
    """Backend theo tên.

    Raises:
        ValueError: Tên chưa đăng ký.
    """
    try:
        return ROAD_BACKENDS[name]
    except KeyError:
        known = ", ".join(sorted(ROAD_BACKENDS))
        raise ValueError(f"backend đường {name!r} không có (có: {known})") from None
