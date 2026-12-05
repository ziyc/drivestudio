"""Điều phối ước lượng pose G1 cho CLI và API trước ingest.

File này chứa ``run_slam``, ``default_out_dir``.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Optional

from drive2sim.slam import SlamParams, get_backend
from drive2sim.slam.source import discover_source

Progress = Callable[[float, float, str], None]


def default_out_dir(raw_dir: Path, camera_id: Optional[str]) -> Path:
    """Thư mục kết quả mặc định: ``<raw_dir>/_d2s_slam/<camera>``."""
    return Path(raw_dir) / "_d2s_slam" / (camera_id or "default")


def run_slam(
    raw_dir: Path,
    out_dir: Optional[Path] = None,
    camera: Optional[str] = None,
    backend: str = "colmap",
    params: Optional[SlamParams] = None,
    role_overrides: Optional[dict[str, str]] = None,
    progress: Optional[Progress] = None,
) -> dict[str, object]:
    """Ước lượng ego pose cho thư mục gốc ``raw_dir`` bằng camera ``camera``.

    Args:
        raw_dir: Thư mục dữ liệu gốc (chưa ingest).
        out_dir: Nơi ghi ``poses.txt`` và ``slam_report.json``; mặc định ``default_out_dir``.
        camera: Camera tham chiếu; bỏ trống là camera đầu theo probe.
        backend: Tên backend (``colmap``).
        params: Tham số; mặc định ``SlamParams()``.
        role_overrides: Đường dẫn người dùng chọn thủ công cho các vai trò khác ``ego_pose``.
        progress: Hàm báo tiến độ ``(xong, tổng, mô_tả)``.

    Returns:
        Report của backend (có ``poses_file``).

    Raises:
        SlamError: Khi không ước lượng được.
    """
    params = params or SlamParams()
    run = get_backend(backend)
    source = discover_source(Path(raw_dir), role_overrides)
    cam = source.camera(camera)
    target = Path(out_dir) if out_dir else default_out_dir(Path(raw_dir), cam.camera_id)
    return run(cam, source, target, params, progress)
