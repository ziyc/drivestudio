"""(drive2sim) Dựng danh sách khung cho ``kitti360_to_ncore.py`` từ dữ liệu KITTI-360 chính thức.

Converter gốc đọc ``ImageSets-rosa-6class/*.pkl`` (metadata của bên thứ ba) để biết khung nào có
và calib từng camera. Bộ tải từ cvlibs không có hai file đó, nên ``prep.ncore`` tự dựng thông tin
camera từ ``calibration/`` chính thức (``infos``: ``lidar2cam``, ``camera_intrinsic``,
``distortion_coefficients`` theo khoá ``CAM_*`` của pickle) và file này liệt kê khung từ tên file
trong các tar ảnh và LiDAR. Chỉ dùng thư viện chuẩn; chạy trong môi trường NuRec cùng converter.
"""

import tarfile
from pathlib import Path
from typing import Any

FRAME_CAMERA = "image_00"  # camera quyết định tập khung: mọi camera có cùng khung


def tar_frame_ids(path: Path, suffix: str) -> set[int]:
    """Số khung (``0000000123.png`` → 123) của các file kết thúc bằng ``suffix`` trong một tar."""
    ids = set()
    with tarfile.open(path, "r:*") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(suffix):
                stem = Path(member.name).stem
                if stem.isdigit():
                    ids.add(int(stem))
    return ids


def official_items(
    data: Path, sequence: str, infos: dict[str, Any], lidar: bool = True
) -> list[dict[str, Any]]:
    """Danh sách khung có ảnh (và LiDAR nếu ``lidar``), cùng dạng với ``data_list`` của pickle.

    Mỗi phần tử có ``frame_id``, ``lidar_path`` (chứa tên chuỗi, converter lọc theo nó) và
    ``images`` (``infos``, dùng chung; converter chỉ đọc khung đầu). Việc lọc theo pose do
    ``select_frames`` của converter làm.

    Args:
        data: Thư mục KITTI-360 (có ``data_2d_raw/``, ``data_3d_raw/``).
        sequence: Tên chuỗi, ví dụ ``2013_05_28_drive_0003_sync``.
        infos: Thông tin camera theo khoá ``CAM_*``.
        lidar: Chỉ lấy khung có cả LiDAR.

    Returns:
        Danh sách theo số khung tăng dần.

    Raises:
        FileNotFoundError: Nếu thiếu tar ảnh ``image_00`` hoặc tar LiDAR.
    """
    frames = tar_frame_ids(data / f"data_2d_raw/{sequence}_{FRAME_CAMERA}.tar", ".png")
    if lidar:
        frames &= tar_frame_ids(data / f"data_3d_raw/{sequence}.tar", ".bin")
    return [
        {
            "frame_id": frame,
            "lidar_path": f"data_3d_raw/{sequence}/velodyne_points/data/{frame:010d}.bin",
            "images": infos,
        }
        for frame in sorted(frames)
    ]
