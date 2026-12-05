"""Tìm camera, ảnh, intrinsics, extrinsics và LiDAR trong thư mục gốc chưa có ``ego_pose``.

``probe_folder`` dừng trước bước ghép camera khi thiếu pose (pose là mục bắt buộc), nên ở đây gọi
lại probe với một file pose đơn vị tạm (đúng số khung ảnh) làm ``role_overrides.ego_pose`` chỉ để
lấy ``matched_cameras``; pose tạm không được dùng ở đâu khác. Cách này không phải sửa ``probe.py``
và giữ nguyên mọi quy tắc ghép camera ↔ calib của Pha 1.

File này chứa ``SlamCamera``, ``SlamSource``, ``discover_source``, ``colmap_camera``.
"""

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from drive2sim.ingest.probe import probe_folder
from drive2sim.ingest.readers.geometry import convert_extrinsics
from drive2sim.slam import SlamError

Mat4 = list[list[float]]


@dataclass(frozen=True)
class SlamCamera:
    """Một camera trong thư mục gốc, đủ thông tin để chạy SfM.

    Attributes:
        camera_id: Tên camera theo probe.
        image_files: Ảnh theo thứ tự khung.
        resolution: ``(rộng, cao)``.
        model: Mô hình ống kính ``drive2sim`` (``opencv_pinhole``, ``ideal_pinhole``...).
        intrinsics: Thông số theo thứ tự của ``model``.
        cam_to_ego: Extrinsics camera → ego (camera hệ OpenCV).
        extrinsics_identity: ``True`` khi probe tự đặt đơn vị (không có file extrinsics).
    """

    camera_id: str
    image_files: list[Path]
    resolution: tuple[int, int]
    model: str
    intrinsics: list[float]
    cam_to_ego: Mat4
    extrinsics_identity: bool


@dataclass(frozen=True)
class SlamSource:
    """Kết quả dò thư mục gốc cho G1."""

    root: Path
    cameras: list[SlamCamera]
    lidar_files: list[Path] = field(default_factory=list)
    had_poses: bool = False

    def camera(self, camera_id: Optional[str]) -> SlamCamera:
        """Lấy camera theo id; bỏ trống là camera đầu.

        Raises:
            SlamError: Nếu không có camera đó.
        """
        if not camera_id:
            return self.cameras[0]
        for cam in self.cameras:
            if cam.camera_id == camera_id:
                return cam
        ids = ", ".join(c.camera_id for c in self.cameras)
        raise SlamError(f"không có camera {camera_id} trong thư mục; có: {ids}")


def _to_slam_cameras(matched: list) -> list[SlamCamera]:  # noqa: ANN001
    cameras = []
    for m in matched:
        ext = m.extrinsics
        cam_to_ego = convert_extrinsics(ext.matrix, ext.direction, ext.convention)
        identity = all(
            abs(cam_to_ego[i][j] - (1.0 if i == j else 0.0)) < 1e-12
            for i in range(4)
            for j in range(4)
        )
        values = m.intrinsics.values
        if not isinstance(values, list):
            values = []
        cameras.append(
            SlamCamera(
                camera_id=m.camera_id,
                image_files=list(m.image_files),
                resolution=(int(m.resolution[0]), int(m.resolution[1])),
                model=m.intrinsics.model,
                intrinsics=[float(v) for v in values],
                cam_to_ego=cam_to_ego,
                extrinsics_identity=identity,
            )
        )
    return cameras


def discover_source(root: Path, role_overrides: Optional[dict[str, str]] = None) -> SlamSource:
    """Dò camera trong thư mục gốc (kể cả khi thiếu ``ego_pose``).

    Args:
        root: Thư mục dữ liệu gốc.
        role_overrides: Đường dẫn người dùng chọn thủ công (``images``, ``intrinsics``,
            ``extrinsics``, ``lidar``...), như bảng kiểm của trang Nạp.

    Raises:
        SlamError: Nếu không tìm được camera có ảnh + intrinsics.
    """
    root = Path(root)
    if not root.is_dir():
        raise SlamError(f"không tìm thấy thư mục: {root}")
    overrides = {k: v for k, v in (role_overrides or {}).items() if k != "ego_pose" and v}
    report = probe_folder(root, overrides or None)
    had_poses = bool(report.matched_cameras)
    if not report.matched_cameras:
        if report.num_frames < 2:
            missing = "; ".join(report.missing) or "không thấy ảnh camera"
            raise SlamError(f"thư mục chưa đủ để ước lượng pose: {missing}")
        with tempfile.TemporaryDirectory(prefix="d2s_slam_probe_") as tmp:
            dummy = Path(tmp) / "identity_poses.txt"
            line = "1 0 0 0 0 1 0 0 0 0 1 0"
            dummy.write_text("\n".join([line] * report.num_frames) + "\n", encoding="utf-8")
            report = probe_folder(root, {**overrides, "ego_pose": str(dummy)})
    if not report.matched_cameras:
        missing = [m for m in report.missing if "ego_pose" not in m]
        raise SlamError(
            "không ghép được camera với intrinsics: " + ("; ".join(missing) or "xem bảng kiểm")
        )
    if report.ambiguities:
        raise SlamError("calibration còn mơ hồ; ghi rõ direction và convention trong extrinsics")
    if len(report.matched_cameras) > 1:
        matrices = [m.extrinsics.matrix for m in report.matched_cameras]
        if all(matrix == matrices[0] for matrix in matrices[1:]):
            raise SlamError("rig nhiều camera có extrinsics giống nhau; cần calibration riêng")
    lidar = list(report.lidar_files)
    return SlamSource(root, _to_slam_cameras(report.matched_cameras), lidar, had_poses)


def colmap_camera(cam: SlamCamera) -> tuple[str, list[float]]:
    """Quy đổi intrinsics sang mô hình và tham số COLMAP.

    Raises:
        SlamError: Với ``ftheta`` hoặc tham số thiếu.
    """
    v = cam.intrinsics
    if cam.model == "ideal_pinhole" and len(v) >= 4:
        return "PINHOLE", v[:4]
    if cam.model == "opencv_pinhole" and len(v) >= 4:
        d = (v[4:] + [0.0] * 5)[:5]
        if abs(d[4]) > 0:
            return "FULL_OPENCV", v[:4] + d[:4] + [d[4], 0.0, 0.0, 0.0]
        return "OPENCV", v[:4] + d[:4]
    if cam.model == "opencv_fisheye" and len(v) >= 4:
        return "OPENCV_FISHEYE", v[:4] + (v[4:] + [0.0] * 4)[:4]
    raise SlamError(
        f"camera {cam.camera_id}: mô hình {cam.model} chưa hỗ trợ cho COLMAP "
        "(hỗ trợ opencv_pinhole, ideal_pinhole, opencv_fisheye)"
    )
