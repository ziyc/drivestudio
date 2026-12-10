"""Ước lượng ego pose cho log camera trước ingest (G1 ``init.slam``).

Kết quả (``poses.txt`` dạng KITTI 12 số/dòng + ``slam_report.json``) cắm vào bảng kiểm Pha 1 qua
``role_overrides.ego_pose``. Backend đăng ký theo tên trong ``BACKENDS``; backend đầu tiên là
``colmap`` (pycolmap, so khớp tuần tự).

File này chứa:
- ``SlamError``: lỗi không ước lượng được (thiếu pycolmap, ít khung đăng ký, camera lạ...).
- ``SlamParams``: tham số chung của mọi backend.
- ``register_backend``, ``get_backend``, ``list_backends``: registry backend.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Optional

SCALE_MODES = ("auto", "camera_height", "lidar", "none")


class SlamError(RuntimeError):
    """Không ước lượng được pose; thông báo nói rõ lý do và cách khắc phục."""


@dataclass
class SlamParams:
    """Tham số ước lượng pose.

    Attributes:
        scale: Cách lấy scale metric: ``auto`` (LiDAR nếu có, không thì chiều cao camera),
            ``camera_height``, ``lidar`` hoặc ``none`` (giữ scale SfM tuỳ ý).
        camera_height: Chiều cao camera so với mặt đường (m); bỏ trống thì lấy theo ``vehicle``.
        vehicle: Loại xe để chọn chiều cao mặc định (``car``, ``suv``, ``van``, ``truck``,
    ``bus``).
        overlap: Số khung kề nhau được so khớp với mỗi khung (so khớp tuần tự).
        max_image_size: Cạnh dài tối đa khi trích đặc trưng (px).
        max_frames: Chỉ dùng ``max_frames`` khung đầu (thử nhanh); bỏ trống là tất cả.
        num_threads: Số luồng CPU (``-1`` = tất cả).
        min_registered_ratio: Tỉ lệ khung đăng ký tối thiểu để chấp nhận kết quả.
        use_gpu: Cho phép pycolmap dùng GPU (mặc định chỉ CPU).
        timeout_s: Giới hạn thời gian chạy worker (giây).
        backend_options: Tham số riêng của backend.
    """

    scale: str = "none"
    camera_height: Optional[float] = None
    vehicle: str = "car"
    overlap: int = 10
    max_image_size: int = 1600
    max_frames: Optional[int] = None
    num_threads: int = -1
    min_registered_ratio: float = 0.6
    use_gpu: bool = False
    timeout_s: float = 3 * 3600.0
    backend_options: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.scale not in SCALE_MODES:
            raise SlamError(f"scale không hỗ trợ: {self.scale}; chọn {', '.join(SCALE_MODES)}")
        if self.camera_height is not None and not 0.2 <= float(self.camera_height) <= 6.0:
            raise SlamError("camera_height phải trong khoảng 0.2–6 m")
        if not 0 < self.min_registered_ratio <= 1:
            raise SlamError("min_registered_ratio phải trong (0, 1]")
        if self.max_frames is not None and self.max_frames < 3:
            raise SlamError("max_frames phải ≥ 3")
        if self.max_image_size < 32 or self.timeout_s <= 0:
            raise SlamError("max_image_size phải ≥ 32 và timeout_s phải > 0")
        if self.num_threads == 0 or self.num_threads < -1:
            raise SlamError("num_threads phải là -1 hoặc số nguyên dương")
        if self.scale == "lidar":
            raise SlamError("scale LiDAR chưa hỗ trợ: chưa xác minh hệ tọa độ LiDAR nguồn")
        if self.overlap < 1:
            raise SlamError("overlap phải ≥ 1")

    @classmethod
    def from_dict(cls, data: Optional[dict[str, object]]) -> "SlamParams":
        """Dựng từ dict (API/CLI); khoá lạ báo lỗi thay vì bỏ qua."""
        data = dict(data or {})
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise SlamError(f"tham số không hỗ trợ: {', '.join(unknown)}")
        return cls(**data)  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, object]:
        """Dạng dict để ghi report."""
        return asdict(self)


# Backend: hàm nhận (SlamSource camera, out_dir, params, progress) trả report dict.
BACKENDS: dict[str, Callable[..., dict[str, object]]] = {}


def register_backend(name: str, run: Callable[..., dict[str, object]]) -> None:
    """Đăng ký backend ``name``."""
    BACKENDS[name] = run


def _load_builtin() -> None:
    if "colmap" not in BACKENDS:
        from drive2sim.slam import colmap_backend

        register_backend("colmap", colmap_backend.run)


def get_backend(name: str) -> Callable[..., dict[str, object]]:
    """Lấy backend theo tên.

    Raises:
        SlamError: Nếu chưa có backend tên đó.
    """
    _load_builtin()
    if name not in BACKENDS:
        raise SlamError(f"không có backend SLAM {name}; có: {', '.join(sorted(BACKENDS))}")
    return BACKENDS[name]


def list_backends() -> list[str]:
    """Tên các backend đã đăng ký."""
    _load_builtin()
    return sorted(BACKENDS)
