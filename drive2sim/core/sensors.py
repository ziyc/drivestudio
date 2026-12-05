"""Bộ đọc và chuẩn hoá cảm biến dùng chung cho các stage chuẩn bị cảnh (G1–G4).

File này chứa:
- ``LidarFrame``: một khung LiDAR đã chuẩn hoá (điểm 3D trong hệ cảm biến, cường độ quy về
  ``[0, 1]``, cờ ``has_intensity``, pose ``T_sensor_world``, cao độ mặt đất cục bộ ``z_ground``,
  số sweep đã gộp và số cột nhị phân tự nhận diện).
- ``CameraFrame``: một khung camera đã chuẩn hoá (đường dẫn ảnh, kích thước, mô hình ống kính,
  nội tham số và pose ``T_cam_world``).
- ``BackendCapabilities`` và ``check_backend_compatible``: mô tả yêu cầu cảm biến của một backend
  và kiểm tra xem cảnh hiện tại có đáp ứng được hay không.
- ``CanonicalSensorReader``: đọc LiDAR và camera từ thư mục cảnh chuẩn ``data/<scene_id>/`` dựa
  trên ``manifest.yaml``, không phụ thuộc tên dataset và chạy thuần Python (không cần NumPy hay
  PyTorch).

Các stage ``prep.autolabel`` (G3), ``prep.road`` (G4), ``init.depth`` (G2) và ``init.slam`` (G1)
dùng file này làm cổng đọc cảm biến duy nhất. Xem ARCHITECTURE mục 3 và CONTRACTS mục 2.
"""

import json
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from drive2sim.core.schema import Manifest

Matrix4 = list[list[float]]
Point3 = tuple[float, float, float]
CameraIntrinsicsData = Union[list[float], dict[str, object]]

# Các bố cục nhị phân float32 đã biết trong data/<scene_id>/lidar/*.bin:
# - 4 cột: x, y, z, intensity (KITTI, KITTI-360, PHENIKAA, nuScenes, custom)
# - 5 cột: x, y, z, intensity, ring
# - 6 cột: x, y, z, intensity, ring, timestamp
# - 14 cột: origins(0:3), points(3:6), flows(6:9), flow_class(9), ground_labels(10),
#           intensities(11), elongations(12), laser_ids(13) (Waymo)
_BIN_COLUMN_CANDIDATES: tuple[int, ...] = (4, 5, 6, 14)
_IMAGE_SUFFIXES: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")
_DEFAULT_GROUND_Z = -1.65


@dataclass(frozen=True)
class LidarFrame:
    """Một khung dữ liệu LiDAR đã chuẩn hoá để mọi backend dùng chung.

    Attributes:
        frame_idx: Chỉ số khung trong cảnh (từ 0).
        points_xyz: Danh sách toạ độ điểm ``(x, y, z)`` tính bằng mét trong hệ cảm biến ở khung
            ``frame_idx`` (kể cả khi đã gộp thêm sweep lân cận).
        intensity: Cường độ phản xạ của từng điểm, đã chuẩn hoá về ``[0.0, 1.0]``.
        has_intensity: ``True`` khi dữ liệu gốc có cường độ thực (không toàn 0 hoặc hằng số).
        T_sensor_world: Ma trận 4×4 đưa điểm từ hệ cảm biến LiDAR ở khung này sang hệ ``world``
            (quy ước ``T_a_b`` trong CONTRACTS mục 1).
        z_ground: Cao độ mặt đất cục bộ ước lượng trong hệ cảm biến ở khung này (mét).
        num_sweeps: Số khung LiDAR đã gộp vào ``points_xyz`` (1 khi không gộp).
        columns_detected: Số cột ``float32`` tự nhận diện trong file ``.bin`` gốc.
    """

    frame_idx: int
    points_xyz: list[Point3]
    intensity: list[float]
    has_intensity: bool
    T_sensor_world: Matrix4
    z_ground: float
    num_sweeps: int
    columns_detected: int


@dataclass(frozen=True)
class CameraFrame:
    """Một khung dữ liệu camera đã chuẩn hoá, hỗ trợ cả bốn mô hình ống kính.

    Attributes:
        camera_id: Định danh camera trong manifest, ví dụ ``image_00`` hoặc ``CAM_FRONT``.
        camera_idx: Chỉ số camera theo thứ tự khai báo trong manifest.
        frame_idx: Chỉ số khung trong cảnh.
        image_path: Đường dẫn tới file ảnh của khung và camera này (có thể chưa tồn tại nếu cảnh
            thiếu khung).
        size_wh: Kích thước ảnh ``(rộng, cao)`` tính bằng pixel.
        model: Mô hình ống kính (``opencv_pinhole``, ``ideal_pinhole``, ``opencv_fisheye`` hoặc
            ``ftheta``).
        intrinsics: Danh sách số thực từ ``intrinsics/<idx>.txt`` hoặc dict JSON với ``ftheta``.
        T_cam_world: Ma trận 4×4 đưa điểm từ hệ camera (OpenCV) sang hệ ``world``.
    """

    camera_id: str
    camera_idx: int
    frame_idx: int
    image_path: Path
    size_wh: tuple[int, int]
    model: str
    intrinsics: CameraIntrinsicsData
    T_cam_world: Matrix4


@dataclass(frozen=True)
class SensorSummary:
    """Tóm tắt đặc tính cảm biến đo thực tế của cảnh để chọn hoặc kiểm tra backend.

    Attributes:
        has_lidar: Cảnh có file LiDAR đọc được hay không.
        has_cameras: Cảnh có ít nhất một camera trong manifest hay không.
        has_intensity: LiDAR có cường độ thực (không toàn 0 / hằng số) hay không.
        mean_points_per_frame: Số điểm trung bình mỗi khung LiDAR (0 nếu không có LiDAR).
        lidar_columns: Số cột float32 phát hiện ở khung mẫu (0 nếu không có LiDAR).
        pose_source: Nguồn pose của LiDAR (``"lidar_pose"``, ``"ego_pose"`` hoặc ``"none"``).
        median_ground_z: Cao độ mặt đất trung vị trong hệ cảm biến (mét).
        camera_models: Danh sách các mô hình ống kính có trong cảnh.
    """

    has_lidar: bool
    has_cameras: bool
    has_intensity: bool
    mean_points_per_frame: float
    lidar_columns: int
    pose_source: str
    median_ground_z: float
    camera_models: tuple[str, ...]


@dataclass(frozen=True)
class BackendCapabilities:
    """Khai báo năng lực và yêu cầu cảm biến của một backend G1–G4.

    Attributes:
        name: Tên định danh của backend trong registry, ví dụ ``ms3d`` hoặc ``camera3d``.
        requires_lidar: Backend bắt buộc cảnh phải có LiDAR hay không.
        requires_cameras: Backend bắt buộc cảnh phải có camera hay không.
        requires_intensity: Backend bắt buộc LiDAR phải có kênh cường độ hợp lệ hay không.
        supports_sparse_lidar: Backend có chấp nhận LiDAR thưa (dưới ``min_points_per_frame``
            nhưng có thể gộp sweep) hay không.
        min_points_per_frame: Mật độ điểm tối thiểu mỗi khung nếu ``supports_sparse_lidar`` là
            ``False``.
        expected_ground_z: Cao độ mặt đất (mét) mà model kỳ vọng; ``None`` nếu bất biến với z.
        worker_env: Tên môi trường chạy tách biệt nếu cần ``d2s-worker``, hoặc ``None`` nếu chạy
            trong môi trường chính.
    """

    name: str
    requires_lidar: bool = False
    requires_cameras: bool = False
    requires_intensity: bool = False
    supports_sparse_lidar: bool = True
    min_points_per_frame: int = 0
    expected_ground_z: Optional[float] = None
    worker_env: Optional[str] = None


def check_backend_compatible(
    capabilities: BackendCapabilities,
    manifest: Manifest,
    summary: Optional[SensorSummary] = None,
) -> Optional[str]:
    """Kiểm tra một cảnh có đáp ứng yêu cầu cảm biến của backend hay không.

    Args:
        capabilities: Năng lực và yêu cầu do backend khai báo.
        manifest: Manifest của cảnh cần kiểm tra.
        summary: Tóm tắt cảm biến đã đo trên đĩa (tuỳ chọn; khi có sẽ kiểm thêm cường độ và mật
            độ điểm LiDAR).

    Returns:
        Lý do tiếng Việt nếu không chạy được, hoặc ``None`` nếu tương thích.
    """
    has_lidar = summary.has_lidar if summary is not None else manifest.available.lidar
    has_cameras = summary.has_cameras if summary is not None else bool(manifest.cameras)
    if capabilities.requires_lidar and not has_lidar:
        return f"backend {capabilities.name} cần dữ liệu LiDAR nhưng cảnh không có"
    if capabilities.requires_cameras and not has_cameras:
        return f"backend {capabilities.name} cần ảnh camera nhưng cảnh không có"
    if summary is not None and capabilities.requires_lidar:
        if capabilities.requires_intensity and not summary.has_intensity:
            return f"backend {capabilities.name} cần kênh intensity LiDAR hợp lệ"
        if (
            not capabilities.supports_sparse_lidar
            and summary.mean_points_per_frame < capabilities.min_points_per_frame
        ):
            return (
                f"backend {capabilities.name} cần ít nhất {capabilities.min_points_per_frame} "
                f"điểm LiDAR/khung (cảnh có trung bình {summary.mean_points_per_frame:.0f})"
            )
    return None


def _identity_matrix() -> Matrix4:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _matmul4(a: Matrix4, b: Matrix4) -> Matrix4:
    """Nhân hai ma trận 4×4."""
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def _invert_rigid(m: Matrix4) -> Matrix4:
    """Nghịch đảo ma trận biến đổi cứng SE(3) 4×4."""
    rot_t = [[m[j][i] for j in range(3)] for i in range(3)]
    trans = [-sum(rot_t[i][k] * m[k][3] for k in range(3)) for i in range(3)]
    return [
        [rot_t[0][0], rot_t[0][1], rot_t[0][2], trans[0]],
        [rot_t[1][0], rot_t[1][1], rot_t[1][2], trans[1]],
        [rot_t[2][0], rot_t[2][1], rot_t[2][2], trans[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _transform_point(m: Matrix4, pt: Point3) -> Point3:
    """Biến đổi một điểm 3D bằng ma trận 4×4."""
    x, y, z = pt
    return (
        m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3],
        m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3],
        m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3],
    )


def _read_matrix4_txt(path: Path) -> Matrix4:
    """Đọc ma trận 4×4 (hoặc 3×4 mở rộng hàng cuối ``0 0 0 1``) từ file văn bản."""
    values = [float(token) for token in path.read_text(encoding="utf-8").split()]
    if len(values) == 12:
        values.extend([0.0, 0.0, 0.0, 1.0])
    if len(values) != 16:
        raise ValueError(f"ma trận trong {path} có {len(values)} phần tử, cần 12 hoặc 16")
    return [values[i * 4 : (i + 1) * 4] for i in range(4)]


def _looks_like_outdoor_xyz(points: Sequence[Point3]) -> bool:
    """Kiểm tra mẫu điểm ``(x, y, z)`` hữu hạn và nằm trong tầm LiDAR ngoài trời hợp lý."""
    if not points:
        return False
    valid = 0
    for x, y, z in points:
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return False
        if abs(x) <= 500.0 and abs(y) <= 500.0 and abs(z) <= 200.0:
            valid += 1
    return valid >= max(1, int(0.8 * len(points)))


def _is_waymo_14_sample(raw: bytes, count: int) -> bool:
    """Kiểm tra mẫu bản ghi 14 cột có khớp bố cục Waymo (gốc tia nhỏ + điểm ngoài trời)."""
    origins: list[Point3] = []
    points: list[Point3] = []
    for i in range(count):
        base = i * 56
        ox, oy, oz, px, py, pz = struct.unpack_from("<6f", raw, base)
        if not all(math.isfinite(v) for v in (ox, oy, oz, px, py, pz)):
            return False
        if abs(ox) > 10.0 or abs(oy) > 10.0 or abs(oz) > 10.0:
            return False
        origins.append((ox, oy, oz))
        points.append((px, py, pz))
    return _looks_like_outdoor_xyz(points) and any(
        abs(p[0] - o[0]) > 0.5 or abs(p[1] - o[1]) > 0.5 for o, p in zip(origins, points)
    )


def infer_lidar_columns(path: Path, dataset_hint: Optional[str] = None) -> int:
    """Tự nhận diện số cột ``float32`` của một file LiDAR nhị phân ``.bin``.

    Hỗ trợ 4 cột (KITTI/PHENIKAA/nuScenes/custom), 5–6 cột mở rộng và 14 cột (Waymo). Nếu file
    chia hết cho nhiều độ rộng, kiểm tra phân bố mẫu điểm thực để phân biệt.

    Args:
        path: Đường dẫn file ``.bin``.
        dataset_hint: Tên dataset từ manifest nếu có (chỉ dùng để xếp thứ tự ưu tiên kiểm tra,
            vẫn kiểm chứng trên nội dung nhị phân thực).

    Returns:
        Số cột ``float32`` mỗi điểm (4, 5, 6 hoặc 14).

    Raises:
        ValueError: Nếu file rỗng hoặc không khớp bất kỳ bố cục cột nào đã biết.
    """
    size = path.stat().st_size
    if size == 0 or size % 4 != 0:
        raise ValueError(f"file LiDAR {path} rỗng hoặc không chẵn bội 4 byte ({size} byte)")
    sample_bytes = path.read_bytes()[: 14 * 4 * 64]
    order: list[int] = list(_BIN_COLUMN_CANDIDATES)
    if dataset_hint == "waymo" and 14 in order:
        order.remove(14)
        order.insert(0, 14)
    candidates = [cols for cols in order if size % (cols * 4) == 0]
    for cols in candidates:
        count = min(len(sample_bytes) // (cols * 4), 64)
        if count == 0:
            continue
        if cols == 14:
            if _is_waymo_14_sample(sample_bytes, count):
                return 14
            continue
        pts = [struct.unpack_from("<3f", sample_bytes, i * cols * 4) for i in range(count)]
        if _looks_like_outdoor_xyz(pts):
            return cols
    if size % 16 == 0:
        return 4
    raise ValueError(f"không nhận diện được bố cục cột của file LiDAR {path} ({size} byte)")


def read_lidar_bin(
    path: Path, dataset_hint: Optional[str] = None
) -> tuple[list[Point3], list[float], bool, int]:
    """Đọc điểm 3D và cường độ đã chuẩn hoá từ một file LiDAR ``.bin`` đa bố cục.

    Args:
        path: Đường dẫn file ``.bin``.
        dataset_hint: Gợi ý dataset từ manifest để ưu tiên kiểm tra bố cục 14 cột của Waymo.

    Returns:
        Bộ ``(points_xyz, intensity, has_intensity, columns_detected)`` trong đó ``intensity`` đã
        quy về ``[0.0, 1.0]``.
    """
    cols = infer_lidar_columns(path, dataset_hint=dataset_hint)
    raw = path.read_bytes()
    stride = cols * 4
    count = len(raw) // stride
    points: list[Point3] = []
    raw_intensity: list[float] = []
    if cols == 14:
        # Bố cục Waymo (waymo.py): points ở cột 3:6, intensity ở cột 11.
        for i in range(count):
            base = i * stride
            px, py, pz = struct.unpack_from("<3f", raw, base + 12)
            (inten,) = struct.unpack_from("<f", raw, base + 44)
            if math.isfinite(px) and math.isfinite(py) and math.isfinite(pz):
                points.append((px, py, pz))
                raw_intensity.append(inten if math.isfinite(inten) else 0.0)
    else:
        for i in range(count):
            base = i * stride
            px, py, pz, inten = struct.unpack_from("<4f", raw, base)
            if math.isfinite(px) and math.isfinite(py) and math.isfinite(pz):
                points.append((px, py, pz))
                raw_intensity.append(inten if math.isfinite(inten) else 0.0)

    intensity, has_intensity = normalize_intensity(raw_intensity)
    return points, intensity, has_intensity, cols


def normalize_intensity(values: Sequence[float]) -> tuple[list[float], bool]:
    """Chuẩn hoá kênh cường độ LiDAR về khoảng ``[0.0, 1.0]`` và xác định có giá trị thực không.

    Phân biệt cường độ gốc ở thang ``[0, 1]`` hay ``[0, 255]`` dựa trên giá trị lớn nhất; nếu mọi
    điểm đều 0 hoặc hằng số thì đặt ``has_intensity = False`` để backend không phụ thuộc tín hiệu
    rỗng.

    Args:
        values: Danh sách giá trị cường độ thô của các điểm.

    Returns:
        ``(normalized, has_intensity)``.
    """
    if not values:
        return [], False
    min_val = min(values)
    max_val = max(values)
    if max_val <= 0.0 or math.isclose(min_val, max_val, abs_tol=1e-6):
        return [0.0] * len(values), False
    scale = 255.0 if max_val > 1.5 else 1.0
    normalized = [min(1.0, max(0.0, v / scale)) for v in values]
    return normalized, True


def estimate_ground_z(
    points_xyz: Sequence[Point3],
    max_xy_radius: float = 25.0,
    min_xy_radius: float = 1.5,
    percentile: float = 0.05,
    fallback: float = _DEFAULT_GROUND_Z,
) -> float:
    """Ước lượng cao độ mặt đất cục bộ ``z_ground`` trong hệ cảm biến từ đám mây điểm.

    Lấy các điểm trong vòng nhẫn gần xe (``min_xy_radius <= r <= max_xy_radius``) để bỏ điểm chạm
    thân xe và điểm quá xa trên địa hình nghiêng, rồi lấy phân vị thấp (mặc định 5%) làm ước lượng
    bền vững với nhiễu điểm dưới mặt đất.

    Args:
        points_xyz: Các điểm 3D trong hệ cảm biến.
        max_xy_radius: Bán kính ngang tối đa xét mặt đất (mét).
        min_xy_radius: Bán kính ngang tối thiểu để loại điểm thân xe (mét).
        percentile: Phân vị thấp trong ``(0, 1)``.
        fallback: Giá trị dự phòng nếu khung có quá ít điểm hợp lệ.

    Returns:
        Cao độ mặt đất ước lượng (mét).
    """
    r_min_sq = min_xy_radius * min_xy_radius
    r_max_sq = max_xy_radius * max_xy_radius
    near_z = [
        z for x, y, z in points_xyz if r_min_sq <= (x * x + y * y) <= r_max_sq and -5.0 <= z <= 2.0
    ]
    if len(near_z) < 20:
        return fallback
    near_z.sort()
    index = min(len(near_z) - 1, max(0, int(len(near_z) * percentile)))
    return near_z[index]


def shift_points_ground_z(
    points_xyz: Sequence[Point3], z_ground: float, target_ground_z: float
) -> list[Point3]:
    """Dịch trục ``z`` của điểm để đưa mặt đất ``z_ground`` về đúng ``target_ground_z``.

    Dùng trước khi đưa point cloud vào các detector LiDAR huấn luyện với một độ cao gắn cảm biến
    cố định; kết quả box 3D trả về chỉ cần cộng ngược lại ``z_ground - target_ground_z``.

    Args:
        points_xyz: Điểm 3D trong hệ cảm biến.
        z_ground: Cao độ mặt đất đo được của cảnh (mét).
        target_ground_z: Cao độ mặt đất mà backend kỳ vọng (mét).

    Returns:
        Danh sách điểm 3D đã dịch trục ``z``.
    """
    delta_z = target_ground_z - z_ground
    return [(x, y, z + delta_z) for x, y, z in points_xyz]


class CanonicalSensorReader:
    """Cổng đọc cảm biến chuẩn hoá cho mọi cảnh ``data/<scene_id>/``.

    Tự động thích nghi với bố cục lưu LiDAR, nguồn pose (``lidar_pose/`` hay ``ego_pose/``),
    extrinsics camera cố định hay theo từng khung, và cả bốn mô hình ống kính. Mọi stage chuẩn bị
    cảnh (G1–G4) đọc cảm biến qua lớp này thay vì tự mở file theo tên dataset.

    Attributes:
        scene_dir: Đường dẫn thư mục cảnh ``data/<scene_id>/``.
        manifest: Manifest đã kiểm tra của cảnh.
    """

    def __init__(self, scene_dir: Path, manifest: Manifest) -> None:
        """Khởi tạo bộ đọc cảm biến cho một cảnh đã ingest.

        Args:
            scene_dir: Đường dẫn tới ``data/<scene_id>/``.
            manifest: Manifest của cảnh.
        """
        self.scene_dir = Path(scene_dir)
        self.manifest = manifest
        self._ground_z_cache: Optional[list[float]] = None

    def frame_count(self) -> int:
        """Trả về số khung của cảnh theo manifest."""
        return self.manifest.timeline.num_frames

    def lidar_pose_source(self) -> str:
        """Xác định nguồn pose LiDAR hiện có: ``lidar_pose``, ``ego_pose`` hoặc ``none``."""
        if (self.scene_dir / "lidar_pose").is_dir():
            return "lidar_pose"
        if (self.scene_dir / "ego_pose").is_dir():
            return "ego_pose"
        return "none"

    def lidar_path(self, frame_idx: int) -> Optional[Path]:
        """Tìm file ``.bin`` của khung ``frame_idx`` trong ``lidar/`` (tên 3–6 chữ số)."""
        lidar_dir = self.scene_dir / "lidar"
        if not lidar_dir.is_dir():
            return None
        for pattern in (f"{frame_idx:03d}.bin", f"{frame_idx:06d}.bin", f"{frame_idx}.bin"):
            candidate = lidar_dir / pattern
            if candidate.is_file():
                return candidate
        return None

    def read_ego_pose(self, frame_idx: int) -> Matrix4:
        """Đọc ma trận ``T_ego_world`` ở khung ``frame_idx`` từ ``ego_pose/``."""
        pose_dir = self.scene_dir / "ego_pose"
        for pattern in (f"{frame_idx:03d}.txt", f"{frame_idx:06d}.txt", f"{frame_idx}.txt"):
            candidate = pose_dir / pattern
            if candidate.is_file():
                return _read_matrix4_txt(candidate)
        return _identity_matrix()

    def read_lidar_pose(self, frame_idx: int) -> Matrix4:
        """Đọc ``T_sensor_world`` cho LiDAR ở khung ``frame_idx`` (ưu tiên ``lidar_pose/``)."""
        lidar_pose_dir = self.scene_dir / "lidar_pose"
        if lidar_pose_dir.is_dir():
            for pattern in (f"{frame_idx:03d}.txt", f"{frame_idx:06d}.txt", f"{frame_idx}.txt"):
                candidate = lidar_pose_dir / pattern
                if candidate.is_file():
                    return _read_matrix4_txt(candidate)
        return self.read_ego_pose(frame_idx)

    def _smoothed_ground_z(self, frame_idx: int, raw_z: float) -> float:
        """Làm mượt nhẹ ``z_ground`` nếu đã quét trước toàn cảnh; mặc định trả ``raw_z``."""
        if self._ground_z_cache is not None and 0 <= frame_idx < len(self._ground_z_cache):
            return self._ground_z_cache[frame_idx]
        return raw_z

    def read_lidar(self, frame_idx: int, sweep_window: int = 1) -> LidarFrame:
        """Đọc một khung LiDAR đã chuẩn hoá, tuỳ chọn gộp ``sweep_window`` khung liên tiếp.

        Khi ``sweep_window > 1`` (ví dụ 3 hoặc 5 cho LiDAR 16–32 tia thưa), các khung lân cận
        được biến đổi về hệ toạ độ cảm biến của khung ``frame_idx`` bằng ``T_sensor_world``.

        Args:
            frame_idx: Chỉ số khung trung tâm (từ 0).
            sweep_window: Số khung tối đa cần gộp (lẻ, tối thiểu 1).

        Returns:
            Đối tượng ``LidarFrame`` đã chuẩn hoá.

        Raises:
            FileNotFoundError: Nếu không thấy file LiDAR cho ``frame_idx``.
            ValueError: Nếu ``sweep_window < 1``.
        """
        if sweep_window < 1:
            raise ValueError("sweep_window phải >= 1")
        center_path = self.lidar_path(frame_idx)
        if center_path is None:
            raise FileNotFoundError(
                f"không thấy file LiDAR cho khung {frame_idx} trong {self.scene_dir}"
            )
        hint = self.manifest.source.dataset
        points, intensity, has_intensity, cols = read_lidar_bin(center_path, dataset_hint=hint)
        center_pose = self.read_lidar_pose(frame_idx)
        z_ground = self._smoothed_ground_z(frame_idx, estimate_ground_z(points))

        if sweep_window == 1:
            return LidarFrame(
                frame_idx=frame_idx,
                points_xyz=points,
                intensity=intensity,
                has_intensity=has_intensity,
                T_sensor_world=center_pose,
                z_ground=z_ground,
                num_sweeps=1,
                columns_detected=cols,
            )

        half = sweep_window // 2
        inv_center = _invert_rigid(center_pose)
        merged_points = list(points)
        merged_intensity = list(intensity)
        sweeps_used = 1
        any_intensity = has_intensity
        for offset in range(-half, half + 1):
            if offset == 0:
                continue
            other_idx = frame_idx + offset
            if other_idx < 0 or other_idx >= self.manifest.timeline.num_frames:
                continue
            other_path = self.lidar_path(other_idx)
            if other_path is None:
                continue
            other_pts, other_int, other_has_int, _ = read_lidar_bin(other_path, dataset_hint=hint)
            other_pose = self.read_lidar_pose(other_idx)
            rel = _matmul4(inv_center, other_pose)
            merged_points.extend(_transform_point(rel, pt) for pt in other_pts)
            merged_intensity.extend(other_int)
            any_intensity = any_intensity or other_has_int
            sweeps_used += 1

        return LidarFrame(
            frame_idx=frame_idx,
            points_xyz=merged_points,
            intensity=merged_intensity,
            has_intensity=any_intensity,
            T_sensor_world=center_pose,
            z_ground=z_ground,
            num_sweeps=sweeps_used,
            columns_detected=cols,
        )

    def _camera_index(self, camera_id: str) -> int:
        for idx, cam in enumerate(self.manifest.cameras):
            if cam.camera_id == camera_id:
                return idx
        raise KeyError(
            f"camera {camera_id!r} không có trong manifest của {self.manifest.scene_id}"
        )

    def _read_camera_intrinsics(self, camera_idx: int, model: str) -> CameraIntrinsicsData:
        intr_dir = self.scene_dir / "intrinsics"
        if model == "ftheta":
            json_path = intr_dir / f"{camera_idx}.json"
            if json_path.is_file():
                data = json.loads(json_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        txt_path = intr_dir / f"{camera_idx}.txt"
        if txt_path.is_file():
            return [float(tok) for tok in txt_path.read_text(encoding="utf-8").split()]
        cam = self.manifest.cameras[camera_idx]
        if cam.intrinsics is not None:
            return cam.intrinsics.model_dump(mode="json")
        return []

    def _read_camera_world_pose(self, frame_idx: int, camera_idx: int) -> Matrix4:
        ext_dir = self.scene_dir / "extrinsics"
        # Hỗ trợ extrinsics theo từng khung (nuScenes: <frame>_<cam>.txt) hoặc cố định (<cam>.txt)
        for pattern in (
            f"{frame_idx:03d}_{camera_idx}.txt",
            f"{frame_idx:06d}_{camera_idx}.txt",
        ):
            per_frame = ext_dir / pattern
            if per_frame.is_file():
                return _read_matrix4_txt(per_frame)
        fixed = ext_dir / f"{camera_idx}.txt"
        if fixed.is_file():
            cam_to_ego = _read_matrix4_txt(fixed)
            return _matmul4(self.read_ego_pose(frame_idx), cam_to_ego)
        return self.read_ego_pose(frame_idx)

    def _image_path(self, frame_idx: int, camera_idx: int) -> Path:
        images_dir = self.scene_dir / "images"
        for stem in (f"{frame_idx:03d}_{camera_idx}", f"{frame_idx:06d}_{camera_idx}"):
            for suffix in _IMAGE_SUFFIXES:
                candidate = images_dir / f"{stem}{suffix}"
                if candidate.is_file():
                    return candidate
        return images_dir / f"{frame_idx:03d}_{camera_idx}.png"

    def read_camera(self, frame_idx: int, camera_id: str) -> CameraFrame:
        """Đọc thông tin ảnh, ống kính và pose world của một camera ở khung ``frame_idx``.

        Args:
            frame_idx: Chỉ số khung trong cảnh.
            camera_id: Tên camera trong manifest.

        Returns:
            Đối tượng ``CameraFrame`` đã chuẩn hoá.
        """
        camera_idx = self._camera_index(camera_id)
        cam = self.manifest.cameras[camera_idx]
        return CameraFrame(
            camera_id=camera_id,
            camera_idx=camera_idx,
            frame_idx=frame_idx,
            image_path=self._image_path(frame_idx, camera_idx),
            size_wh=(cam.resolution[0], cam.resolution[1]),
            model=cam.model,
            intrinsics=self._read_camera_intrinsics(camera_idx, cam.model),
            T_cam_world=self._read_camera_world_pose(frame_idx, camera_idx),
        )

    def summarize(self, max_sample_frames: int = 8) -> SensorSummary:
        """Quét nhanh vài khung mẫu để tóm tắt đặc tính LiDAR và camera của cảnh.

        Args:
            max_sample_frames: Số khung mẫu tối đa để đo mật độ điểm, cường độ và mặt đất.

        Returns:
            Đối tượng ``SensorSummary``.
        """
        models = tuple(sorted({cam.model for cam in self.manifest.cameras}))
        total = self.manifest.timeline.num_frames
        if total <= 0:
            return SensorSummary(
                has_lidar=False,
                has_cameras=bool(self.manifest.cameras),
                has_intensity=False,
                mean_points_per_frame=0.0,
                lidar_columns=0,
                pose_source=self.lidar_pose_source(),
                median_ground_z=_DEFAULT_GROUND_Z,
                camera_models=models,
            )
        step = max(1, total // max(1, max_sample_frames))
        sample_indices = list(range(0, total, step))[:max_sample_frames]
        counts: list[int] = []
        z_grounds: list[float] = []
        any_intensity = False
        cols = 0
        for idx in sample_indices:
            path = self.lidar_path(idx)
            if path is None:
                continue
            pts, _, has_int, detected_cols = read_lidar_bin(
                path, dataset_hint=self.manifest.source.dataset
            )
            counts.append(len(pts))
            z_grounds.append(estimate_ground_z(pts))
            any_intensity = any_intensity or has_int
            cols = cols or detected_cols
        z_grounds.sort()
        median_z = z_grounds[len(z_grounds) // 2] if z_grounds else _DEFAULT_GROUND_Z
        return SensorSummary(
            has_lidar=bool(counts),
            has_cameras=bool(self.manifest.cameras),
            has_intensity=any_intensity,
            mean_points_per_frame=(sum(counts) / len(counts)) if counts else 0.0,
            lidar_columns=cols,
            pose_source=self.lidar_pose_source(),
            median_ground_z=median_z,
            camera_models=models,
        )
