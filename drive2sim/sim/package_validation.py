"""Kiểm tra hợp đồng của gói cảnh trước khi chọn nguồn hoặc nạp Gaussian.

``validate_package`` kiểm schema, thành phần mà reader hỗ trợ và các file được tham chiếu.
CLI/Studio đi qua bộ chọn CARLA; bộ dựng USDZ và ``PackageScene`` gọi cùng hàm này nên không
suy luận khả năng chạy riêng theo tên method. Chỉ dùng thư viện chuẩn và schema nhẹ; không
nạp Gaussian hay gọi GPU. Xem CONTRACTS mục 7, ARCHITECTURE mục 2.21.
"""

import json
import math
from pathlib import Path
from typing import Optional

from drive2sim.core import files
from drive2sim.core.schema import Preview

# Đây là những thiếu sót trình bày đã định nghĩa trong contract, không phải chuyển động bị mất.
DISPLAY_OMISSIONS = frozenset({"fisheye", "sky", "per_camera_color"})
CAMERA_MODELS = frozenset({"opencv_pinhole", "opencv_fisheye"})
RASTER_CAMERA_MODELS = {
    "default": frozenset({"opencv_pinhole"}),
    "ut": CAMERA_MODELS,
    "geer": CAMERA_MODELS,
}


def _file(root: Path, name: str) -> Path:
    """Tìm file không rỗng bên trong gói, từ chối cả symlink thoát khỏi gói."""
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"gói thiếu file hợp lệ bên trong thư mục: {name}")
    return path


def _read(root: Path, name: str) -> dict:
    """Đọc đối tượng JSON của gói và gắn tên file vào lỗi dữ liệu.

    Args:
        root: Thư mục gói.
        name: Đường dẫn tương đối của file JSON.

    Returns:
        Đối tượng JSON ở cấp gốc.

    Raises:
        ValueError: Nếu file nằm ngoài gói, thiếu, hỏng hoặc không phải đối tượng JSON.
    """
    try:
        value = json.loads(_file(root, name).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("cần đối tượng JSON")
        return value
    except (OSError, ValueError) as error:
        raise ValueError(f"{name}: {error}") from error


def _matrix(value: object, size: int) -> None:
    """Kiểm tra ma trận vuông hữu hạn ở dạng phẳng hoặc theo hàng.

    Args:
        value: Ma trận JSON; pose 4×4 hoặc nội tham số 3×3.
        size: Kích thước của mỗi chiều.

    Raises:
        ValueError: Nếu sai kích thước, không hữu hạn, pose không thuộc SE(3) hoặc tiêu cự
            không dương. Tính bằng thư viện chuẩn để Studio không cần NumPy.
    """
    if not isinstance(value, list):
        raise ValueError("ma trận phải là danh sách")
    flat = (
        [entry for row in value for entry in row]
        if value and isinstance(value[0], list)
        else value
    )
    if len(flat) != size * size or any(
        isinstance(entry, bool) or not isinstance(entry, (int, float)) or not math.isfinite(entry)
        for entry in flat
    ):
        raise ValueError(f"ma trận cần {size * size} số hữu hạn")
    if size == 4:
        if any(abs(a - b) > 1e-4 for a, b in zip(flat[12:], [0, 0, 0, 1])):
            raise ValueError("pose cần hàng cuối [0, 0, 0, 1]")
        for i in range(3):
            for j in range(3):
                dot = sum(flat[4 * k + i] * flat[4 * k + j] for k in range(3))
                if abs(dot - int(i == j)) > 1e-3:
                    raise ValueError("phần quay của pose phải trực chuẩn")
        determinant = (
            flat[0] * (flat[5] * flat[10] - flat[6] * flat[9])
            - flat[1] * (flat[4] * flat[10] - flat[6] * flat[8])
            + flat[2] * (flat[4] * flat[9] - flat[5] * flat[8])
        )
        if determinant <= 0:
            raise ValueError("pose không được phản chiếu hệ trục")
    elif (
        flat[0] <= 0 or flat[4] <= 0 or any(abs(a - b) > 1e-6 for a, b in zip(flat[6:], [0, 0, 1]))
    ):
        raise ValueError("nội tham số cần tiêu cự dương và hàng cuối [0, 0, 1]")


def _tracks(root: Path, name: str, expected: list[str]) -> int:
    """Kiểm tra danh tính, độ dài và pose của các track; trả số khung.

    Args:
        root: Thư mục gói.
        name: File pose của xe hoặc người.
        expected: Track có Gaussian mà metadata khai báo; pose có thể giữ cả track đã lọc.

    Returns:
        Số hàng khung trong bảng pose.

    Raises:
        ValueError: Nếu thiếu track, trùng tên, sai số cột hoặc pose không hợp lệ.
    """
    data = _read(root, name)
    tracks, rows = data.get("track_ids"), data.get("T_object_world")
    if not isinstance(tracks, list) or len(set(tracks)) != len(tracks):
        raise ValueError(f"{name}: track_ids thiếu hoặc trùng")
    # Exporter có thể giữ pose của track đã lọc hết Gaussian theo opacity.
    if not set(expected).issubset(tracks) or not isinstance(rows, list):
        raise ValueError(f"{name}: track không khớp preview")
    for row in rows:
        if not isinstance(row, list) or len(row) != len(tracks):
            raise ValueError(f"{name}: số pose mỗi khung không khớp track_ids")
        for pose in row:
            if pose is not None:
                _matrix(pose, 4)
    return len(rows)


def validate_package(
    package: Path, *, require_cameras: bool = False, preview_only: bool = False
) -> Preview:
    """Kiểm tra gói theo năng lực reader, không dựa vào tên approach.

    Args:
        package: Thư mục gói đã xuất; dấu ``done`` do bộ chọn stage kiểm tra riêng.
        require_cameras: Yêu cầu camera có ống kính để dựng USDZ; đọc gói cũ với USDZ sẵn
            có không cần camera của gói.
        preview_only: Chỉ vẽ phần đã xuất như viewer L3; cho phép thành phần bị bỏ và actor
            chỉ hộp. Mặc định False để gói mô phỏng vẫn phải đầy đủ.

    Returns:
        Metadata đã kiểm tra. Minor tương thích theo ``VersionedFile``; đặc tính lạ hoặc
        chuyển động bị bỏ vẫn bị từ chối, dù cùng phiên bản.

    Raises:
        ValueError: Nếu thiếu file, sai schema, dữ liệu không nhất quán hoặc có đặc tính mà
            reader chưa tái hiện được. File Gaussian/binary được reader kiểm sâu khi nạp.
    """
    try:
        return _validate_package(Path(package), require_cameras, preview_only)
    except (OSError, TypeError, KeyError, IndexError, OverflowError) as error:
        raise ValueError(f"gói {package} không hợp lệ: {error}") from error


def _validate_package(package: Path, require_cameras: bool, preview_only: bool = False) -> Preview:
    """Thực hiện kiểm tra metadata và tham chiếu file, không đọc mảng Gaussian.

    Args:
        package: Thư mục chứa gói cảnh.
        require_cameras: Có yêu cầu dựng USDZ tự động từ gói hay không.
        preview_only: Cho phép phần cảnh đã bị bỏ khi chỉ xuất video xem trước.

    Returns:
        Metadata đã kiểm tra.

    Raises:
        ValueError: Nếu nội dung không đủ để reader tái hiện cảnh đúng hợp đồng.
    """
    preview = files.load(package / "preview.json", Preview)
    if require_cameras:
        missing = {
            "render_mode",
            "near_plane",
            "far_plane",
            "antialiased",
        } - preview.model_fields_set
        if missing:
            raise ValueError(f"thiếu thông số render: {sorted(missing)}; xuất lại gói")
    unsupported = set(preview.omitted) - DISPLAY_OMISSIONS
    if not preview_only and (unsupported or preview.box_only_actors):
        raise ValueError(
            f"gói thiếu thành phần cảnh: {sorted(unsupported)}, {preview.box_only_actors}"
        )
    if (
        preview.splat_format != "spz"
        or not math.isfinite(preview.near_plane)
        or not math.isfinite(preview.far_plane)
        or preview.far_plane <= preview.near_plane
    ):
        raise ValueError("gói cần SPZ và near_plane < far_plane; xuất lại gói")
    _file(package, "background.spz")
    counts: list[int] = []
    stamps: Optional[list[int]] = None
    if preview.timeline:
        stamps = _read(package, preview.timeline).get("timestamps_us")
        if not isinstance(stamps, list) or not stamps or any(type(t) is not int for t in stamps):
            raise ValueError("timeline cần danh sách số nguyên không rỗng")
        if any(a >= b for a, b in zip(stamps, stamps[1:])):
            raise ValueError("timeline phải tăng ngặt")
        counts.append(len(stamps))
    for names, directory, poses in (
        (preview.rigid_actors, "actors", "actor_poses.json"),
        (preview.humans, "humans", "human_poses.json"),
    ):
        if len(set(names)) != len(names):
            raise ValueError(f"{directory}: track trùng")
        for name in names:
            if Path(name).name != name or name in (".", ".."):
                raise ValueError("track_id phải là tên, không phải đường dẫn")
            _file(package, f"{directory}/{name}.spz")
        if names or (package / poses).exists():
            count = _tracks(package, poses, names)
            if names or count:
                counts.append(count)
    if preview.humans:
        _file(package, "human_bones.bin")
        for name in preview.humans:
            _file(package, f"humans/{name}.skin")
    if preview.background_motion == "pvg":
        if set(preview.temporal) != {"background"}:
            raise ValueError("nền PVG cần đúng temporal.background")
    elif preview.temporal:
        raise ValueError("nền tĩnh không được khai temporal mà reader không sử dụng")
    for name in (*preview.temporal.values(), preview.sky_raw or preview.sky, preview.color_affine):
        if name:
            _file(package, name)
    if preview.boxes:
        boxes = _read(package, preview.boxes).get("boxes")
        if not isinstance(boxes, list):
            raise ValueError("boxes.json cần danh sách boxes")
        track_ids = [box["track_id"] for box in boxes]
        if len(set(track_ids)) != len(track_ids):
            raise ValueError("boxes.json: track_id trùng")
        for box in boxes:
            size = box["size"]
            if len(size) != 3 or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
                for value in size
            ):
                raise ValueError("kích thước box cần ba số hữu hạn dương")
            rows = box["T_object_world"]
            counts.append(len(rows))
            for pose in rows:
                if pose is not None:
                    _matrix(pose, 4)
    if require_cameras or (package / "cameras.json").exists():
        cameras = _read(package, "cameras.json").get("cameras")
        if not isinstance(cameras, list) or not cameras:
            raise ValueError("cameras.json cần ít nhất một camera")
        names = [camera["name"] for camera in cameras]
        if len(set(names)) != len(names):
            raise ValueError("camera trùng tên")
        if require_cameras and not any(
            camera.get("model") in RASTER_CAMERA_MODELS[preview.render_mode] for camera in cameras
        ):
            raise ValueError("gói không có camera dùng được với cấu hình renderer: xuất lại gói")
        for camera in cameras:
            if (require_cameras or "model" in camera) and camera.get("model") not in CAMERA_MODELS:
                raise ValueError("camera chưa có mô hình ống kính hỗ trợ: xuất lại gói")
            if camera.get("model") == "opencv_fisheye":
                distortion = camera.get("distortion") or {}
                if any(
                    not math.isfinite(float(distortion[key])) for key in ("k1", "k2", "k3", "k4")
                ):
                    raise ValueError("camera mắt cá cần k1..k4 hữu hạn")
            if any(
                type(camera[key]) is not int or camera[key] <= 0 for key in ("width", "height")
            ):
                raise ValueError("kích thước camera phải dương")
            poses, intrinsics = camera["c2w"], camera["K"]
            if not poses or len(poses) != len(intrinsics):
                raise ValueError("camera cần cùng số pose và nội tham số")
            counts.append(len(poses))
            for pose, intrinsic in zip(poses, intrinsics):
                _matrix(pose, 4)
                _matrix(intrinsic, 3)
    if counts and (min(counts) <= 0 or len(set(counts)) != 1):
        raise ValueError("số khung không khớp: các file phải từ cùng một run")
    return preview
