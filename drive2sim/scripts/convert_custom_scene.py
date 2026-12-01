"""Chuyển một cảnh dữ liệu tự thu sang định dạng cảnh chuẩn ``custom`` của drive2sim.

File này vừa là công cụ chạy trực tiếp từ một file mô tả JSON (``--spec``), vừa là khung mẫu
để viết converter cho nguồn dữ liệu riêng (dataset hãng xe, ROS bag, bộ thu nội bộ) mà không
cần thêm loader hay config ``<k>cams.yaml`` mới.

File này chứa:
- ``CameraInput``, ``FrameInput``: kiểu dữ liệu đầu vào cho một camera và một khung.
- ``write_custom_scene``: dựng thư mục cảnh chuẩn ``data/<scene_id>/`` từ ảnh, calib, pose,
  LiDAR (tuỳ chọn), mask thân xe (tuỳ chọn) và gọi ``build_manifest`` + ``validate_scene``.
- ``convert_from_spec``: đọc file JSON mô tả cảnh và gọi ``write_custom_scene``.
- ``main``: giao diện dòng lệnh ``python -m drive2sim.scripts.convert_custom_scene``.

Chạy được trên cả ``.venv`` nhẹ (không cần PyTorch hay NumPy). Xem hướng dẫn chi tiết ở
``docs/datasets/custom.md`` và hợp đồng định dạng chuẩn ở ``docs/drive2sim/CONTRACTS.md`` mục 2.
"""

import argparse
import json
import os
import shutil
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from drive2sim.core import files
from drive2sim.core.schema import Manifest, ValidationReport
from drive2sim.ingest.manifest import build_manifest
from drive2sim.ingest.validate import validate_scene

DATASET = "custom"
CONVERTER = "custom"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
CAMERA_MODELS = frozenset({"opencv_pinhole", "ideal_pinhole", "opencv_fisheye", "ftheta"})
Matrix4 = Sequence[Sequence[float]]


@dataclass(frozen=True)
class CameraInput:
    """Khai báo một camera của cảnh tự chuẩn hoá.

    Attributes:
        camera_id: Tên camera giữ nguyên theo nguồn, ví dụ ``front_wide``.
        model: Một trong ``opencv_pinhole``, ``ideal_pinhole``, ``opencv_fisheye``, ``ftheta``.
        intrinsics: Danh sách số (9 số cho ``opencv_pinhole``, 4 hoặc 9 số cho ``ideal_pinhole``,
            8 số cho ``opencv_fisheye``) hoặc dict hiệu chuẩn F-theta khi ``model == "ftheta"``.
        camera_to_ego: Ma trận biến đổi cứng 4×4 từ hệ camera (trục OpenCV: x phải, y xuống,
            z tới trước) sang hệ xe (``ego``).
        max_angle: Góc lệch trục lớn nhất (rad) còn dùng được của mô hình ống kính, nếu có.
        ego_mask: Đường dẫn ảnh mask thân xe (tuỳ chọn, trắng: thân xe, đen: giữ).
    """

    camera_id: str
    model: str
    intrinsics: object
    camera_to_ego: Matrix4
    max_angle: Optional[float] = None
    ego_mask: Optional[Path] = None


@dataclass(frozen=True)
class FrameInput:
    """Dữ liệu của một mốc thời gian trong cảnh tự chuẩn hoá.

    Attributes:
        timestamp_us: Mốc thời gian nguyên (micro giây), tăng ngặt giữa các khung.
        ego_to_world: Ma trận biến đổi cứng 4×4 từ hệ xe sang hệ world (hoặc hệ toàn cục).
        images: Đường dẫn ảnh theo đúng thứ tự ``cameras`` (``.jpg``, ``.jpeg`` hoặc ``.png``).
        lidar_bin: Đường dẫn file LiDAR ``.bin`` (``float32`` Nx4 ``x y z intensity`` trong hệ xe),
            hoặc ``None`` nếu cảnh không có LiDAR.
        lidar_points: Danh sách điểm ``(x, y, z, intensity)`` để ghi trực tiếp ra ``.bin`` khi
            không có sẵn file ``lidar_bin``.
    """

    timestamp_us: int
    ego_to_world: Matrix4
    images: Sequence[Path]
    lidar_bin: Optional[Path] = None
    lidar_points: Optional[Sequence[Sequence[float]]] = None


def _check_matrix4(matrix: Matrix4, label: str) -> list[list[float]]:
    """Kiểm tra và chuẩn hoá ma trận 4×4 thành danh sách float."""
    rows = [[float(value) for value in row] for row in matrix]
    if len(rows) != 4 or any(len(row) != 4 for row in rows):
        raise ValueError(f"{label} phải là ma trận 4x4")
    return rows


def _invert_se3(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Nghịch đảo ma trận biến đổi cứng SE(3) 4×4 bằng công thức ``[R^T, -R^T t; 0, 1]``."""
    rot_t = [[matrix[row][col] for row in range(3)] for col in range(3)]
    trans = [matrix[row][3] for row in range(3)]
    inv_t = [-sum(rot_t[row][k] * trans[k] for k in range(3)) for row in range(3)]
    return [
        [rot_t[0][0], rot_t[0][1], rot_t[0][2], inv_t[0]],
        [rot_t[1][0], rot_t[1][1], rot_t[1][2], inv_t[1]],
        [rot_t[2][0], rot_t[2][1], rot_t[2][2], inv_t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _matmul4(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Nhân hai ma trận 4×4 bằng Python thuần để không phụ thuộc NumPy."""
    return [
        [sum(left[row][k] * right[k][col] for k in range(4)) for col in range(4)]
        for row in range(4)
    ]


def _matrix_text(matrix: Sequence[Sequence[float]]) -> str:
    """Định dạng ma trận 4×4 thành 4 dòng text đúng quy ước ``ego_pose/`` và ``extrinsics/``."""
    return "".join(" ".join(f"{value:.18e}" for value in row) + "\n" for row in matrix)


def _write_intrinsics(camera: CameraInput, index: int, out_dir: Path) -> None:
    """Ghi ``intrinsics/<index>.txt`` (pinhole/fisheye) hoặc ``.json`` (ftheta)."""
    if camera.model not in CAMERA_MODELS:
        raise ValueError(f"{camera.camera_id}: mô hình camera không hợp lệ: {camera.model}")
    if camera.model == "ftheta":
        if not isinstance(camera.intrinsics, dict):
            raise ValueError(f"{camera.camera_id}: camera ftheta cần intrinsics dạng dict JSON")
        (out_dir / f"{index}.json").write_text(
            json.dumps(camera.intrinsics, indent=2) + "\n", encoding="utf-8"
        )
        return
    if not isinstance(camera.intrinsics, Sequence) or isinstance(camera.intrinsics, (str, bytes)):
        raise ValueError(f"{camera.camera_id}: intrinsics cần danh sách số")
    values = [float(v) for v in camera.intrinsics]
    expected = {
        "opencv_pinhole": (9,),
        "ideal_pinhole": (4, 9),
        "opencv_fisheye": (8,),
    }[camera.model]
    if len(values) not in expected:
        raise ValueError(
            f"{camera.camera_id}: {camera.model} cần {expected} số intrinsics, nhận {len(values)}"
        )
    (out_dir / f"{index}.txt").write_text(
        "".join(f"{value:.18e}\n" for value in values), encoding="utf-8"
    )


def _place_file(source: Path, target: Path, copy_files: bool) -> None:
    """Đặt file vào thư mục cảnh: hard link khi cùng phân vùng để tiết kiệm đĩa, fallback chép."""
    if not source.is_file():
        raise FileNotFoundError(f"không thấy file nguồn: {source}")
    if not copy_files:
        try:
            os.link(source, target)
            return
        except OSError:
            pass
    shutil.copy2(source, target)


def _write_lidar_points(points: Sequence[Sequence[float]], target: Path) -> None:
    """Ghi danh sách điểm ``(x, y, z, intensity)`` ra file ``.bin`` float32 little-endian."""
    with target.open("wb") as handle:
        for point in points:
            if len(point) != 4:
                raise ValueError(
                    f"mỗi điểm LiDAR cần 4 số [x, y, z, intensity], nhận {len(point)}"
                )
            handle.write(struct.pack("<4f", *(float(v) for v in point)))


def write_custom_scene(
    scene_dir: Path,
    *,
    scene_id: str,
    sequence_id: str,
    cameras: Sequence[CameraInput],
    frames: Sequence[FrameInput],
    lidar_id: Optional[str] = None,
    data_license: Optional[str] = None,
    normalize_world_to_first_frame: bool = True,
    copy_files: bool = False,
) -> tuple[Manifest, ValidationReport]:
    """Ghi một cảnh tự thu theo định dạng chuẩn ``custom``, dựng manifest và chạy kiểm tra.

    Thư mục cảnh được dựng trong thư mục tạm cạnh đích rồi đổi tên nguyên khối khi xong, tránh
    để lại cảnh dở dang khi lỗi giữa chừng. World mặc định được dời về hệ xe ở khung đầu
    (``inv(pose_0) @ pose_t``) để giữ toạ độ nhỏ và ổn định khi train 3DGS.

    Args:
        scene_dir: Đường dẫn thư mục đích ``<workdir>/data/<scene_id>`` (chưa tồn tại).
        scene_id: Định danh cảnh dạng ``custom_<chuỗi>``, ví dụ ``custom_vinfast-01``.
        sequence_id: Tên chuỗi gốc của dữ liệu.
        cameras: Danh sách camera theo đúng thứ tự chỉ số ``0..K-1``.
        frames: Danh sách khung theo thời gian tăng dần; tối thiểu 1 khung.
        lidar_id: Tên cảm biến LiDAR (ví dụ ``LIDAR_TOP``) nếu cảnh có LiDAR; ``None`` nếu không.
        data_license: Thông tin license dữ liệu nguồn, nếu có.
        normalize_world_to_first_frame: Có dời hệ world về hệ xe khung đầu hay không.
        copy_files: ``True`` để luôn chép file thay vì thử hard link.

    Returns:
        Cặp ``(manifest, validation_report)`` đã ghi vào ``manifest.yaml`` và
        ``reports/validation.json``.

    Raises:
        FileExistsError: Nếu ``scene_dir`` đã tồn tại.
        ValueError: Nếu thiếu camera/khung, sai định dạng calib/pose hoặc mốc thời gian không tăng.
    """
    if scene_dir.exists():
        raise FileExistsError(f"thư mục cảnh đã tồn tại: {scene_dir}")
    if not cameras:
        raise ValueError("cần ít nhất một camera")
    if not frames:
        raise ValueError("cần ít nhất một khung")

    timestamps = [int(frame.timestamp_us) for frame in frames]
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("timestamp_us của các khung phải tăng ngặt")

    poses = [
        _check_matrix4(frame.ego_to_world, f"ego_to_world[{i}]") for i, frame in enumerate(frames)
    ]
    world_from_global = _invert_se3(poses[0]) if normalize_world_to_first_frame else None

    has_lidar = any(
        frame.lidar_bin is not None or frame.lidar_points is not None for frame in frames
    )
    temp_dir = scene_dir.parent / f".convert_{scene_dir.name}"
    shutil.rmtree(temp_dir, ignore_errors=True)
    try:
        subfolders = ["images", "intrinsics", "extrinsics", "ego_pose", "reports"]
        if has_lidar:
            subfolders.append("lidar")
        for folder in subfolders:
            (temp_dir / folder).mkdir(parents=True)

        for index, camera in enumerate(cameras):
            _write_intrinsics(camera, index, temp_dir / "intrinsics")
            extrinsic = _check_matrix4(camera.camera_to_ego, f"camera_to_ego[{camera.camera_id}]")
            (temp_dir / "extrinsics" / f"{index}.txt").write_text(
                _matrix_text(extrinsic), encoding="utf-8"
            )
            if camera.ego_mask is not None:
                (temp_dir / "ego_masks").mkdir(exist_ok=True)
                _place_file(
                    camera.ego_mask,
                    temp_dir / "ego_masks" / f"{camera.camera_id}.png",
                    copy_files=copy_files,
                )

        for frame_index, (frame, pose) in enumerate(zip(frames, poses)):
            if len(frame.images) != len(cameras):
                raise ValueError(
                    f"khung {frame_index} có {len(frame.images)} ảnh, cần {len(cameras)}"
                )
            scene_pose = _matmul4(world_from_global, pose) if world_from_global else pose
            (temp_dir / "ego_pose" / f"{frame_index:03d}.txt").write_text(
                _matrix_text(scene_pose), encoding="utf-8"
            )
            for cam_index, image_path in enumerate(frame.images):
                suffix = image_path.suffix.lower()
                if suffix not in IMAGE_SUFFIXES:
                    raise ValueError(
                        f"ảnh {image_path} có đuôi {suffix!r}, chỉ hỗ trợ {IMAGE_SUFFIXES}"
                    )
                _place_file(
                    image_path,
                    temp_dir / "images" / f"{frame_index:03d}_{cam_index}{suffix}",
                    copy_files=copy_files,
                )
            if has_lidar:
                target_lidar = temp_dir / "lidar" / f"{frame_index:03d}.bin"
                if frame.lidar_bin is not None:
                    _place_file(frame.lidar_bin, target_lidar, copy_files=copy_files)
                elif frame.lidar_points is not None:
                    _write_lidar_points(frame.lidar_points, target_lidar)

        (temp_dir / "frame_ids.txt").write_text(
            "".join(f"{i}\n" for i in range(len(frames))), encoding="utf-8"
        )
        (temp_dir / "timestamps.txt").write_text(
            "".join(f"{ts}\n" for ts in timestamps), encoding="utf-8"
        )
        scene_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(temp_dir), str(scene_dir))
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    manifest = build_manifest(
        scene_dir,
        scene_id=scene_id,
        dataset=DATASET,
        sequence_id=sequence_id,
        camera_ids=[camera.camera_id for camera in cameras],
        converter=CONVERTER,
        lidar_ids=[lidar_id or "LIDAR_TOP"] if has_lidar else [],
        data_license=data_license,
        camera_models=[camera.model for camera in cameras],
        camera_max_angles=[camera.max_angle for camera in cameras],
    )
    files.dump(manifest, scene_dir / "manifest.yaml")
    report = validate_scene(scene_dir, manifest)
    files.dump(report, scene_dir / "reports" / "validation.json")
    return manifest, report


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    """Giải đường dẫn tuyệt đối hoặc tương đối so với thư mục chứa file spec JSON."""
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else (base_dir / path)


def convert_from_spec(
    spec_path: Path,
    workdir: Path,
    *,
    copy_files: bool = False,
) -> tuple[Path, Manifest, ValidationReport]:
    """Đọc file mô tả JSON và xuất cảnh chuẩn vào ``<workdir>/data/<scene_id>/``.

    Args:
        spec_path: Đường dẫn file JSON mô tả cảnh (xem ví dụ ở ``docs/datasets/custom.md``).
        workdir: Thư mục làm việc của drive2sim (chứa ``data/``).
        copy_files: ``True`` để chép ảnh/LiDAR thay vì hard link.

    Returns:
        Bộ ba ``(scene_dir, manifest, validation_report)``.
    """
    base_dir = spec_path.resolve().parent
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    scene_id = str(spec["scene_id"])
    sequence_id = str(spec.get("sequence_id") or scene_id)
    cameras = [
        CameraInput(
            camera_id=str(item["camera_id"]),
            model=str(item["model"]),
            intrinsics=item["intrinsics"],
            camera_to_ego=item["camera_to_ego"],
            max_angle=float(item["max_angle"]) if item.get("max_angle") is not None else None,
            ego_mask=(
                _resolve_path(base_dir, str(item["ego_mask"])) if item.get("ego_mask") else None
            ),
        )
        for item in spec["cameras"]
    ]
    frames = [
        FrameInput(
            timestamp_us=int(item["timestamp_us"]),
            ego_to_world=item["ego_to_world"],
            images=[_resolve_path(base_dir, str(p)) for p in item["images"]],
            lidar_bin=(
                _resolve_path(base_dir, str(item["lidar_bin"])) if item.get("lidar_bin") else None
            ),
            lidar_points=item.get("lidar_points"),
        )
        for item in spec["frames"]
    ]
    scene_dir = workdir / "data" / scene_id
    manifest, report = write_custom_scene(
        scene_dir,
        scene_id=scene_id,
        sequence_id=sequence_id,
        cameras=cameras,
        frames=frames,
        lidar_id=spec.get("lidar_id"),
        data_license=spec.get("data_license"),
        normalize_world_to_first_frame=bool(spec.get("normalize_world_to_first_frame", True)),
        copy_files=copy_files,
    )
    return scene_dir, manifest, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm vào CLI cho ``python -m drive2sim.scripts.convert_custom_scene``."""
    parser = argparse.ArgumentParser(
        description="Chuyển dữ liệu tự thu từ file JSON spec sang thư mục cảnh chuẩn custom."
    )
    parser.add_argument("--spec", type=Path, required=True, help="File JSON mô tả cảnh nguồn.")
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("."),
        help="Thư mục làm việc chứa data/ (mặc định là thư mục hiện tại).",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Chép file ảnh/LiDAR thay vì dùng hard link.",
    )
    args = parser.parse_args(argv)
    scene_dir, manifest, report = convert_from_spec(
        args.spec, args.workdir, copy_files=bool(args.copy)
    )
    print(
        f"Đã ghi cảnh {manifest.scene_id} vào {scene_dir} "
        f"({len(manifest.cameras)} camera, {manifest.timeline.num_frames} khung, "
        f"lỗi={report.summary.errors}, cảnh báo={report.summary.warnings})."
    )
    return 1 if report.summary.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
