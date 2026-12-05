"""Chuyển dữ liệu tự thu, COLMAP, Nerfstudio và bố cục chuẩn sang cảnh chuẩn ``drive2sim``.

File này là lõi tầng ingest cho mọi nguồn ngoài các bộ dataset tích hợp sẵn:
- ``CameraInput``, ``FrameInput``, ``CustomOptions``: kiểu dữ liệu đầu vào.
- ``write_custom_scene``: dựng thư mục cảnh ``data/<scene_id>/`` nguyên tử từ ảnh, calib, pose,
  LiDAR đa định dạng (``.bin/.pcd/.ply/.las/.laz``), mask thân xe và box 3D (tuỳ chọn), rồi sinh
  ``manifest.yaml`` và ``reports/validation.json``.
- ``convert_from_spec``: chuyển cảnh từ file mô tả ``scene_spec.json``.
- ``ingest_colmap``: chuyển trực tiếp thư mục COLMAP (``sparse/0/`` + ảnh).
- ``ingest_nerfstudio``: chuyển trực tiếp thư mục Nerfstudio / Instant-NGP (``transforms.json``).
- ``ingest_canonical``: tiếp nhận thư mục đã ở đúng bố cục chuẩn DriveStudio/drive2sim.

Chạy thuần Python trên ``.venv`` nhẹ (không cần PyTorch hay NumPy; chỉ cần ``laspy`` khi đọc
LiDAR ``.las/.laz``). ``drive2sim/ingest/dispatch.py`` và
``drive2sim/scripts/convert_custom_scene.py`` cùng gọi file này. Xem ARCHITECTURE mục 4.2,
CONTRACTS mục 2 và ``docs/datasets/custom.md``.
"""

import json
import os
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from drive2sim.core import files
from drive2sim.core.schema import Manifest, ValidationReport
from drive2sim.engine.workdir import Workdir
from drive2sim.ingest import custom_boxes
from drive2sim.ingest.drivestudio import IngestError, default_scene_id
from drive2sim.ingest.images import IMAGE_SUFFIXES, read_image_size
from drive2sim.ingest.manifest import build_manifest
from drive2sim.ingest.probe import ProbeReport, map_masks_to_frames, probe_folder
from drive2sim.ingest.readers.boxes import (
    Box3D,
    is_canonical_instances_dir,
    read_generic_boxes_json,
    read_kitti_labels,
    write_instances,
)
from drive2sim.ingest.readers.calib import parse_calib_file
from drive2sim.ingest.readers.colmap import (
    find_colmap_sparse_dir,
    read_colmap_cameras,
    read_colmap_images,
)
from drive2sim.ingest.readers.geometry import (
    Matrix4,
    convert_extrinsics,
    format_matrix4,
    identity_se3,
    invert_se3,
    is_se3,
    mat_mul,
)
from drive2sim.ingest.readers.nerfstudio import find_transforms_json, read_nerfstudio_transforms
from drive2sim.ingest.readers.pointcloud import convert_pointcloud_to_bin, write_lidar_bin
from drive2sim.ingest.readers.poses import parse_pose_directory, parse_timestamps_file
from drive2sim.ingest.validate import validate_scene

DATASET = "custom"
COLMAP_DATASET = "colmap"
CONVERTER = "custom"
CAMERA_MODELS = frozenset({"opencv_pinhole", "ideal_pinhole", "opencv_fisheye", "ftheta"})
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


@dataclass(frozen=True)
class CustomOptions:
    """Tuỳ chọn giải mơ hồ khi ingest thư mục dữ liệu tự thu.

    Attributes:
        extrinsics_direction: Chiều ma trận extrinsics gốc (``"cam_to_ego"`` hoặc
            ``"ego_to_cam"``); ``None`` là giữ theo nhận diện tự động.
        coordinate_convention: Hệ trục camera gốc (``"opencv"``, ``"flu"``, ``"opengl"``);
            ``None`` là giữ theo nhận diện tự động.
        camera_model: Ép mô hình camera khi file calib không ghi nhãn (``"opencv_pinhole"``,
            ``"opencv_fisheye"``); ``None`` là giữ theo nhận diện tự động.
        spec_path: Đường dẫn tường minh tới ``scene_spec.json`` nếu nằm ngoài thư mục nguồn.
    """

    extrinsics_direction: Optional[str] = None
    coordinate_convention: Optional[str] = None
    camera_model: Optional[str] = None
    spec_path: Optional[Path] = None
    role_overrides: Optional[dict[str, str]] = None


@dataclass(frozen=True)
class CameraInput:
    """Mô tả một camera cần ghi vào cảnh chuẩn ``custom``.

    Attributes:
        camera_id: Tên duy nhất của camera (chữ, số, ``_``, ``-``), ví dụ ``front_wide``.
        model: Một trong ``opencv_pinhole``, ``ideal_pinhole``, ``opencv_fisheye``, ``ftheta``.
        intrinsics: Với ``opencv_pinhole``: 9 số ``[fx, fy, cx, cy, k1, k2, p1, p2, k3]``;
            với ``ideal_pinhole``: 4 số ``[fx, fy, cx, cy]``; với ``opencv_fisheye``: 8 số
            ``[fx, fy, cx, cy, k1, k2, k3, k4]``; với ``ftheta``: dict chứa đầy đủ các khoá
            F-theta (CONTRACTS mục 2.1).
        camera_to_ego: Ma trận biến đổi cứng 4×4 từ hệ camera OpenCV sang hệ xe (``cam → ego``).
        shutter: ``"GLOBAL"`` (mặc định) hoặc ``"ROLLING"``.
        max_angle: Góc trường nhìn hợp lệ tối đa (radian) cho camera mắt cá/F-theta; tuỳ chọn.
        ego_mask: Đường dẫn tới ảnh mask thân xe PNG (pixel trắng = che); tuỳ chọn.
    """

    camera_id: str
    model: str
    intrinsics: Union[Sequence[float], dict[str, object]]
    camera_to_ego: Sequence[Sequence[float]]
    shutter: str = "GLOBAL"
    max_angle: Optional[float] = None
    ego_mask: Optional[Path] = None


@dataclass(frozen=True)
class FrameInput:
    """Mô tả một khung thời gian cần ghi vào cảnh chuẩn ``custom``.

    Attributes:
        timestamp_us: Mốc thời gian tính bằng micro-giây (số nguyên dương, tăng ngặt theo khung).
        ego_to_world: Ma trận biến đổi cứng 4×4 từ hệ xe sang hệ thế giới.
        images: Danh sách đường dẫn ảnh theo đúng thứ tự của ``cameras``.
        lidar_bin: Đường dẫn file point cloud (``.bin``, ``.pcd``, ``.ply``, ``.las``, ``.laz``);
            tuỳ chọn, loại trừ lẫn nhau với ``lidar_points``.
        lidar_points: Danh sách điểm ``(x, y, z, intensity)`` trong bộ nhớ để ghi ra ``.bin``;
            tuỳ chọn, loại trừ lẫn nhau với ``lidar_bin``.
        cam_to_world_overrides: Ma trận ``cam → world`` riêng cho từng camera ở khung này (dùng
            khi các camera di chuyển độc lập như COLMAP nhiều camera không đồng bộ); tuỳ chọn.
    """

    timestamp_us: int
    ego_to_world: Sequence[Sequence[float]]
    images: Sequence[Path]
    lidar_bin: Optional[Path] = None
    lidar_points: Optional[Sequence[Sequence[float]]] = None
    cam_to_world_overrides: Optional[Sequence[Sequence[Sequence[float]]]] = None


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


def _write_intrinsics(camera: CameraInput, index: int, out_dir: Path) -> None:
    """Ghi ``intrinsics/<index>.txt`` hoặc ``intrinsics/<index>.json`` theo mô hình camera."""
    if camera.model == "ftheta":
        if not isinstance(camera.intrinsics, dict):
            raise ValueError(f"{camera.camera_id}: ftheta cần dict intrinsics JSON")
        (out_dir / f"{index}.json").write_text(
            json.dumps(camera.intrinsics, indent=2) + "\n", encoding="utf-8"
        )
        return

    if isinstance(camera.intrinsics, dict):
        raise ValueError(f"{camera.camera_id}: {camera.model} cần danh sách số intrinsics")
    values = [float(v) for v in camera.intrinsics]
    expected = {"ideal_pinhole": 4, "opencv_pinhole": 9, "opencv_fisheye": 8}[camera.model]
    if len(values) != expected:
        raise ValueError(
            f"{camera.camera_id}: {camera.model} cần {expected} số intrinsics, nhận {len(values)}"
        )
    (out_dir / f"{index}.txt").write_text(
        "".join(f"{value:.18e}\n" for value in values), encoding="utf-8"
    )


def _sanitize_camera_id(name: str, fallback_index: int) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name).strip("_")
    return cleaned or f"cam_{fallback_index}"


def _write_boxes(
    stage_dir: Path,
    cameras: Sequence[CameraInput],
    frames: Sequence[FrameInput],
    timestamps: Sequence[int],
    inv_pose0: Optional[Matrix4],
    boxes: Optional[Sequence[Box3D]],
    instances_dir: Optional[Path],
    world_from_ego: Sequence[Matrix4],
    camera_to_ego: Sequence[Sequence[Matrix4]],
) -> dict:
    """Ghi ``instances/`` và ``dynamic_masks/`` như converter KITTI-360/PHENIKAA.

    Lớp được chuẩn hoá sang lớp của loader, box chưa có ID được nối thành vật và mặt nạ vật động
    vẽ từ box (``custom_boxes``). Trả số liệu cho ``reports/ingest.json``; ``{}`` khi không có box.

    Raises:
        ValueError: Box cần tracking mà môi trường thiếu ``numpy``/``scipy``.
    """
    dest = stage_dir / "instances"
    if instances_dir is not None and is_canonical_instances_dir(instances_dir):
        info, frame_instances, stats = custom_boxes.normalize_instances(
            *custom_boxes.load_instances(instances_dir)
        )
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "instances_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        (dest / "frame_instances.json").write_text(
            json.dumps(frame_instances, indent=2), encoding="utf-8"
        )
    elif boxes:
        norm_boxes = [
            Box3D(
                b.frame,
                b.track_id,
                b.class_name,
                b.size_lwh,
                mat_mul(inv_pose0, b.obj_to_world) if inv_pose0 is not None else b.obj_to_world,
                b.tracked,
            )
            for b in boxes
        ]
        try:
            prepared, stats = custom_boxes.prepare_boxes(norm_boxes, timestamps)
        except ImportError as error:
            raise ValueError(
                f"box chưa có ID theo dõi cần tracking, thiếu {error.name}: cài "
                '"drive2sim[ingest]" (numpy, scipy) hoặc ghi track_id vào nhãn'
            ) from error
        write_instances(prepared, len(frames), dest)
        info, _ = custom_boxes.load_instances(dest)
    else:
        return {}
    intrinsics = [
        dict(camera.intrinsics)
        if isinstance(camera.intrinsics, dict)
        else [float(v) for v in camera.intrinsics]
        for camera in cameras
    ]
    masks = custom_boxes.write_dynamic_masks(
        stage_dir,
        info,
        [camera.model for camera in cameras],
        intrinsics,
        list(frames[0].images),
        world_from_ego,
        camera_to_ego,
    )
    return {"boxes": stats, "objects": len(info), "dynamic_masks": masks}


def write_custom_scene(
    scene_dir: Path,
    scene_id: str,
    sequence_id: str,
    cameras: Sequence[CameraInput],
    frames: Sequence[FrameInput],
    *,
    dataset: str = DATASET,
    converter: str = CONVERTER,
    lidar_id: str = "LIDAR",
    normalize_pose_to_frame0: bool = True,
    copy_files: bool = False,
    overwrite: bool = False,
    boxes: Optional[Sequence[Box3D]] = None,
    instances_dir: Optional[Path] = None,
) -> tuple[Manifest, ValidationReport]:
    """Dựng thư mục cảnh chuẩn ``data/<scene_id>/`` từ danh sách camera và khung đầu vào.

    Ghi qua thư mục tạm cùng cấp rồi đổi tên nguyên tử để không để lại thư mục cảnh hỏng nếu lỗi
    giữa chừng. Sau khi ghi ảnh, calib, pose, LiDAR (nếu có), box 3D (nếu có) và
    ``timestamps.txt``, hàm gọi ``build_manifest`` và ``validate_scene``.

    Args:
        scene_dir: Đường dẫn thư mục cảnh đích, ví dụ ``<workdir>/data/custom_demo-01``.
        scene_id: Định danh cảnh hợp lệ dạng ``<dataset>_<chuỗi>``.
        sequence_id: Tên chuỗi gốc ghi vào ``manifest.source.sequence_id``.
        cameras: Danh sách ``CameraInput`` (ít nhất 1 camera).
        frames: Danh sách ``FrameInput`` (ít nhất 1 khung, mốc thời gian tăng ngặt).
        dataset: Tên dataset nguồn ghi vào manifest (mặc định ``"custom"``).
        converter: Tên converter ghi vào manifest (mặc định ``"custom"``).
        lidar_id: Tên cảm biến LiDAR ghi vào manifest khi cảnh có LiDAR.
        normalize_pose_to_frame0: ``True`` (khuyến nghị) để đưa pose khung 0 về ma trận đơn vị.
        copy_files: ``True`` để luôn chép ảnh/LiDAR; mặc định ``False`` ưu tiên hard link.
        overwrite: ``True`` để xoá thư mục cảnh cũ nếu đã tồn tại.
        boxes: Danh sách ``Box3D`` (trong hệ world gốc, sẽ được chuẩn hoá cùng pose khung 0).
        instances_dir: Thư mục ``instances/`` chuẩn có sẵn để sao chép nguyên vào cảnh.

    Returns:
        Bộ ``(Manifest, ValidationReport)`` của cảnh vừa ghi.

    Raises:
        FileExistsError: Nếu ``scene_dir`` đã tồn tại và ``overwrite=False``.
        ValueError: Nếu dữ liệu đầu vào thiếu hoặc sai định dạng.
    """
    if not cameras:
        raise ValueError("cần ít nhất một camera")
    if not frames:
        raise ValueError("cần ít nhất một khung")
    for camera in cameras:
        if camera.model not in CAMERA_MODELS:
            raise ValueError(
                f"mô hình camera không hợp lệ {camera.model!r}; hỗ trợ: {sorted(CAMERA_MODELS)}"
            )
        if not is_se3(camera.camera_to_ego):
            raise ValueError(f"{camera.camera_id}: camera_to_ego phải là ma trận SE(3) 4×4 hợp lệ")

    timestamps = [int(frame.timestamp_us) for frame in frames]
    for idx in range(1, len(timestamps)):
        if timestamps[idx] <= timestamps[idx - 1]:
            raise ValueError(
                f"timestamp_us phải tăng ngặt (khung {idx - 1}: {timestamps[idx - 1]} -> "
                f"khung {idx}: {timestamps[idx]})"
            )

    if scene_dir.exists():
        if not overwrite:
            raise FileExistsError(f"cảnh đã tồn tại: {scene_dir} (dùng --overwrite để ghi đè)")
        shutil.rmtree(scene_dir)

    has_lidar = any(
        frame.lidar_bin is not None or frame.lidar_points is not None for frame in frames
    )
    uses_per_frame_ext = any(frame.cam_to_world_overrides is not None for frame in frames)
    inv_pose0 = invert_se3(frames[0].ego_to_world) if normalize_pose_to_frame0 else None

    stage_dir = scene_dir.parent / f".convert_{scene_dir.name}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    for sub in ("images", "intrinsics", "extrinsics", "reports"):
        (stage_dir / sub).mkdir(parents=True, exist_ok=True)
    if not uses_per_frame_ext:
        (stage_dir / "ego_pose").mkdir(parents=True, exist_ok=True)
    if has_lidar:
        (stage_dir / "lidar").mkdir(parents=True, exist_ok=True)

    world_from_ego: list[Matrix4] = []
    camera_to_ego: list[list[Matrix4]] = []
    try:
        for index, camera in enumerate(cameras):
            _write_intrinsics(camera, index, stage_dir / "intrinsics")
            if not uses_per_frame_ext:
                (stage_dir / "extrinsics" / f"{index}.txt").write_text(
                    format_matrix4(camera.camera_to_ego), encoding="utf-8"
                )
            if camera.ego_mask is not None:
                (stage_dir / "ego_masks").mkdir(parents=True, exist_ok=True)
                _place_file(
                    camera.ego_mask,
                    stage_dir / "ego_masks" / f"{camera.camera_id}.png",
                    copy_files,
                )

        for frame_idx, frame in enumerate(frames):
            if len(frame.images) != len(cameras):
                raise ValueError(
                    f"khung {frame_idx}: cần {len(cameras)} ảnh, nhận {len(frame.images)}"
                )
            if not is_se3(frame.ego_to_world):
                raise ValueError(f"khung {frame_idx}: ego_to_world phải là ma trận SE(3) 4×4")
            pose = (
                mat_mul(inv_pose0, frame.ego_to_world)
                if inv_pose0 is not None
                else [[float(v) for v in row] for row in frame.ego_to_world]
            )
            if not uses_per_frame_ext:
                (stage_dir / "ego_pose" / f"{frame_idx:03d}.txt").write_text(
                    format_matrix4(pose), encoding="utf-8"
                )
                world_from_ego.append(pose)
                camera_to_ego.append([camera.camera_to_ego for camera in cameras])
            else:
                overrides = frame.cam_to_world_overrides
                assert overrides is not None
                if len(overrides) != len(cameras):
                    raise ValueError(f"khung {frame_idx}: số cam_to_world_overrides không khớp")
                frame_cameras = []
                for cam_idx, mat in enumerate(overrides):
                    norm_mat = mat_mul(inv_pose0, mat) if inv_pose0 is not None else mat
                    (stage_dir / "extrinsics" / f"{frame_idx:03d}_{cam_idx}.txt").write_text(
                        format_matrix4(norm_mat), encoding="utf-8"
                    )
                    frame_cameras.append(norm_mat)
                # camera → world đã gồm pose xe: mặt nạ vật động coi world là hệ xe
                world_from_ego.append(identity_se3())
                camera_to_ego.append(frame_cameras)

            for cam_idx, img_path in enumerate(frame.images):
                suffix = img_path.suffix.lower()
                if suffix not in IMAGE_SUFFIXES:
                    raise ValueError(
                        f"khung {frame_idx}, camera {cam_idx}: ảnh phải có đuôi "
                        f"{sorted(IMAGE_SUFFIXES)}, nhận {img_path.name!r}"
                    )
                if read_image_size(img_path) is None:
                    raise ValueError(
                        f"khung {frame_idx}, camera {cam_idx}: ảnh bị hỏng hoặc không đọc được "
                        f"header: {img_path}"
                    )
                _place_file(
                    img_path,
                    stage_dir / "images" / f"{frame_idx:03d}_{cam_idx}{suffix}",
                    copy_files,
                )

            if frame.lidar_bin is not None and frame.lidar_points is not None:
                raise ValueError(
                    f"khung {frame_idx}: chỉ đặt một trong lidar_bin hoặc lidar_points"
                )
            if frame.lidar_bin is not None:
                convert_pointcloud_to_bin(
                    frame.lidar_bin, stage_dir / "lidar" / f"{frame_idx:03d}.bin", copy_files
                )
            elif frame.lidar_points is not None:
                write_lidar_bin(frame.lidar_points, stage_dir / "lidar" / f"{frame_idx:03d}.bin")

        box_report = _write_boxes(
            stage_dir,
            cameras,
            frames,
            timestamps,
            inv_pose0,
            boxes,
            instances_dir,
            world_from_ego,
            camera_to_ego,
        )
        if box_report:
            (stage_dir / "reports" / "ingest.json").write_text(
                json.dumps(box_report, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        (stage_dir / "timestamps.txt").write_text(
            "".join(f"{ts}\n" for ts in timestamps), encoding="utf-8"
        )

        manifest = build_manifest(
            stage_dir,
            scene_id=scene_id,
            dataset=dataset,
            sequence_id=sequence_id,
            camera_ids=[c.camera_id for c in cameras],
            converter=converter,
            lidar_ids=[lidar_id] if has_lidar else None,
            camera_models=[c.model for c in cameras],
            camera_max_angles=[c.max_angle for c in cameras],
        )
        files.dump(manifest, stage_dir / "manifest.yaml")
        report = validate_scene(stage_dir, manifest)
        files.dump(report, stage_dir / "reports" / "validation.json")
        scene_dir.parent.mkdir(parents=True, exist_ok=True)
        stage_dir.rename(scene_dir)
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        raise

    return manifest, report


def _resolve_path(raw: str, base_dir: Path) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def convert_from_spec(
    spec_path: Path,
    workdir: Path,
    *,
    scene_id_override: Optional[str] = None,
    copy_files: bool = False,
    overwrite: bool = False,
    options: Optional[CustomOptions] = None,
) -> tuple[Path, Manifest, ValidationReport]:
    """Đọc file mô tả JSON (``scene_spec.json``) và ghi cảnh chuẩn vào ``<workdir>/data/``."""
    spec_path = spec_path.resolve()
    base_dir = spec_path.parent
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("file spec phải là một đối tượng JSON")

    scene_id = str(scene_id_override or data["scene_id"])
    sequence_id = str(data.get("sequence_id") or scene_id.split("_", 1)[-1])
    lidar_id = str(data.get("lidar_id", "LIDAR"))
    normalize = bool(data.get("normalize_pose_to_frame0", True))
    opts = options or CustomOptions()
    direction = opts.extrinsics_direction or str(data.get("extrinsics_direction", "cam_to_ego"))
    convention = opts.coordinate_convention or str(data.get("coordinate_convention", "opencv"))

    cameras: list[CameraInput] = []
    for entry in data.get("cameras", ()):
        model = str(opts.camera_model or entry["model"])
        raw_mat = entry["camera_to_ego"]
        cam_to_ego = convert_extrinsics(raw_mat, direction=direction, convention=convention)
        cameras.append(
            CameraInput(
                camera_id=str(entry["camera_id"]),
                model=model,
                intrinsics=entry["intrinsics"],
                camera_to_ego=cam_to_ego,
                shutter=str(entry.get("shutter", "GLOBAL")),
                max_angle=float(entry["max_angle"])
                if entry.get("max_angle") is not None
                else None,
                ego_mask=_resolve_path(entry["ego_mask"], base_dir)
                if entry.get("ego_mask")
                else None,
            )
        )

    frames: list[FrameInput] = []
    for entry in data.get("frames", ()):
        frames.append(
            FrameInput(
                timestamp_us=int(entry["timestamp_us"]),
                ego_to_world=entry["ego_to_world"],
                images=[_resolve_path(p, base_dir) for p in entry["images"]],
                lidar_bin=_resolve_path(entry["lidar_bin"], base_dir)
                if entry.get("lidar_bin")
                else None,
                lidar_points=entry.get("lidar_points"),
            )
        )

    boxes: Optional[list[Box3D]] = None
    instances_dir: Optional[Path] = None
    if data.get("instances_dir"):
        instances_dir = _resolve_path(str(data["instances_dir"]), base_dir)
    elif data.get("boxes_json"):
        ego_poses = [[[float(v) for v in row] for row in f.ego_to_world] for f in frames]
        boxes = read_generic_boxes_json(
            _resolve_path(str(data["boxes_json"]), base_dir), ego_poses
        )
    elif data.get("kitti_label_dir") and cameras:
        ego_poses = [[[float(v) for v in row] for row in f.ego_to_world] for f in frames]
        boxes = read_kitti_labels(
            _resolve_path(str(data["kitti_label_dir"]), base_dir),
            len(frames),
            ego_poses,
            [[float(v) for v in row] for row in cameras[0].camera_to_ego],
        )

    scene_dir = workdir / "data" / scene_id
    manifest, report = write_custom_scene(
        scene_dir,
        scene_id=scene_id,
        sequence_id=sequence_id,
        cameras=cameras,
        frames=frames,
        lidar_id=lidar_id,
        normalize_pose_to_frame0=normalize,
        copy_files=copy_files,
        overwrite=overwrite,
        boxes=boxes,
        instances_dir=instances_dir,
    )
    return scene_dir, manifest, report


def _resolve_colmap_image(root: Path, name: str) -> Path:
    """Tìm đường dẫn file ảnh thật tương ứng với ``name`` trong COLMAP."""
    for base in (root / "images", root):
        candidate = base / name
        if candidate.is_file():
            return candidate
    raise IngestError(f"không thấy ảnh COLMAP: {name} trong {root}")


def ingest_colmap(
    raw_dir: Path,
    workdir: Workdir,
    sequence: Optional[str] = None,
    *,
    scene_id: Optional[str] = None,
    copy_files: bool = False,
) -> Path:
    """Ingest thư mục COLMAP (``sparse/0/`` + ``images/``) sang cảnh chuẩn ``drive2sim``."""
    sparse_dir = find_colmap_sparse_dir(raw_dir)
    if sparse_dir is None:
        raise IngestError(f"không thấy sparse/0/cameras.{{bin,txt}} trong {raw_dir}")
    colmap_cams = read_colmap_cameras(sparse_dir)
    colmap_imgs = read_colmap_images(sparse_dir)
    if not colmap_cams or not colmap_imgs:
        raise IngestError(f"thư mục COLMAP {raw_dir} không có camera hoặc ảnh hợp lệ")

    seq_name = sequence or raw_dir.name
    target_id = scene_id or default_scene_id(COLMAP_DATASET, seq_name)

    # Nhóm ảnh theo camera_id của COLMAP. Nếu có nhiều camera với cùng số ảnh (rig nhiều cam),
    # ghép theo chỉ số khung; nếu chỉ 1 camera (hoặc mỗi cam khác số ảnh), chọn camera nhiều ảnh
    # nhất hoặc gom theo camera duy nhất.
    by_cam: dict[int, list] = {}
    for img in colmap_imgs:
        by_cam.setdefault(img.camera_id, []).append(img)
    ordered_cam_ids = sorted(by_cam)
    counts = {len(by_cam[cid]) for cid in ordered_cam_ids}
    if len(counts) > 1:
        # Khác số khung giữa các camera: lấy tập khung chung dài nhất từ camera nhiều ảnh nhất
        best = max(ordered_cam_ids, key=lambda cid: len(by_cam[cid]))
        ordered_cam_ids = [best]

    num_frames = len(by_cam[ordered_cam_ids[0]])
    cameras: list[CameraInput] = []
    for cid in ordered_cam_ids:
        cam = colmap_cams[cid]
        cameras.append(
            CameraInput(
                camera_id=f"cam_{cid}",
                model=cam.model,
                intrinsics=cam.intrinsics,
                camera_to_ego=identity_se3(),
            )
        )

    frames: list[FrameInput] = []
    multi_cam = len(ordered_cam_ids) > 1
    for frame_idx in range(num_frames):
        frame_imgs = [by_cam[cid][frame_idx] for cid in ordered_cam_ids]
        img_paths = [_resolve_colmap_image(raw_dir, item.name) for item in frame_imgs]
        ego_pose = frame_imgs[0].cam_to_world
        overrides = [item.cam_to_world for item in frame_imgs] if multi_cam else None
        frames.append(
            FrameInput(
                timestamp_us=1_000_000 + frame_idx * 100_000,
                ego_to_world=ego_pose,
                images=img_paths,
                cam_to_world_overrides=overrides,
            )
        )

    scene_dir = workdir.scene_dir(target_id)
    write_custom_scene(
        scene_dir,
        scene_id=target_id,
        sequence_id=seq_name,
        cameras=cameras,
        frames=frames,
        dataset=COLMAP_DATASET,
        converter="colmap",
        normalize_pose_to_frame0=True,
        copy_files=copy_files,
    )
    return scene_dir


def ingest_nerfstudio(
    raw_dir: Path,
    workdir: Workdir,
    sequence: Optional[str] = None,
    *,
    scene_id: Optional[str] = None,
    copy_files: bool = False,
) -> Path:
    """Ingest thư mục Nerfstudio / Instant-NGP (``transforms.json``) sang cảnh chuẩn."""
    transforms_path = find_transforms_json(raw_dir)
    if transforms_path is None:
        raise IngestError(f"không thấy transforms.json hợp lệ trong {raw_dir}")
    ns_frames = read_nerfstudio_transforms(transforms_path)
    seq_name = sequence or raw_dir.name
    target_id = scene_id or default_scene_id(DATASET, seq_name)

    by_cam: dict[str, list] = {}
    for item in ns_frames:
        by_cam.setdefault(item.camera_id, []).append(item)
    ordered_cams = sorted(by_cam)
    counts = {len(by_cam[c]) for c in ordered_cams}
    if len(counts) > 1:
        best = max(ordered_cams, key=lambda c: len(by_cam[c]))
        ordered_cams = [best]

    cameras = [
        CameraInput(
            camera_id=_sanitize_camera_id(cid, idx),
            model=by_cam[cid][0].model,
            intrinsics=by_cam[cid][0].intrinsics,
            camera_to_ego=identity_se3(),
        )
        for idx, cid in enumerate(ordered_cams)
    ]
    num_frames = len(by_cam[ordered_cams[0]])
    multi_cam = len(ordered_cams) > 1
    frames: list[FrameInput] = []
    for frame_idx in range(num_frames):
        items = [by_cam[cid][frame_idx] for cid in ordered_cams]
        ts = items[0].timestamp_us
        if ts is None or (frames and ts <= frames[-1].timestamp_us):
            ts = (frames[-1].timestamp_us + 100_000) if frames else 1_000_000
        frames.append(
            FrameInput(
                timestamp_us=ts,
                ego_to_world=items[0].cam_to_world,
                images=[item.image_path for item in items],
                cam_to_world_overrides=[item.cam_to_world for item in items]
                if multi_cam
                else None,
            )
        )

    scene_dir = workdir.scene_dir(target_id)
    write_custom_scene(
        scene_dir,
        scene_id=target_id,
        sequence_id=seq_name,
        cameras=cameras,
        frames=frames,
        dataset=DATASET,
        converter="nerfstudio",
        normalize_pose_to_frame0=True,
        copy_files=copy_files,
    )
    return scene_dir


def is_canonical_scene_dir(raw_dir: Path) -> bool:
    """Kiểm tra ``raw_dir`` đã ở bố cục chuẩn DriveStudio/drive2sim chưa."""
    return (
        (raw_dir / "images").is_dir()
        and (raw_dir / "intrinsics").is_dir()
        and (raw_dir / "extrinsics").is_dir()
        and any(p.suffix.lower() in IMAGE_SUFFIXES for p in (raw_dir / "images").iterdir())
    )


def ingest_canonical(
    raw_dir: Path,
    workdir: Workdir,
    sequence: Optional[str] = None,
    *,
    scene_id: Optional[str] = None,
    copy_files: bool = False,
    instances_dir: Optional[Path] = None,
    sky_masks_dir: Optional[Path] = None,
    dynamic_masks_dir: Optional[Path] = None,
    smpl_dir: Optional[Path] = None,
    road_source: Optional[Path] = None,
) -> Path:
    """Tiếp nhận thư mục đã ở bố cục chuẩn (``images/``, ``intrinsics/``, ``extrinsics/``).

    Args:
        raw_dir: Thư mục nguồn ở bố cục chuẩn.
        workdir: Thư mục làm việc.
        sequence: Tên chuỗi; mặc định là tên thư mục.
        scene_id: Định danh cảnh; mặc định ``custom_<sequence>``.
        copy_files: ``True`` để chép file thay vì hard-link.
        instances_dir: Thư mục ``instances/`` chuẩn người dùng chọn; thay cho ``instances/`` gốc.
        sky_masks_dir: Thư mục mask bầu trời (đã đặt tên chuẩn ``<khung>_<camera>``).
        dynamic_masks_dir: Thư mục mask vật động (đặt tên chuẩn, có thể có ``all/``...).
        smpl_dir: File hoặc thư mục SMPL, chép vào ``humanpose/``.
        road_source: File hoặc thư mục bản đồ đường, chép vào ``road/``.
    """
    seq_name = sequence or raw_dir.name
    target_id = scene_id or default_scene_id(DATASET, seq_name)
    scene_dir = workdir.scene_dir(target_id)
    if scene_dir.exists():
        raise IngestError(f"cảnh đã tồn tại: {scene_dir}")

    # Xác định chỉ số camera từ intrinsics/
    intr_dir = raw_dir / "intrinsics"
    cam_indices = sorted(
        {int(p.stem) for p in intr_dir.iterdir() if p.is_file() and p.stem.isdigit()}
    )
    if not cam_indices:
        raise IngestError(f"không thấy intrinsics/<chỉ_số>.{{txt,json}} trong {raw_dir}")

    camera_ids: list[str] = []
    camera_models: dict[str, str] = {}
    if (raw_dir / "manifest.yaml").is_file():
        old_manifest = files.load(raw_dir / "manifest.yaml", Manifest)
        camera_ids = [c.camera_id for c in old_manifest.cameras]
        camera_models = {c.camera_id: c.model for c in old_manifest.cameras}
    else:
        for idx in cam_indices:
            cid = f"cam_{idx}"
            camera_ids.append(cid)
            json_path = intr_dir / f"{idx}.json"
            txt_path = intr_dir / f"{idx}.txt"
            if json_path.is_file():
                camera_models[cid] = "ftheta"
            elif txt_path.is_file():
                parsed, _ = parse_calib_file(txt_path)
                camera_models[cid] = parsed[0].model if parsed else "opencv_pinhole"
            else:
                camera_models[cid] = "opencv_pinhole"

    stage_dir = scene_dir.parent / f".convert_{scene_dir.name}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    try:
        for sub in (
            "images",
            "intrinsics",
            "extrinsics",
            "ego_pose",
            "lidar",
            "instances",
            "ego_masks",
        ):
            src = (
                instances_dir
                if sub == "instances" and instances_dir is not None
                else raw_dir / sub
            )
            if not src.is_dir():
                continue
            dst = stage_dir / sub
            dst.mkdir(parents=True, exist_ok=True)
            for item in sorted(src.iterdir()):
                if item.is_file():
                    _place_file(item, dst / item.name, copy_files)
        _copy_optional_aux(
            stage_dir,
            sky_masks_dir=sky_masks_dir,
            dynamic_masks_dir=dynamic_masks_dir,
            smpl_dir=smpl_dir,
            road_source=road_source,
            copy_files=copy_files,
        )
        (stage_dir / "reports").mkdir(exist_ok=True)

        ts_src = raw_dir / "timestamps.txt"
        if ts_src.is_file() and parse_timestamps_file(ts_src) is not None:
            _place_file(ts_src, stage_dir / "timestamps.txt", copy_files)
        else:
            # Nếu chưa có timestamps.txt, sinh mốc danh định 10 Hz theo số khung ảnh camera 0
            pose_parsed = (
                parse_pose_directory(raw_dir / "ego_pose")
                if (raw_dir / "ego_pose").is_dir()
                else None
            )
            count = (
                len(pose_parsed.poses)
                if pose_parsed and pose_parsed.poses
                else len(
                    [
                        p
                        for p in (raw_dir / "images").glob("*_0.*")
                        if p.suffix.lower() in IMAGE_SUFFIXES
                    ]
                )
            )
            (stage_dir / "timestamps.txt").write_text(
                "".join(f"{1_000_000 + i * 100_000}\n" for i in range(max(1, count))),
                encoding="utf-8",
            )

        has_lidar = (stage_dir / "lidar").is_dir() and any((stage_dir / "lidar").glob("*.bin"))
        manifest = build_manifest(
            stage_dir,
            scene_id=target_id,
            dataset=DATASET,
            sequence_id=seq_name,
            camera_ids=camera_ids,
            converter=CONVERTER,
            lidar_ids=["LIDAR"] if has_lidar else None,
            camera_models=[camera_models[cid] for cid in camera_ids],
        )
        files.dump(manifest, stage_dir / "manifest.yaml")
        report = validate_scene(stage_dir, manifest)
        files.dump(report, stage_dir / "reports" / "validation.json")
        scene_dir.parent.mkdir(parents=True, exist_ok=True)
        stage_dir.rename(scene_dir)
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        raise
    return scene_dir


def _copy_tree_files(source: Path, dest: Path, copy_files: bool) -> None:
    """Chép hoặc hard-link mọi file từ ``source`` (file hoặc cây thư mục) sang ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        _place_file(source, dest / source.name, copy_files)
        return
    for item in sorted(source.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(source)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        _place_file(item, target, copy_files)


def _copy_optional_aux(
    scene_dir: Path,
    *,
    sky_masks_dir: Optional[Path] = None,
    dynamic_masks_dir: Optional[Path] = None,
    smpl_dir: Optional[Path] = None,
    road_source: Optional[Path] = None,
    copy_files: bool = False,
) -> None:
    """Chép các lớp phụ trợ có sẵn hoặc do người dùng chọn thủ công vào thư mục cảnh."""
    mapping = (
        (sky_masks_dir, scene_dir / "sky_masks"),
        (dynamic_masks_dir, scene_dir / "dynamic_masks"),
        (smpl_dir, scene_dir / "humanpose"),
        (road_source, scene_dir / "road"),
    )
    for src, dst in mapping:
        if src is None or not src.exists() or dst.exists():
            continue
        _copy_tree_files(src, dst, copy_files)


def unresolved_ambiguities(
    probe: ProbeReport, options: Optional[CustomOptions] = None
) -> list[dict[str, object]]:
    """Trả các điểm mơ hồ trong ``probe`` mà ``options`` của người dùng chưa xác nhận."""
    opts = options or CustomOptions()
    provided = {
        "extrinsics_direction": opts.extrinsics_direction,
        "coordinate_convention": opts.coordinate_convention,
        "camera_model": opts.camera_model,
    }
    return [amb.to_dict() for amb in probe.ambiguities if not provided.get(amb.field)]


def ingest_custom(
    raw_dir: Path,
    workdir: Workdir,
    sequence: Optional[str] = None,
    *,
    scene_id: Optional[str] = None,
    options: Optional[CustomOptions] = None,
    probe: Optional[ProbeReport] = None,
    copy_files: bool = False,
) -> Path:
    """Ingest tự động một thư mục dữ liệu lạ dựa trên ``probe_folder`` và ``CustomOptions``.

    Tự chọn đường chuyển đổi phù hợp:
    - ``spec_path`` tường minh hoặc ``scene_spec.json`` → ``convert_from_spec``
    - ``colmap`` → ``ingest_colmap``
    - ``nerfstudio`` → ``ingest_nerfstudio``
    - ``canonical`` → ``ingest_canonical``
    - ``unstructured`` → dựng ``CameraInput`` + ``FrameInput`` từ nhóm file đã phân loại và gọi
      ``write_custom_scene``.

    Raises:
        IngestError: Nếu thiếu dữ liệu tối thiểu, còn điểm mơ hồ chưa xác nhận, hoặc ghi lỗi.
    """
    opts = options or CustomOptions()
    seq_name = sequence or raw_dir.name
    target_id = scene_id or default_scene_id(DATASET, seq_name)

    if opts.spec_path is not None:
        scene_dir, _, _ = convert_from_spec(
            opts.spec_path,
            workdir.root,
            scene_id_override=target_id,
            copy_files=copy_files,
            options=opts,
        )
        return scene_dir

    report = (
        probe if probe is not None else probe_folder(raw_dir, role_overrides=opts.role_overrides)
    )
    if report.status == "insufficient":
        detail = "; ".join(report.missing or report.errors or ["không đủ dữ liệu tối thiểu"])
        raise IngestError(f"không thể ingest {raw_dir}: {detail}")

    if report.kind == "scene_spec" and report.spec_path is not None:
        scene_dir, _, _ = convert_from_spec(
            report.spec_path,
            workdir.root,
            scene_id_override=target_id,
            copy_files=copy_files,
            options=opts,
        )
        return scene_dir
    if report.kind == "colmap":
        return ingest_colmap(raw_dir, workdir, seq_name, scene_id=scene_id, copy_files=copy_files)
    if report.kind == "nerfstudio":
        return ingest_nerfstudio(
            raw_dir, workdir, seq_name, scene_id=target_id, copy_files=copy_files
        )
    if report.kind == "canonical":
        return ingest_canonical(
            raw_dir,
            workdir,
            seq_name,
            scene_id=target_id,
            copy_files=copy_files,
            instances_dir=report.boxes_source if report.boxes_kind == "canonical" else None,
            sky_masks_dir=report.sky_masks_dir,
            dynamic_masks_dir=report.dynamic_masks_dir,
            smpl_dir=report.smpl_dir,
            road_source=report.road_source,
        )

    pending = unresolved_ambiguities(report, opts)
    if pending:
        desc = "; ".join(f"{item['field']} ({'/'.join(item['choices'])})" for item in pending)  # type: ignore[arg-type]
        raise IngestError(f"cần xác nhận quy ước trước khi convert: {desc}")

    if not report.matched_cameras or report.poses is None or report.num_frames < 1:
        raise IngestError(f"không gom đủ camera và pose từ {raw_dir}")

    cameras: list[CameraInput] = []
    for idx, matched in enumerate(report.matched_cameras):
        direction = opts.extrinsics_direction or matched.extrinsics.direction
        convention = opts.coordinate_convention or matched.extrinsics.convention
        cam_to_ego = convert_extrinsics(
            matched.extrinsics.matrix, direction=direction, convention=convention
        )
        model = opts.camera_model or matched.intrinsics.model
        intr_vals = matched.intrinsics.values
        if model == "opencv_fisheye" and isinstance(intr_vals, list) and len(intr_vals) == 9:
            intr_vals = intr_vals[:8]
        elif model == "opencv_pinhole" and isinstance(intr_vals, list) and len(intr_vals) == 8:
            intr_vals = [*intr_vals, 0.0]
        cameras.append(
            CameraInput(
                camera_id=_sanitize_camera_id(matched.camera_id, idx),
                model=model,
                intrinsics=intr_vals,
                camera_to_ego=cam_to_ego,
                max_angle=matched.intrinsics.max_angle,
                ego_mask=matched.ego_mask,
            )
        )

    timestamps = report.timestamps_us
    if not timestamps or len(timestamps) < report.num_frames:
        timestamps = [1_000_000 + i * 100_000 for i in range(report.num_frames)]

    ego_poses = report.poses.poses[: report.num_frames]
    frames = [
        FrameInput(
            timestamp_us=timestamps[frame_idx],
            ego_to_world=ego_poses[frame_idx],
            images=[m.image_files[frame_idx] for m in report.matched_cameras],
            lidar_bin=report.lidar_files[frame_idx] if report.lidar_files else None,
        )
        for frame_idx in range(report.num_frames)
    ]

    boxes: Optional[list[Box3D]] = None
    instances_dir: Optional[Path] = None
    if report.boxes_source is not None:
        if report.boxes_kind == "canonical":
            instances_dir = report.boxes_source
        elif report.boxes_kind == "kitti":
            boxes = read_kitti_labels(
                report.boxes_source,
                report.num_frames,
                ego_poses,
                [[float(v) for v in row] for row in cameras[0].camera_to_ego],
            )
        elif report.boxes_kind == "json":
            boxes = read_generic_boxes_json(report.boxes_source, ego_poses)

    scene_dir = workdir.scene_dir(target_id)
    write_custom_scene(
        scene_dir,
        scene_id=target_id,
        sequence_id=seq_name,
        cameras=cameras,
        frames=frames,
        dataset=DATASET,
        converter=CONVERTER,
        normalize_pose_to_frame0=True,
        copy_files=copy_files,
        boxes=boxes,
        instances_dir=instances_dir,
    )
    # Mask của nguồn tự do mang bố cục gốc: đặt lại tên chuẩn <khung>_<camera>.png theo camera và
    # khung vừa ghi. Box 3D đã chiếu dynamic_masks/ thì giữ bản chiếu.
    for name, mask_dir, grouped in (
        ("sky_masks", report.sky_masks_dir, False),
        ("dynamic_masks", report.dynamic_masks_dir, True),
    ):
        dest = scene_dir / name
        if mask_dir is None or dest.exists():
            continue
        mapped = map_masks_to_frames(mask_dir, report.matched_cameras, report.num_frames, grouped)
        for rel, src in mapped.items():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            _place_file(src, dest / rel, copy_files)
    _copy_optional_aux(
        scene_dir,
        smpl_dir=report.smpl_dir,
        road_source=report.road_source,
        copy_files=copy_files,
    )
    return scene_dir
