"""Bảng kiểm 12 vai trò dữ liệu chuẩn và kiểm định đường dẫn bổ sung khi nạp cảnh.

File này chứa:
- ``CHECKLIST_ROLES``: danh sách cố định 12 vai trò dữ liệu mà ``drive2sim`` hỗ trợ (từ ảnh,
  calib, pose bắt buộc cho tới LiDAR, mask, box 3D, SMPL và bản đồ đường).
- ``ChecklistItem``: một dòng trạng thái (``ok`` / ``missing`` / ``invalid``) kèm ghi chú tính
  năng tự sinh (``auto_hint``) khi còn thiếu.
- ``OverrideValidation`` và ``validate_role_override``: đọc và kiểm định một file hoặc thư mục
  mà người dùng chọn thủ công cho bất kỳ vai trò nào, để nối vào danh sách nếu dùng được hoặc
  báo lỗi rõ nếu không hợp lệ.
- ``detect_optional_dirs``: nhận diện thêm các thư mục tuỳ chọn có sẵn (``sky_masks``,
  ``dynamic_masks``, ``humanpose``/``smpl``, ``road``/``*.xodr``).
- ``build_checklist``: ghép trạng thái phát hiện tự động và lựa chọn thủ công thành bảng kiểm
  đủ 12 mục cho CLI và Studio.

Được gọi bởi ``drive2sim/ingest/probe.py`` khi xem trước thư mục nguồn và khi kiểm tra lại sau
lúc người dùng chọn bổ sung file/thư mục. Xem ARCHITECTURE mục 4.2, CONTRACTS mục 11.1.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from drive2sim.ingest.images import IMAGE_SUFFIXES, read_image_size
from drive2sim.ingest.readers.boxes import (
    is_canonical_instances_dir,
    looks_like_boxes_json,
    looks_like_kitti_label_dir,
)
from drive2sim.ingest.readers.calib import CALIB_SUFFIXES, parse_calib_file
from drive2sim.ingest.readers.geometry import natural_sort_key
from drive2sim.ingest.readers.pointcloud import POINTCLOUD_SUFFIXES, inspect_pointcloud
from drive2sim.ingest.readers.poses import (
    parse_pose_directory,
    parse_pose_file,
    parse_timestamps_file,
)

CHECKLIST_ROLES: tuple[str, ...] = (
    "images",
    "intrinsics",
    "extrinsics",
    "ego_pose",
    "timestamps",
    "lidar",
    "ego_masks",
    "sky_masks",
    "instances",
    "dynamic_masks",
    "smpl",
    "road",
)

# Mỗi vai trò: (loại đường dẫn cho phép khi chọn thủ công, ghi chú tính năng tự sinh khi thiếu).
CHECKLIST_META: dict[str, tuple[str, Optional[str]]] = {
    "images": (
        "dir",
        None,
    ),
    "intrinsics": (
        "any",
        "Chưa có calib: chạy COLMAP ở ngoài rồi nạp trực tiếp thư mục COLMAP.",
    ),
    "extrinsics": (
        "any",
        "1 camera: tự đặt đơn vị (cam = ego); nhiều camera chưa có calib thì dùng COLMAP.",
    ),
    "ego_pose": (
        "any",
        "Ước lượng pose trước ingest bằng COLMAP (CPU, cần pycolmap và calibration).",
    ),
    "timestamps": (
        "file",
        "Tự sinh mốc thời gian danh định 10 Hz khi nạp cảnh nếu không có file gốc.",
    ),
    "lidar": (
        "dir",
        "Dùng phương pháp thuần ảnh (MCGS); Ước lượng độ sâu tự động (init.depth) sắp có.",
    ),
    "ego_masks": (
        "dir",
        "Tạo tự động sau khi nạp cảnh tại trang Cảnh → Chuẩn bị dữ liệu → Mask thân xe (SAM2.1).",
    ),
    "sky_masks": (
        "dir",
        "Tạo tự động ở bước Chuẩn bị dữ liệu / Chạy bằng Tách bầu trời (prep.masks_segformer).",
    ),
    "instances": (
        "any",
        "Tự động gán nhãn 3D (prep.autolabel) sắp có; hiện cần nạp kèm box 3D.",
    ),
    "dynamic_masks": (
        "dir",
        "Tự động chiếu từ box 3D khi nạp cảnh nếu có box; Tự động gán nhãn 3D sắp có.",
    ),
    "smpl": (
        "dir",
        "Tạo tự động ở bước Chuẩn bị dữ liệu / Chạy bằng Ước lượng dáng người SMPL (prep.smpl) "
        "khi cảnh có nhãn người.",
    ),
    "road": (
        "any",
        "Bản đồ đường / OpenDRIVE tự động (prep.road) sắp có.",
    ),
}

HINT_KEY_PREFIX = "ingest.probe.hint."

_SMPL_SUFFIXES = frozenset({".pkl", ".npz", ".json"})
_ROAD_SUFFIXES = frozenset({".xodr", ".json", ".geojson", ".osm"})


@dataclass
class ChecklistItem:
    """Một mục trong bảng kiểm 12 vai trò dữ liệu chuẩn của ``drive2sim``.

    Attributes:
        role: Tên vai trò trong ``CHECKLIST_ROLES``.
        required: ``True`` nếu bắt buộc phải có mới nạp được cảnh.
        status: ``"ok"`` (dùng được) | ``"missing"`` (chưa có) | ``"invalid"`` (có nhưng lỗi).
        path: Đường dẫn tương đối (hoặc tuyệt đối nếu nằm ngoài thư mục nguồn); ``None`` khi thiếu.
        detail: Tóm tắt số lượng / định dạng hoặc mô tả lỗi cụ thể.
        can_override: Cho phép người dùng chọn file/thư mục thủ công để kiểm tra lại.
        override_kind: ``"dir"`` | ``"file"`` | ``"any"`` để trình duyệt biết nên cho chọn gì.
        auto_hint: Ghi chú tính năng và bước có thể tạo tự động sau khi nạp (khi thiếu/lỗi).
        auto_hint_key: Khoá i18n của ``auto_hint`` để Studio hiện đúng ngôn ngữ.
        overridden: ``True`` nếu đường dẫn này do người dùng chỉ định thủ công.
    """

    role: str
    required: bool
    status: str
    path: Optional[str] = None
    detail: str = ""
    can_override: bool = True
    override_kind: str = "any"
    auto_hint: Optional[str] = None
    auto_hint_key: Optional[str] = None
    overridden: bool = False

    def to_dict(self) -> dict[str, object]:
        """Chuyển sang dict JSON cho CLI và Studio API."""
        return {
            "role": self.role,
            "required": self.required,
            "status": self.status,
            "path": self.path,
            "detail": self.detail,
            "can_override": self.can_override,
            "override_kind": self.override_kind,
            "auto_hint": self.auto_hint,
            "auto_hint_key": self.auto_hint_key,
            "overridden": self.overridden,
        }


@dataclass
class OverrideValidation:
    """Kết quả đọc và kiểm định một đường dẫn người dùng chọn thủ công cho một vai trò.

    Attributes:
        role: Vai trò được gắn.
        path: Đường dẫn đã phân giải trên đĩa.
        display_path: Đường dẫn hiển thị gọn (tương đối nếu nằm trong ``root``).
        valid: ``True`` nếu đọc được và đủ điều kiện nối vào dữ liệu cảnh.
        detail: Tóm tắt nội dung khi hợp lệ, hoặc lý do khi lỗi.
        error: Thông báo lỗi cụ thể khi ``valid=False``.
        count: Số mục/file hợp lệ đọc được.
        payload: Dữ liệu đã đọc (kiểu phụ thuộc ``role``) để ``probe_folder`` nối vào báo cáo.
    """

    role: str
    path: Path
    display_path: str
    valid: bool
    detail: str
    error: Optional[str] = None
    count: int = 0
    payload: object = None


def _rel_display(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix() or "."
    except ValueError:
        return str(path)


def _sample(paths: list[Path], limit: int = 64) -> list[Path]:
    if len(paths) <= limit:
        return paths
    step = (len(paths) - 1) / (limit - 1)
    return [paths[round(i * step)] for i in range(limit)]


def _collect_images_in_dir(directory: Path) -> list[Path]:
    """Liệt kê ảnh trong ``directory`` (trực tiếp hoặc trong các thư mục con cấp 1)."""
    direct = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: natural_sort_key(p.name),
    )
    if direct:
        return direct
    nested: list[Path] = []
    for sub in sorted(
        (p for p in directory.iterdir() if p.is_dir()), key=lambda p: p.name.lower()
    ):
        nested.extend(
            sorted(
                (p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                key=lambda p: natural_sort_key(p.name),
            )
        )
    return nested


def _validate_images_override(root: Path, candidate: Path, display: str) -> OverrideValidation:
    if not candidate.is_dir():
        return OverrideValidation(
            "images",
            candidate,
            display,
            False,
            "cần chọn thư mục chứa ảnh camera",
            error="cần chọn thư mục chứa ảnh (.png/.jpg/.jpeg)",
        )
    direct = sorted(
        (p for p in candidate.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: natural_sort_key(p.name),
    )
    dir_map: dict[Path, list[Path]] = {}
    if direct:
        dir_map[candidate] = direct
    else:
        for sub in sorted(
            (p for p in candidate.iterdir() if p.is_dir() and not p.name.startswith(".")),
            key=lambda p: p.name.lower(),
        ):
            imgs = sorted(
                (p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                key=lambda p: natural_sort_key(p.name),
            )
            if imgs:
                dir_map[sub] = imgs
    if not dir_map:
        return OverrideValidation(
            "images",
            candidate,
            display,
            False,
            "không thấy file ảnh hợp lệ trong thư mục",
            error="thư mục không chứa file ảnh (.png/.jpg/.jpeg)",
        )
    total = 0
    for imgs in dir_map.values():
        total += len(imgs)
        for sample in _sample(imgs, 32):
            if read_image_size(sample) is None:
                msg = f"ảnh hỏng hoặc không đọc được header: {sample.name}"
                return OverrideValidation("images", candidate, display, False, msg, error=msg)
    return OverrideValidation(
        "images",
        candidate,
        display,
        True,
        f"{total} ảnh trong {len(dir_map)} thư mục",
        count=total,
        payload=dir_map,
    )


def _validate_calib_override(
    root: Path, role: str, candidate: Path, display: str
) -> OverrideValidation:
    targets: list[Path] = []
    if candidate.is_file():
        targets = [candidate]
    elif candidate.is_dir():
        targets = sorted(
            (
                p
                for p in candidate.iterdir()
                if p.is_file()
                and (p.suffix.lower() in CALIB_SUFFIXES or p.suffix.lower() == ".csv")
            ),
            key=lambda p: natural_sort_key(p.name),
        )
    if not targets:
        msg = f"không thấy file calib (.json/.yaml/.txt) ở {display}"
        return OverrideValidation(role, candidate, display, False, msg, error=msg)

    parsed_items: list[tuple[Path, object]] = []
    for item in targets:
        intr_found, ext_found = parse_calib_file(item)
        if role == "intrinsics":
            for intr in intr_found:
                parsed_items.append((item, intr))
        else:
            for ext in ext_found:
                parsed_items.append((item, ext))
    if not parsed_items:
        label = (
            "thông số nội tại (intrinsics)"
            if role == "intrinsics"
            else "ma trận SE(3) (extrinsics)"
        )
        msg = f"không đọc được {label} từ {display}"
        return OverrideValidation(role, candidate, display, False, msg, error=msg)

    if role == "intrinsics":
        models = ", ".join(getattr(obj, "model", "?") for _, obj in parsed_items)
        detail = f"{len(parsed_items)} camera ({models})"
    else:
        detail = f"{len(parsed_items)} ma trận SE(3)"
    return OverrideValidation(
        role, candidate, display, True, detail, count=len(parsed_items), payload=parsed_items
    )


def _validate_pose_override(candidate: Path, display: str) -> OverrideValidation:
    parsed = parse_pose_directory(candidate) if candidate.is_dir() else parse_pose_file(candidate)
    if parsed is None:
        msg = f"không nhận diện được định dạng pose ở {display}"
        return OverrideValidation("ego_pose", candidate, display, False, msg, error=msg)
    if parsed.error:
        return OverrideValidation(
            "ego_pose", candidate, display, False, parsed.error, error=parsed.error
        )
    return OverrideValidation(
        "ego_pose",
        candidate,
        display,
        True,
        f"{parsed.format} ({len(parsed.poses)} khung)",
        count=len(parsed.poses),
        payload=parsed,
    )


def _validate_timestamps_override(candidate: Path, display: str) -> OverrideValidation:
    if not candidate.is_file():
        msg = "cần chọn một file mốc thời gian (.txt/.csv)"
        return OverrideValidation("timestamps", candidate, display, False, msg, error=msg)
    parsed = parse_timestamps_file(candidate)
    if not parsed:
        msg = f"không đọc được danh sách mốc thời gian hợp lệ từ {candidate.name}"
        return OverrideValidation("timestamps", candidate, display, False, msg, error=msg)
    return OverrideValidation(
        "timestamps",
        candidate,
        display,
        True,
        f"{len(parsed)} mốc thời gian",
        count=len(parsed),
        payload=parsed,
    )


def _validate_lidar_override(candidate: Path, display: str) -> OverrideValidation:
    if not candidate.is_dir():
        msg = "cần chọn thư mục chứa các file LiDAR (.bin/.pcd/.ply/.las/.laz)"
        return OverrideValidation("lidar", candidate, display, False, msg, error=msg)
    pc_files = sorted(
        (
            p
            for p in candidate.iterdir()
            if p.is_file() and p.suffix.lower() in POINTCLOUD_SUFFIXES
        ),
        key=lambda p: natural_sort_key(p.name),
    )
    if not pc_files:
        msg = "thư mục không có file point cloud (.bin/.pcd/.ply/.las/.laz)"
        return OverrideValidation("lidar", candidate, display, False, msg, error=msg)
    sample_info = [inspect_pointcloud(p) for p in _sample(pc_files, 3)]
    bad = [info.error for info in sample_info if not info.valid and info.error]
    if bad:
        return OverrideValidation("lidar", candidate, display, False, bad[0], error=bad[0])
    fmt = sample_info[0].format
    pts = sample_info[0].num_points
    return OverrideValidation(
        "lidar",
        candidate,
        display,
        True,
        f"{len(pc_files)} file .{fmt} (~{pts} điểm/khung)",
        count=len(pc_files),
        payload=pc_files,
    )


def _validate_image_mask_override(
    role: str, candidate: Path, display: str, allow_single_file: bool
) -> OverrideValidation:
    if candidate.is_file() and allow_single_file:
        if candidate.suffix.lower() not in IMAGE_SUFFIXES or read_image_size(candidate) is None:
            msg = f"file không phải ảnh mask hợp lệ: {candidate.name}"
            return OverrideValidation(role, candidate, display, False, msg, error=msg)
        return OverrideValidation(
            role,
            candidate,
            display,
            True,
            f"1 ảnh mask ({candidate.name})",
            count=1,
            payload={candidate.stem.lower(): candidate} if role == "ego_masks" else candidate,
        )
    if not candidate.is_dir():
        msg = "cần chọn thư mục chứa ảnh mask (.png/.jpg)"
        return OverrideValidation(role, candidate, display, False, msg, error=msg)
    imgs = _collect_images_in_dir(candidate)
    if not imgs:
        msg = "thư mục không chứa ảnh mask (.png/.jpg)"
        return OverrideValidation(role, candidate, display, False, msg, error=msg)
    for sample in _sample(imgs, 16):
        if read_image_size(sample) is None:
            msg = f"ảnh mask hỏng: {sample.name}"
            return OverrideValidation(role, candidate, display, False, msg, error=msg)
    payload: object = {p.stem.lower(): p for p in imgs} if role == "ego_masks" else candidate
    return OverrideValidation(
        role, candidate, display, True, f"{len(imgs)} ảnh mask", count=len(imgs), payload=payload
    )


def _validate_instances_override(candidate: Path, display: str) -> OverrideValidation:
    if candidate.is_dir():
        if is_canonical_instances_dir(candidate):
            return OverrideValidation(
                "instances",
                candidate,
                display,
                True,
                "box 3D chuẩn instances/",
                count=2,
                payload=(candidate, "canonical"),
            )
        if looks_like_kitti_label_dir(candidate):
            cnt = len(list(candidate.glob("*.txt")))
            return OverrideValidation(
                "instances",
                candidate,
                display,
                True,
                f"KITTI label_2 ({cnt} file)",
                count=cnt,
                payload=(candidate, "kitti"),
            )
    elif candidate.is_file() and looks_like_boxes_json(candidate):
        return OverrideValidation(
            "instances",
            candidate,
            display,
            True,
            f"box 3D JSON ({candidate.name})",
            count=1,
            payload=(candidate, "json"),
        )
    msg = "không đúng định dạng box 3D (hỗ trợ thư mục instances/, KITTI label_2 hoặc boxes.json)"
    return OverrideValidation("instances", candidate, display, False, msg, error=msg)


def _validate_smpl_override(candidate: Path, display: str) -> OverrideValidation:
    if candidate.is_file():
        if candidate.suffix.lower() in _SMPL_SUFFIXES and candidate.stat().st_size > 0:
            return OverrideValidation(
                "smpl",
                candidate,
                display,
                True,
                f"file SMPL ({candidate.name})",
                count=1,
                # Chỉ đúng file đã chọn, không kéo theo cả thư mục chứa nó (Downloads...).
                payload=candidate,
            )
        msg = "file không phải dữ liệu SMPL (.pkl/.npz/.json)"
        return OverrideValidation("smpl", candidate, display, False, msg, error=msg)
    if not candidate.is_dir():
        msg = "cần chọn thư mục hoặc file dữ liệu SMPL (.pkl/.npz/.json)"
        return OverrideValidation("smpl", candidate, display, False, msg, error=msg)
    found = [
        p
        for p in candidate.rglob("*")
        if p.is_file() and p.suffix.lower() in _SMPL_SUFFIXES and p.stat().st_size > 0
    ]
    if not found:
        msg = "thư mục không có file SMPL (.pkl/.npz/.json)"
        return OverrideValidation("smpl", candidate, display, False, msg, error=msg)
    return OverrideValidation(
        "smpl",
        candidate,
        display,
        True,
        f"{len(found)} file SMPL",
        count=len(found),
        payload=candidate,
    )


def road_file_valid(path: Path) -> bool:
    """File bản đồ đường đọc được: OpenDRIVE (``<OpenDRIVE``), OSM (``<osm``) hoặc GeoJSON.

    Chỉ xét đuôi file thì một JSON bất kỳ cũng lọt qua; ở đây đọc phần đầu file để chắc đúng loại.
    """
    suffix = path.suffix.lower()
    if suffix not in _ROAD_SUFFIXES or not path.is_file():
        return False
    try:
        if suffix in (".xodr", ".osm"):
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                head = handle.read(8192)
            return ("<OpenDRIVE" if suffix == ".xodr" else "<osm") in head
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and (
        data.get("type") in ("FeatureCollection", "Feature") or "features" in data
    )


def _validate_road_override(candidate: Path, display: str) -> OverrideValidation:
    if candidate.is_file():
        if road_file_valid(candidate):
            return OverrideValidation(
                "road",
                candidate,
                display,
                True,
                f"bản đồ đường ({candidate.name})",
                count=1,
                payload=candidate,
            )
        msg = "file không phải bản đồ đường hỗ trợ (OpenDRIVE .xodr, OSM .osm, GeoJSON)"
        return OverrideValidation("road", candidate, display, False, msg, error=msg)
    if not candidate.is_dir():
        msg = "cần chọn file hoặc thư mục bản đồ đường (.xodr/.json/.geojson)"
        return OverrideValidation("road", candidate, display, False, msg, error=msg)
    found = [p for p in candidate.iterdir() if road_file_valid(p)]
    if not found:
        msg = "thư mục không chứa file bản đồ đường hợp lệ (OpenDRIVE .xodr, OSM .osm, GeoJSON)"
        return OverrideValidation("road", candidate, display, False, msg, error=msg)
    return OverrideValidation(
        "road",
        candidate,
        display,
        True,
        f"{len(found)} file bản đồ đường",
        count=len(found),
        payload=candidate,
    )


def validate_role_override(root: Path, role: str, raw_path: str) -> OverrideValidation:
    """Đọc và kiểm định một đường dẫn người dùng chọn thủ công cho vai trò ``role``.

    Args:
        root: Thư mục nguồn đang xem trước (để phân giải đường dẫn tương đối).
        role: Vai trò trong ``CHECKLIST_ROLES``.
        raw_path: Đường dẫn tuyệt đối hoặc tương đối tới file/thư mục người dùng chọn.

    Returns:
        ``OverrideValidation`` cho biết file/thư mục có dùng được hay không kèm ``payload``.
    """
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    display = _rel_display(root, candidate) if candidate.exists() else raw_path
    if role not in CHECKLIST_META:
        msg = f"vai trò không hỗ trợ: {role}"
        return OverrideValidation(role, candidate, display, False, msg, error=msg)
    if not candidate.exists():
        msg = f"không tìm thấy đường dẫn: {raw_path}"
        return OverrideValidation(role, candidate, display, False, msg, error=msg)

    if role == "images":
        return _validate_images_override(root, candidate, display)
    if role in ("intrinsics", "extrinsics"):
        return _validate_calib_override(root, role, candidate, display)
    if role == "ego_pose":
        return _validate_pose_override(candidate, display)
    if role == "timestamps":
        return _validate_timestamps_override(candidate, display)
    if role == "lidar":
        return _validate_lidar_override(candidate, display)
    if role == "ego_masks":
        return _validate_image_mask_override(role, candidate, display, allow_single_file=True)
    if role in ("sky_masks", "dynamic_masks"):
        return _validate_image_mask_override(role, candidate, display, allow_single_file=False)
    if role == "instances":
        return _validate_instances_override(candidate, display)
    if role == "smpl":
        return _validate_smpl_override(candidate, display)
    return _validate_road_override(candidate, display)


def detect_optional_dirs(root: Path) -> dict[str, tuple[Path, str]]:
    """Tìm các thư mục/file phụ trợ đã có sẵn ngay dưới ``root`` (sky, dynamic, SMPL, road).

    Returns:
        Ánh xạ ``role → (đường dẫn, mô tả ngắn)`` cho các mục tìm thấy và hợp lệ.
    """
    found: dict[str, tuple[Path, str]] = {}
    for name in ("sky_masks", "sky_mask"):
        candidate = root / name
        if candidate.is_dir():
            imgs = _collect_images_in_dir(candidate)
            if imgs:
                found["sky_masks"] = (candidate, f"{len(imgs)} ảnh mask bầu trời")
                break
    for name in ("dynamic_masks", "dynamic_mask"):
        candidate = root / name
        if candidate.is_dir():
            imgs = _collect_images_in_dir(candidate)
            if imgs:
                found["dynamic_masks"] = (candidate, f"{len(imgs)} ảnh mặt nạ vật động")
                break
    for name in ("humanpose", "smpl", "smpl_params"):
        candidate = root / name
        if candidate.is_dir():
            files_found = [
                p
                for p in candidate.rglob("*")
                if p.is_file() and p.suffix.lower() in _SMPL_SUFFIXES
            ]
            if files_found:
                found["smpl"] = (candidate, f"{len(files_found)} file SMPL")
                break
    for name in ("road", "road_map", "hdmap"):
        candidate = root / name
        if candidate.is_dir():
            road_files = [p for p in candidate.iterdir() if road_file_valid(p)]
            if road_files:
                found["road"] = (candidate, f"{len(road_files)} file bản đồ đường")
                break
    if "road" not in found:
        xodr_files = sorted(p for p in root.glob("*.xodr") if road_file_valid(p))
        if xodr_files:
            found["road"] = (xodr_files[0], f"OpenDRIVE ({xodr_files[0].name})")
    return found


def build_checklist(
    detected: dict[str, tuple[str, Optional[str], str]],
    *,
    num_cameras: int = 0,
    overrides: Optional[dict[str, OverrideValidation]] = None,
    has_instances: bool = False,
    overridable: Optional[frozenset[str]] = None,
) -> list[ChecklistItem]:
    """Dựng bảng kiểm đầy đủ 12 vai trò từ kết quả tự nhận diện và lựa chọn thủ công.

    Args:
        detected: Ánh xạ ``role → (status, path, detail)`` từ quá trình quét thư mục.
        num_cameras: Số camera tìm thấy (quyết định ``extrinsics`` có bắt buộc hay không).
        overrides: Kết quả kiểm định các đường dẫn người dùng chọn thủ công.
        has_instances: ``True`` nếu cảnh đã có box 3D (``dynamic_masks`` sẽ tự chiếu lúc nạp).
        overridable: Vai trò được phép chọn thủ công; ``None`` là mọi vai trò (nguồn tự do).

    Returns:
        Danh sách đúng 12 ``ChecklistItem`` theo thứ tự ``CHECKLIST_ROLES``.
    """
    ov_map = overrides or {}
    items: list[ChecklistItem] = []
    for role in CHECKLIST_ROLES:
        override_kind, default_hint = CHECKLIST_META[role]
        can_override = overridable is None or role in overridable
        hint_key = f"{HINT_KEY_PREFIX}{role}"
        required = role in ("images", "intrinsics", "ego_pose") or (
            role == "extrinsics" and num_cameras > 1
        )
        if role in ov_map:
            ov = ov_map[role]
            status = "ok" if ov.valid else "invalid"
            items.append(
                ChecklistItem(
                    role=role,
                    required=required,
                    status=status,
                    path=ov.display_path,
                    detail=ov.detail if ov.valid else (ov.error or ov.detail),
                    can_override=can_override,
                    override_kind=override_kind,
                    auto_hint=None if ov.valid else default_hint,
                    auto_hint_key=None if ov.valid or not default_hint else hint_key,
                    overridden=True,
                )
            )
            continue

        if role in detected:
            status, path, detail = detected[role]
            items.append(
                ChecklistItem(
                    role=role,
                    required=required,
                    status=status,
                    path=path,
                    detail=detail,
                    can_override=can_override,
                    override_kind=override_kind,
                    auto_hint=None if status == "ok" else default_hint,
                    auto_hint_key=None if status == "ok" or not default_hint else hint_key,
                    overridden=False,
                )
            )
            continue

        detail = ""
        hint = default_hint
        key = hint_key if default_hint else None
        if role == "dynamic_masks" and has_instances:
            detail = "tự chiếu từ box 3D khi nạp cảnh"
            hint = "Tự động chiếu từ box 3D khi nạp cảnh (không cần file riêng)."
            key = f"{HINT_KEY_PREFIX}dynamic_masks_from_boxes"
        elif role == "extrinsics" and num_cameras == 1:
            detail = "1 camera: tự đặt đơn vị (cam = ego)"
        items.append(
            ChecklistItem(
                role=role,
                required=required,
                status="missing",
                path=None,
                detail=detail,
                can_override=can_override,
                override_kind=override_kind,
                auto_hint=hint,
                auto_hint_key=key,
                overridden=False,
            )
        )
    return items
