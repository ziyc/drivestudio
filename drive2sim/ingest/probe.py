"""Quét sâu một thư mục dữ liệu lạ: xuất cây thư mục, phân loại theo nội dung và ghép nhóm.

Module này thực hiện tầng "Auto-Intake" cho dữ liệu tự thu ngoài các dataset tích hợp sẵn:
- ``build_folder_tree``: sinh cây thư mục gọn, tự gộp thư mục nhiều file đồng dạng.
- ``probe_folder``: đọc mẫu nội dung từng file bằng ``drive2sim/ingest/readers/`` để xác định
  file chứa gì (ảnh, LiDAR, intrinsics, extrinsics, pose, timestamps, box 3D, COLMAP, Nerfstudio,
  ``scene_spec.json``, bố cục chuẩn, container chưa giải nén hay file hỏng), kiểm tra tính hợp
  lệ, tự ghép nhóm theo camera/khung, tự kiểm chứng chiều/trục bằng chiếu LiDAR (nếu có) và dự
  báo độ sẵn sàng theo từng method (``assess_probe_readiness``).

Hàm chỉ đọc, không ghi gì ra đĩa; chạy thuần Python (không cần PyTorch hay NumPy). Được gọi bởi
``drive2sim/ingest/detect.py`` (``d2s source inspect``, Studio ``/api/sources/inspect``) và
``drive2sim/ingest/custom.py`` (``d2s scene ingest``). Xem ARCHITECTURE mục 4.2.
"""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from drive2sim.engine.readiness import assess_probe_readiness
from drive2sim.ingest.checklist import (
    CHECKLIST_ROLES,
    ChecklistItem,
    OverrideValidation,
    build_checklist,
    detect_optional_dirs,
    validate_role_override,
)
from drive2sim.ingest.images import IMAGE_SUFFIXES, read_image_size
from drive2sim.ingest.readers.boxes import (
    is_canonical_instances_dir,
    looks_like_boxes_json,
    looks_like_kitti_label_dir,
)
from drive2sim.ingest.readers.calib import (
    CALIB_SUFFIXES,
    ParsedExtrinsics,
    ParsedIntrinsics,
    parse_calib_file,
)
from drive2sim.ingest.readers.colmap import (
    find_colmap_sparse_dir,
    read_colmap_cameras,
    read_colmap_images,
)
from drive2sim.ingest.readers.geometry import (
    Matrix4,
    convert_extrinsics,
    identity_se3,
    invert_se3,
    natural_sort_key,
)
from drive2sim.ingest.readers.nerfstudio import find_transforms_json, read_nerfstudio_transforms
from drive2sim.ingest.readers.pointcloud import (
    POINTCLOUD_SUFFIXES,
    inspect_pointcloud,
    read_pointcloud_xyzi,
)
from drive2sim.ingest.readers.poses import (
    ParsedPoses,
    normalize_timestamps_to_us,
    parse_pose_directory,
    parse_pose_file,
    parse_timestamps_file,
)

_MAX_DEPTH = 4
_MAX_TREE_LINES = 60
_CONTAINER_SUFFIXES = {
    ".mp4": "video MP4 (tách khung ảnh bằng ffmpeg trước khi ingest)",
    ".avi": "video AVI (tách khung ảnh bằng ffmpeg trước khi ingest)",
    ".mov": "video MOV (tách khung ảnh bằng ffmpeg trước khi ingest)",
    ".mkv": "video MKV (tách khung ảnh bằng ffmpeg trước khi ingest)",
    ".bag": "ROS1 rosbag (xuất ảnh, calib, pose, LiDAR ra thư mục trước)",
    ".mcap": "ROS2 MCAP (xuất ảnh, calib, pose, LiDAR ra thư mục trước)",
    ".db3": "ROS2 SQLite rosbag (xuất ảnh, calib, pose, LiDAR ra thư mục trước)",
    ".parquet": "Apache Parquet (cần xuất về .bin/.json hoặc dùng converter Argoverse/ZOD)",
    ".feather": "Apache Arrow Feather (dùng converter Argoverse 2 hoặc xuất .bin/.json)",
}
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


@dataclass
class FileGroup:
    """Một nhóm file đã phân loại theo nội dung thực tế."""

    role: str
    path: str
    count: int
    valid: bool
    detail: str
    camera_hint: Optional[str] = None
    resolution: Optional[tuple[int, int]] = None
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Chuyển sang dict JSON gọn cho CLI và Studio."""
        return {
            "role": self.role,
            "path": self.path,
            "count": self.count,
            "valid": self.valid,
            "detail": self.detail,
            "camera_hint": self.camera_hint,
            "resolution": list(self.resolution) if self.resolution else None,
            "errors": list(self.errors),
        }


@dataclass
class Ambiguity:
    """Một điểm mơ hồ cần người dùng xác nhận trước khi convert."""

    field: str  # "extrinsics_direction" | "coordinate_convention" | "camera_model"
    message: str
    choices: list[str]
    suggested: str

    def to_dict(self) -> dict[str, object]:
        """Chuyển sang dict JSON cho CLI và Studio."""
        return {
            "field": self.field,
            "message": self.message,
            "choices": list(self.choices),
            "suggested": self.suggested,
        }


@dataclass
class MatchedCamera:
    """Kết quả ghép cặp giữa một nhóm ảnh camera với intrinsics và extrinsics."""

    camera_id: str
    image_files: list[Path]
    resolution: tuple[int, int]
    intrinsics: ParsedIntrinsics
    extrinsics: ParsedExtrinsics
    ego_mask: Optional[Path] = None


@dataclass
class ProbeReport:
    """Báo cáo đầy đủ sau khi quét sâu một thư mục dữ liệu lạ.

    Attributes:
        root: Thư mục đã quét.
        kind: Dạng nhận diện: ``scene_spec`` | ``colmap`` | ``nerfstudio`` | ``canonical`` |
            ``unstructured`` | ``insufficient``.
        status: ``ready`` (chạy thẳng 1 bước) | ``needs_confirmation`` (cần xác nhận 1–2 mục) |
            ``insufficient`` (thiếu dữ liệu cốt lõi hoặc hỏng).
        confidence: ``high`` | ``medium`` | ``low``.
        tree: Cây thư mục dạng dòng văn bản gọn.
        groups: Danh sách nhóm file đã phân loại theo nội dung kèm trạng thái hợp lệ.
        cameras: Danh sách tên camera nhận diện được.
        camera_models: Danh sách mô hình camera tương ứng.
        num_frames: Số khung ước lượng.
        has_lidar: Có LiDAR hợp lệ không.
        has_cuboids: Có box 3D không.
        ambiguities: Các điểm mơ hồ cần người dùng xác nhận (rỗng khi ``status == "ready"``).
        missing: Các thành phần cốt lõi còn thiếu.
        errors: Lỗi nội dung file phát hiện được.
        notes: Ghi chú giải thích (ví dụ kết quả tự kiểm chứng LiDAR).
        method_readiness: Dự báo độ sẵn sàng cho mọi phương pháp trong tool.
        matched_cameras: Dữ liệu ghép cặp nội bộ cho ``ingest_custom`` (không tuần tự hoá).
        lidar_files: Danh sách file LiDAR theo khung (nội bộ).
        poses: Dữ liệu pose đã đọc (nội bộ).
        timestamps_us: Danh sách mốc thời gian micro-giây (nội bộ).
        boxes_source: Đường dẫn hộp 3D phát hiện được (nội bộ).
        boxes_kind: ``"canonical"`` | ``"kitti"`` | ``"json"`` (nội bộ).
        spec_path: Đường dẫn ``scene_spec.json`` nếu phát hiện trực tiếp (nội bộ).
    """

    root: Path
    kind: str
    status: str
    confidence: str
    tree: list[str] = field(default_factory=list)
    groups: list[FileGroup] = field(default_factory=list)
    cameras: list[str] = field(default_factory=list)
    camera_models: list[str] = field(default_factory=list)
    num_frames: int = 0
    has_lidar: bool = False
    has_cuboids: bool = False
    ambiguities: list[Ambiguity] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    method_readiness: list[dict[str, object]] = field(default_factory=list)
    checklist: list[ChecklistItem] = field(default_factory=list)
    matched_cameras: list[MatchedCamera] = field(default_factory=list, repr=False)
    lidar_files: list[Path] = field(default_factory=list, repr=False)
    poses: Optional[ParsedPoses] = field(default=None, repr=False)
    timestamps_us: Optional[list[int]] = field(default=None, repr=False)
    boxes_source: Optional[Path] = field(default=None, repr=False)
    boxes_kind: Optional[str] = field(default=None, repr=False)
    spec_path: Optional[Path] = field(default=None, repr=False)
    sky_masks_dir: Optional[Path] = field(default=None, repr=False)
    dynamic_masks_dir: Optional[Path] = field(default=None, repr=False)
    smpl_dir: Optional[Path] = field(default=None, repr=False)
    road_source: Optional[Path] = field(default=None, repr=False)

    def to_dict(self) -> dict[str, object]:
        """Chuyển sang dict JSON gửi qua API và ``--json``."""
        return {
            "kind": self.kind,
            "status": self.status,
            "confidence": self.confidence,
            "tree": list(self.tree),
            "groups": [g.to_dict() for g in self.groups],
            "cameras": list(self.cameras),
            "camera_models": list(self.camera_models),
            "num_frames": self.num_frames,
            "has_lidar": self.has_lidar,
            "has_cuboids": self.has_cuboids,
            "ambiguities": [a.to_dict() for a in self.ambiguities],
            "missing": list(self.missing),
            "errors": list(self.errors),
            "notes": list(self.notes),
            "method_readiness": list(self.method_readiness),
            "checklist": [c.to_dict() for c in self.checklist],
        }


def build_folder_tree(
    root: Path, max_depth: int = _MAX_DEPTH, max_lines: int = _MAX_TREE_LINES
) -> list[str]:
    """Dựng cây thư mục dạng văn bản gọn, tự gộp thư mục có nhiều file cùng đuôi."""
    lines: list[str] = [f"{root.name}/"]

    def _walk(directory: Path, prefix: str, depth: int) -> None:
        if depth > max_depth or len(lines) >= max_lines:
            return
        try:
            entries = sorted(
                (p for p in directory.iterdir() if not p.name.startswith(".")),
                key=lambda p: (not p.is_dir(), p.name.lower()),
            )
        except OSError:
            return
        dirs = [p for p in entries if p.is_dir()]
        files_only = [p for p in entries if p.is_file()]

        # Nếu thư mục chỉ chứa nhiều file (> 8) cùng nhóm đuôi, gộp thành 1 dòng tóm tắt.
        if len(files_only) > 8 and not dirs:
            counts = Counter(p.suffix.lower() or p.name for p in files_only)
            summary = ", ".join(f"{cnt} {suf}" for suf, cnt in counts.most_common(4))
            lines.append(f"{prefix}└── [{summary}]")
            return

        shown_items: list[tuple[str, Optional[Path]]] = [(f"{d.name}/", d) for d in dirs]
        if len(files_only) <= 8:
            shown_items.extend((f.name, None) for f in files_only)
        else:
            counts = Counter(p.suffix.lower() or p.name for p in files_only)
            summary = ", ".join(f"{cnt} {suf}" for suf, cnt in counts.most_common(4))
            shown_items.append((f"[{summary}]", None))

        for idx, (label, subdir) in enumerate(shown_items):
            if len(lines) >= max_lines:
                lines.append(f"{prefix}└── ...")
                return
            is_last = idx == len(shown_items) - 1
            branch = "└── " if is_last else "├── "
            lines.append(f"{prefix}{branch}{label}")
            if subdir is not None:
                ext = "    " if is_last else "│   "
                _walk(subdir, prefix + ext, depth + 1)

    _walk(root, "", 1)
    return lines


def _rel(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix() or "."
    except ValueError:
        return str(path)


def _norm_tokens(name: str) -> set[str]:
    return {tok for tok in _TOKEN_SPLIT_RE.split(name.lower()) if tok}


def _extract_digits(name: str) -> Optional[str]:
    found = re.findall(r"\d+", name)
    return found[-1].lstrip("0") or "0" if found else None


def _sample_paths(paths: list[Path], limit: int = 200) -> list[Path]:
    """Lấy mẫu đường dẫn: kiểm tra đủ nếu ít hơn ``limit`` file, ngược lại lấy mẫu đều."""
    if len(paths) <= limit:
        return paths
    sample_count = min(64, limit)
    step = (len(paths) - 1) / (sample_count - 1)
    return [paths[round(i * step)] for i in range(sample_count)]


def _split_shared_image_dir(
    directory: Path, img_list: list[Path], fallback_name: str
) -> list[tuple[str, list[Path]]]:
    """Tách một thư mục ảnh chứa chung nhiều camera thành từng nhóm theo tiền tố hoặc hậu tố.

    Hỗ trợ hai quy ước hay gặp khi người dùng gom mọi ảnh vào chung một thư mục ``images/``:
    - Tiền tố camera + số khung: ``cam_front_000.png``, ``cam_rear_000.png``;
    - Số khung + hậu tố camera: ``000_0.png``, ``000_1.png`` hoặc ``0000_front.png``.
    """
    prefix_groups: dict[str, list[Path]] = {}
    prefix_ok = True
    for path in img_list:
        match = re.match(r"^([a-zA-Z][a-zA-Z0-9_-]*?)[_-](\d+)$", path.stem)
        if not match:
            prefix_ok = False
            break
        prefix_groups.setdefault(match.group(1), []).append(path)
    if (
        prefix_ok
        and len(prefix_groups) >= 2
        and all(len(items) >= 2 for items in prefix_groups.values())
    ):
        return [
            (cam, sorted(items, key=lambda p: natural_sort_key(p.name)))
            for cam, items in sorted(prefix_groups.items(), key=lambda kv: natural_sort_key(kv[0]))
        ]

    suffix_groups: dict[str, list[Path]] = {}
    suffix_ok = True
    for path in img_list:
        match = re.match(r"^(\d+)[_-]([a-zA-Z0-9-]+)$", path.stem)
        if not match:
            suffix_ok = False
            break
        suffix_groups.setdefault(match.group(2), []).append(path)
    if (
        suffix_ok
        and len(suffix_groups) >= 2
        and all(len(items) >= 2 for items in suffix_groups.values())
    ):
        return [
            (
                f"cam_{cam}" if cam.isdigit() else cam,
                sorted(items, key=lambda p: natural_sort_key(p.name)),
            )
            for cam, items in sorted(suffix_groups.items(), key=lambda kv: natural_sort_key(kv[0]))
        ]

    return [(fallback_name, sorted(img_list, key=lambda p: natural_sort_key(p.name)))]


def _project_lidar_score(
    points: list[tuple[float, float, float, float]],
    intr: ParsedIntrinsics,
    width: int,
    height: int,
    raw_ext: Matrix4,
    direction: str,
    convention: str,
) -> float:
    """Chấm điểm giả thuyết ``(direction, convention)`` bằng chiếu mẫu LiDAR lên ảnh khung 0.

    Trả điểm trong ``[0, 1]`` dựa trên tỉ lệ điểm phía trước camera rơi đúng vào khung ảnh và có
    độ sâu trung vị hợp lý (1–150 m) đồng thời camera không bị lật ngược.
    """
    cam_to_ego = convert_extrinsics(raw_ext, direction=direction, convention=convention)
    # Trục +Y của camera OpenCV phải hướng xuống (tức thành phần Z trong hệ ego hoặc Y trong ego
    # không ngược cực đoan nếu ego là FLU/OpenCV). Chấp nhận nhẹ cả hai hệ ego; chấm bằng chiếu!
    ego_to_cam = invert_se3(cam_to_ego)

    if isinstance(intr.values, dict):
        # F-theta: dùng xấp xỉ tiêu cự tuyến tính từ hệ số bậc 1 để kiểm thô
        pp = intr.values.get("principal_point") or [width * 0.5, height * 0.5]
        poly = intr.values.get("angle_to_pixeldist_poly") or [0.0, width * 0.4]
        fx = fy = abs(float(poly[1])) if len(poly) > 1 and float(poly[1]) != 0 else width * 0.4
        cx, cy = float(pp[0]), float(pp[1])
        is_fisheye = True
    else:
        fx, fy, cx, cy = (float(intr.values[i]) for i in range(4))
        is_fisheye = intr.model == "opencv_fisheye"

    in_frame = 0
    depths: list[float] = []
    for x, y, z, _ in points:
        xc = ego_to_cam[0][0] * x + ego_to_cam[0][1] * y + ego_to_cam[0][2] * z + ego_to_cam[0][3]
        yc = ego_to_cam[1][0] * x + ego_to_cam[1][1] * y + ego_to_cam[1][2] * z + ego_to_cam[1][3]
        zc = ego_to_cam[2][0] * x + ego_to_cam[2][1] * y + ego_to_cam[2][2] * z + ego_to_cam[2][3]
        if zc <= 0.5:
            continue
        if is_fisheye:
            r = math.hypot(xc, yc)
            theta = math.atan2(r, zc)
            scale = (theta / r) if r > 1e-8 else 1.0
            u = fx * (xc * scale) + cx
            v = fy * (yc * scale) + cy
        else:
            u = fx * (xc / zc) + cx
            v = fy * (yc / zc) + cy
        if 0.0 <= u < width and 0.0 <= v < height:
            in_frame += 1
            depths.append(zc)
    if not depths:
        return 0.0
    depths.sort()
    median_d = depths[len(depths) // 2]
    if not (1.0 <= median_d <= 150.0):
        return 0.0
    return in_frame / max(1, len(points))


def _verify_convention_with_lidar(
    lidar_file: Path,
    cam_intr: ParsedIntrinsics,
    resolution: tuple[int, int],
    cam_ext: ParsedExtrinsics,
) -> tuple[str, str, bool, Optional[str]]:
    """Thử 4 tổ hợp ``(direction, convention)`` bằng mẫu 400 điểm LiDAR khung 0.

    Returns:
        ``(direction, convention, confident, note)``.
    """
    try:
        pts = read_pointcloud_xyzi(lidar_file, max_points=400)
    except (OSError, ValueError, RuntimeError):
        return cam_ext.direction, cam_ext.convention, False, None
    if len(pts) < 10:
        return cam_ext.direction, cam_ext.convention, False, None

    directions = (
        [cam_ext.direction] if cam_ext.direction_explicit else ["cam_to_ego", "ego_to_cam"]
    )
    conventions = [cam_ext.convention] if cam_ext.convention_explicit else ["opencv", "flu"]
    scored: list[tuple[float, str, str]] = []
    seen_mats: list[Matrix4] = []
    for direction in directions:
        for convention in conventions:
            eff = convert_extrinsics(cam_ext.matrix, direction=direction, convention=convention)
            if any(
                all(abs(eff[r][c] - prev[r][c]) < 1e-4 for r in range(4) for c in range(4))
                for prev in seen_mats
            ):
                continue
            seen_mats.append(eff)
            score = _project_lidar_score(
                pts, cam_intr, resolution[0], resolution[1], cam_ext.matrix, direction, convention
            )
            scored.append((score, direction, convention))
    scored.sort(reverse=True)
    best_score, best_dir, best_conv = scored[0]
    runner_score = scored[1][0] if len(scored) > 1 else 0.0
    if best_score >= 0.25 and (runner_score == 0.0 or best_score >= 2.5 * runner_score):
        note = (
            f"tự kiểm chứng chiếu LiDAR khung 0: {best_dir} + {best_conv} "
            f"({best_score * 100:.0f}% điểm vào khung ảnh, vượt trội so với các tổ hợp khác)"
        )
        return best_dir, best_conv, True, note
    if best_score >= 0.10:
        note = (
            f"gợi ý từ chiếu thử LiDAR: {best_dir} + {best_conv} "
            f"({best_score * 100:.0f}% điểm vào khung ảnh), cần xác nhận thêm"
        )
        return best_dir, best_conv, False, note
    return cam_ext.direction, cam_ext.convention, False, None


def _extract_numeric_stamp(name: str) -> Optional[float]:
    """Trích chỉ số khung hoặc mốc thời gian dạng số cuối cùng trong tên file."""
    matches = re.findall(r"\d+(?:\.\d+)?", name)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def _nearest_index(sorted_values: list[int], target: int, tolerance: int) -> Optional[int]:
    """Tìm vị trí phần tử gần ``target`` nhất trong mảng đã sắp tăng trong ngưỡng ``tolerance``."""
    if not sorted_values:
        return None
    lo, hi = 0, len(sorted_values) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_values[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    best_idx = lo
    best_diff = abs(sorted_values[lo] - target)
    if lo > 0 and abs(sorted_values[lo - 1] - target) < best_diff:
        best_idx = lo - 1
        best_diff = abs(sorted_values[lo - 1] - target)
    return best_idx if best_diff <= tolerance else None


def _align_streams(
    matched: list[MatchedCamera],
    best_pose: ParsedPoses,
    chosen_lidar: list[Path],
    timestamps_us: Optional[list[int]],
) -> tuple[list[MatchedCamera], ParsedPoses, list[Path], Optional[list[int]], Optional[str]]:
    """Đồng bộ khung giữa các camera, LiDAR và pose khi số lượng file lệch nhau (rớt khung).

    - Nếu mọi nguồn đã cùng số khung: giữ nguyên không đổi.
    - Nếu số khung lệch nhau và tên file mang chỉ số khung / mốc thời gian: ưu tiên khớp đúng
      theo chỉ số chung (intersection), rồi thử khớp gần nhất theo mốc thời gian (nearest-neighbor
      trong 60% bước khung). Nhờ vậy rớt 1 khung LiDAR hoặc 1 ảnh không gây lệch dây chuyền toàn
      bộ chuỗi phía sau.
    """
    counts = [len(m.image_files) for m in matched] + [len(best_pose.poses)]
    if chosen_lidar:
        counts.append(len(chosen_lidar))
    if len(set(counts)) <= 1:
        return matched, best_pose, chosen_lidar, timestamps_us, None

    cam_stamps = [[_extract_numeric_stamp(p.stem) for p in m.image_files] for m in matched]
    lidar_stamps = [_extract_numeric_stamp(p.stem) for p in chosen_lidar] if chosen_lidar else []
    pose_stamps: Optional[list[Optional[float]]] = None
    if best_pose.frame_keys:
        pose_stamps = [_extract_numeric_stamp(k) for k in best_pose.frame_keys]
    elif best_pose.timestamps_us:
        pose_stamps = [float(t) for t in best_pose.timestamps_us]

    def _all_valid(arr: list[Optional[float]]) -> bool:
        return bool(arr) and all(v is not None for v in arr) and len(set(arr)) == len(arr)

    if all(_all_valid(s) for s in cam_stamps) and (not chosen_lidar or _all_valid(lidar_stamps)):
        # Chuẩn hoá về micro-giây (hoặc giữ nguyên chỉ số nguyên) nếu là mốc thời gian lớn
        ref_raw = [float(v) for v in cam_stamps[0]]  # type: ignore[arg-type]
        is_epoch = abs(ref_raw[0]) >= 1e8

        def _norm(vals: list[Optional[float]]) -> list[int]:
            nums = [float(v) for v in vals]  # type: ignore[arg-type]
            return normalize_timestamps_to_us(nums) if is_epoch else [int(round(v)) for v in nums]

        cam_keys = [_norm(s) for s in cam_stamps]
        lidar_keys = _norm(lidar_stamps) if chosen_lidar else []
        pose_keys = _norm(pose_stamps) if (pose_stamps and _all_valid(pose_stamps)) else None

        # Tính ngưỡng dung sai: 0 nếu là chỉ số khung nhỏ, hoặc 60% bước trung vị nếu là timestamp
        diffs = [
            cam_keys[0][i] - cam_keys[0][i - 1]
            for i in range(1, len(cam_keys[0]))
            if cam_keys[0][i] > cam_keys[0][i - 1]
        ]
        median_step = sorted(diffs)[len(diffs) // 2] if diffs else 1
        tolerance = max(50_000, int(0.6 * median_step)) if is_epoch else 0

        keep_cam_idx: list[list[int]] = [[] for _ in matched]
        keep_lidar_idx: list[int] = []
        keep_pose_idx: list[int] = []
        keep_ts: list[int] = []

        for ref_i, key in enumerate(cam_keys[0]):
            per_cam = [ref_i]
            ok = True
            for c_i in range(1, len(cam_keys)):
                found = _nearest_index(cam_keys[c_i], key, tolerance)
                if found is None:
                    ok = False
                    break
                per_cam.append(found)
            if not ok:
                continue
            lidar_found: Optional[int] = None
            if chosen_lidar:
                lidar_found = _nearest_index(lidar_keys, key, tolerance)
                if lidar_found is None:
                    continue
            pose_found: Optional[int] = None
            if pose_keys is not None:
                pose_found = _nearest_index(pose_keys, key, tolerance)
                if pose_found is None:
                    continue
            elif ref_i < len(best_pose.poses):
                pose_found = ref_i
            else:
                continue

            for c_i, idx in enumerate(per_cam):
                keep_cam_idx[c_i].append(idx)
            if lidar_found is not None:
                keep_lidar_idx.append(lidar_found)
            keep_pose_idx.append(pose_found)
            if is_epoch:
                keep_ts.append(key)

        if keep_pose_idx:
            new_matched = [
                MatchedCamera(
                    m.camera_id,
                    [m.image_files[i] for i in keep_cam_idx[c_i]],
                    m.resolution,
                    m.intrinsics,
                    m.extrinsics,
                    m.ego_mask,
                )
                for c_i, m in enumerate(matched)
            ]
            new_poses = ParsedPoses(
                best_pose.source,
                best_pose.format,
                [best_pose.poses[i] for i in keep_pose_idx],
                timestamps_us=[best_pose.timestamps_us[i] for i in keep_pose_idx]
                if best_pose.timestamps_us
                else (keep_ts if keep_ts else None),
                frame_keys=[best_pose.frame_keys[i] for i in keep_pose_idx]
                if best_pose.frame_keys
                else None,
            )
            new_lidar = [chosen_lidar[i] for i in keep_lidar_idx] if chosen_lidar else []
            new_ts = (
                [timestamps_us[i] for i in keep_pose_idx if i < len(timestamps_us)]
                if timestamps_us and len(timestamps_us) == len(best_pose.poses)
                else (keep_ts if keep_ts else timestamps_us)
            )
            dropped = max(counts) - len(keep_pose_idx)
            mode_label = "mốc thời gian gần nhất" if is_epoch else "chỉ số khung trong tên file"
            note = (
                f"số khung giữa ảnh/pose/LiDAR không đều; đã tự đồng bộ theo {mode_label}: "
                f"giữ {len(keep_pose_idx)} khung khớp (bỏ {dropped} khung bị rớt/lẻ)"
            )
            return new_matched, new_poses, new_lidar, new_ts, note

    warn = (
        f"số khung giữa ảnh/pose/LiDAR không bằng nhau ({counts}) và không có chỉ số/timestamp "
        "chung trong tên file; cắt theo số khung nhỏ nhất — nên kiểm tra lại bằng lidar-check"
    )
    return matched, best_pose, chosen_lidar, timestamps_us, warn


def _probe_scene_spec(root: Path, spec_path: Path, tree: list[str]) -> ProbeReport:
    try:
        data = json.loads(spec_path.read_text(encoding="utf-8"))
        cams = data.get("cameras") or []
        frames = data.get("frames") or []
    except (OSError, ValueError) as error:
        return ProbeReport(
            root=root,
            kind="scene_spec",
            status="insufficient",
            confidence="low",
            tree=tree,
            errors=[f"không đọc được {spec_path.name}: {error}"],
        )
    if not cams or not frames:
        return ProbeReport(
            root=root,
            kind="scene_spec",
            status="insufficient",
            confidence="low",
            tree=tree,
            errors=[f"{spec_path.name} thiếu danh sách cameras hoặc frames"],
        )
    cam_ids = [str(c.get("camera_id", f"cam_{i}")) for i, c in enumerate(cams)]
    cam_models = [str(c.get("model", "opencv_pinhole")) for c in cams]
    has_lidar = any(f.get("lidar_bin") or f.get("lidar_points") for f in frames)
    has_cuboids = bool(
        data.get("instances_dir") or data.get("boxes_json") or data.get("kitti_label_dir")
    )
    groups = [
        FileGroup(
            role="scene_spec",
            path=_rel(root, spec_path),
            count=1,
            valid=True,
            detail=f"{len(cam_ids)} camera, {len(frames)} khung",
        )
    ]
    readiness = assess_probe_readiness(
        cam_models, len(frames), has_lidar, has_cuboids, camera_ids=cam_ids
    )
    return ProbeReport(
        root=root,
        kind="scene_spec",
        status="ready",
        confidence="high",
        tree=tree,
        groups=groups,
        cameras=cam_ids,
        camera_models=cam_models,
        num_frames=len(frames),
        has_lidar=has_lidar,
        has_cuboids=has_cuboids,
        method_readiness=readiness,
        spec_path=spec_path,
    )


def _probe_colmap(root: Path, sparse_dir: Path, tree: list[str]) -> ProbeReport:
    try:
        cams = read_colmap_cameras(sparse_dir)
        imgs = read_colmap_images(sparse_dir)
    except (OSError, ValueError) as error:
        return ProbeReport(
            root=root,
            kind="colmap",
            status="insufficient",
            confidence="low",
            tree=tree,
            errors=[f"không đọc được COLMAP ở {_rel(root, sparse_dir)}: {error}"],
        )
    used_cam_ids = sorted({img.camera_id for img in imgs if img.camera_id in cams})
    if not used_cam_ids:
        return ProbeReport(
            root=root,
            kind="colmap",
            status="insufficient",
            confidence="low",
            tree=tree,
            errors=["COLMAP không có ảnh khớp với cameras"],
        )
    cam_names = [f"cam_{cid}" for cid in used_cam_ids]
    cam_models = [cams[cid].model for cid in used_cam_ids]
    counts = Counter(img.camera_id for img in imgs)
    num_frames = (
        min(counts[cid] for cid in used_cam_ids)
        if len(set(counts.values())) == 1
        else max(counts.values())
    )
    missing_imgs = [
        img.name
        for img in imgs[:10]
        if not ((root / "images" / img.name).is_file() or (root / img.name).is_file())
    ]
    errors = [f"thiếu file ảnh COLMAP (ví dụ {missing_imgs[0]})"] if missing_imgs else []
    groups = [
        FileGroup(
            role="colmap",
            path=_rel(root, sparse_dir),
            count=len(imgs),
            valid=not errors,
            detail=f"{len(used_cam_ids)} camera ({', '.join(cam_models)}), {len(imgs)} ảnh",
            errors=errors,
        )
    ]
    readiness = assess_probe_readiness(
        cam_models,
        num_frames,
        has_lidar=False,
        has_cuboids=False,
        dataset="colmap",
        camera_ids=cam_names,
    )
    return ProbeReport(
        root=root,
        kind="colmap",
        status="insufficient" if errors else "ready",
        confidence="low" if errors else "high",
        tree=tree,
        groups=groups,
        cameras=cam_names,
        camera_models=cam_models,
        num_frames=num_frames,
        has_lidar=False,
        has_cuboids=False,
        errors=errors,
        method_readiness=readiness,
    )


def _probe_nerfstudio(root: Path, transforms_path: Path, tree: list[str]) -> ProbeReport:
    try:
        ns_frames = read_nerfstudio_transforms(transforms_path)
    except (OSError, ValueError) as error:
        return ProbeReport(
            root=root,
            kind="nerfstudio",
            status="insufficient",
            confidence="low",
            tree=tree,
            errors=[f"không đọc được {transforms_path.name}: {error}"],
        )
    by_cam: dict[str, list] = {}
    for frame in ns_frames:
        by_cam.setdefault(frame.camera_id, []).append(frame)
    cam_names = sorted(by_cam)
    cam_models = [by_cam[c][0].model for c in cam_names]
    num_frames = len(by_cam[cam_names[0]])
    missing_imgs = [f.image_path.name for f in ns_frames[:10] if not f.image_path.is_file()]
    errors = [f"thiếu ảnh trong transforms.json (ví dụ {missing_imgs[0]})"] if missing_imgs else []
    groups = [
        FileGroup(
            role="nerfstudio",
            path=_rel(root, transforms_path),
            count=len(ns_frames),
            valid=not errors,
            detail=f"{len(cam_names)} camera ({', '.join(cam_models)}), {len(ns_frames)} khung",
            errors=errors,
        )
    ]
    readiness = assess_probe_readiness(
        cam_models, num_frames, has_lidar=False, has_cuboids=False, camera_ids=cam_names
    )
    return ProbeReport(
        root=root,
        kind="nerfstudio",
        status="insufficient" if errors else "ready",
        confidence="low" if errors else "high",
        tree=tree,
        groups=groups,
        cameras=cam_names,
        camera_models=cam_models,
        num_frames=num_frames,
        has_lidar=False,
        has_cuboids=False,
        errors=errors,
        notes=["tự động quy đổi pose từ quy ước OpenGL/Nerfstudio sang OpenCV"],
        method_readiness=readiness,
    )


def canonical_layout_problems(root: Path, cam_indices: list[int]) -> tuple[list[str], list[str]]:
    """Điều kiện bố cục chuẩn mà loader ``standard`` cần nhưng thư mục chưa thoả.

    Args:
        root: Thư mục nguồn ở bố cục chuẩn.
        cam_indices: Chỉ số camera đọc từ ``intrinsics/``.

    Returns:
        ``(missing, notes)``: các mục còn thiếu (rỗng là đủ) và ghi chú hướng dẫn.
    """
    missing: list[str] = []
    notes: list[str] = []
    ext_dir = root / "extrinsics"
    if not all((ext_dir / f"{idx}.txt").is_file() for idx in cam_indices):
        missing.append(
            "extrinsics/<chỉ số camera>.txt cố định (thư mục đang có extrinsics theo từng khung)"
        )
    pose_dir = root / "ego_pose"
    if not (pose_dir.is_dir() and any(pose_dir.glob("*.txt"))):
        missing.append("ego_pose/<khung>.txt")
    if missing and (root / "lidar_pose").is_dir():
        notes.append(
            "thư mục ở bố cục nuScenes đã chuyển đổi (lidar_pose/, extrinsics theo từng khung): "
            "nạp từ dữ liệu nuScenes gốc bằng nguồn nuscenes thay vì custom"
        )
    return missing, notes


def _probe_canonical(root: Path, tree: list[str]) -> ProbeReport:
    intr_dir = root / "intrinsics"
    cam_indices = sorted(
        {int(p.stem) for p in intr_dir.iterdir() if p.is_file() and p.stem.isdigit()}
    )
    cam_names: list[str] = []
    cam_models: list[str] = []
    for idx in cam_indices:
        cam_names.append(f"cam_{idx}")
        if (intr_dir / f"{idx}.json").is_file():
            cam_models.append("ftheta")
        else:
            parsed, _ = parse_calib_file(intr_dir / f"{idx}.txt")
            cam_models.append(parsed[0].model if parsed else "opencv_pinhole")
    cam0_imgs = [p for p in (root / "images").glob("*_0.*") if p.suffix.lower() in IMAGE_SUFFIXES]
    num_frames = len(cam0_imgs)
    has_lidar = (root / "lidar").is_dir() and any((root / "lidar").glob("*.bin"))
    has_cuboids = (root / "instances").is_dir() and is_canonical_instances_dir(root / "instances")
    groups = [
        FileGroup(
            "images",
            "images",
            len(list((root / "images").iterdir())),
            True,
            f"{len(cam_names)} camera, {num_frames} khung",
        ),
        FileGroup(
            "intrinsics", "intrinsics", len(cam_indices), bool(cam_indices), ", ".join(cam_models)
        ),
        FileGroup(
            "extrinsics",
            "extrinsics",
            len(list((root / "extrinsics").iterdir())),
            True,
            "extrinsics chuẩn",
        ),
    ]
    if has_lidar:
        groups.append(
            FileGroup(
                "lidar",
                "lidar",
                len(list((root / "lidar").glob("*.bin"))),
                True,
                "LiDAR .bin chuẩn",
            )
        )
    if has_cuboids:
        groups.append(FileGroup("cuboids", "instances", 2, True, "box 3D chuẩn"))
    readiness = assess_probe_readiness(
        cam_models, num_frames, has_lidar, has_cuboids, camera_ids=cam_names
    )
    # Cảnh nạp từ bố cục chuẩn train bằng loader ``standard`` (kế thừa loader KITTI): nó mở
    # ``extrinsics/<chỉ số>.txt`` cố định và ``ego_pose/<khung>.txt``. Bố cục nuScenes/Waymo đã
    # chuyển đổi (extrinsics theo từng khung, ``lidar_pose/``) nạp được nhưng hỏng lúc train.
    missing, notes = canonical_layout_problems(root, cam_indices)
    ok = bool(cam_names) and num_frames > 0 and not missing
    return ProbeReport(
        root=root,
        kind="canonical",
        status="ready" if ok else "insufficient",
        confidence="high" if ok else "low",
        missing=missing,
        tree=tree,
        groups=groups,
        cameras=cam_names,
        camera_models=cam_models,
        num_frames=num_frames,
        has_lidar=has_lidar,
        has_cuboids=has_cuboids,
        notes=notes
        or ["thư mục đã ở đúng bố cục chuẩn drive2sim/DriveStudio, có thể nạp trực tiếp"],
        method_readiness=readiness,
    )


def _match_by_hint(
    cam_name: str,
    cam_index: int,
    candidates: list,
    used: set[int],
    resolution: Optional[tuple[int, int]] = None,
) -> Optional[int]:
    """Ghép một nhóm ảnh camera với phần tử calib phù hợp nhất theo tên, số hiệu, cỡ ảnh."""
    cam_tokens = _norm_tokens(cam_name)
    cam_digit = _extract_digits(cam_name)
    best_idx: Optional[int] = None
    best_score = -1
    for idx, item in enumerate(candidates):
        if idx in used:
            continue
        score = 0
        hint = getattr(item, "camera_hint", None)
        if hint:
            h_tokens = _norm_tokens(hint)
            if hint.lower() == cam_name.lower():
                score += 100
            elif cam_tokens & h_tokens:
                score += 40 + 10 * len(cam_tokens & h_tokens)
            h_digit = _extract_digits(hint)
            if cam_digit is not None and h_digit == cam_digit:
                score += 25
        item_res = getattr(item, "resolution", None)
        if resolution is not None and item_res == resolution:
            score += 15
        if score == 0 and idx == cam_index:
            score = 1
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _mask_root(root: Path, rel_parts: tuple[str, ...], word: str, fallback: Path) -> Path:
    """Thư mục mask gốc (``sky_masks/``, ``dynamic_masks/``) chứa ``rel_parts``.

    Giữ được mọi thư mục con theo camera và nhóm (``human/``...), thay vì chỉ thư mục ảnh đầu
    tiên gặp.
    """
    for index, part in enumerate(rel_parts):
        low = part.lower()
        if word in low and "mask" in low:
            return root.joinpath(*rel_parts[: index + 1])
    return fallback


_CANONICAL_MASK_NAME = re.compile(r"^(\d+)_(\d+)$")
DYNAMIC_MASK_GROUPS = ("all", "human", "vehicle")


def map_masks_to_frames(
    mask_dir: Path,
    cameras: list[MatchedCamera],
    num_frames: int,
    grouped: bool = False,
) -> dict[str, Path]:
    """Ghép từng ảnh mask (PNG) với camera và khung của cảnh sẽ ghi, theo tên chuẩn.

    Một file khớp khi tên đã ở dạng chuẩn ``<khung>_<chỉ số camera>.png``, hoặc khi nằm trong
    thư mục mang tên camera (hay tên thư mục ảnh của camera) và trùng tên gốc với một ảnh của nó.
    Cảnh chỉ có 1 camera thì không cần thư mục camera.

    Args:
        mask_dir: Thư mục mask người dùng có sẵn hoặc chọn.
        cameras: Camera đã ghép, theo đúng thứ tự chỉ số camera khi ingest.
        num_frames: Số khung sẽ ghi.
        grouped: ``True`` với mask vật động: giữ nhóm ``all``/``human``/``vehicle`` nếu thư mục
            con đầu tiên mang tên đó, không thì xếp vào ``all/``.

    Returns:
        Ánh xạ đường dẫn tương đối chuẩn (ví dụ ``all/003_1.png``) → file nguồn.
    """
    if not mask_dir.is_dir() or not cameras or num_frames < 1:
        return {}
    name_keys = []
    for camera in cameras:
        keys = {camera.camera_id.lower()}
        if camera.image_files:
            keys.add(camera.image_files[0].parent.name.lower())
        name_keys.append(keys)
    frame_of = [
        {image.stem.lower(): idx for idx, image in enumerate(camera.image_files[:num_frames])}
        for camera in cameras
    ]
    mapped: dict[str, Path] = {}
    for mask in sorted(mask_dir.rglob("*")):
        if not mask.is_file() or mask.suffix.lower() != ".png":
            continue
        dirs = [part.lower() for part in mask.relative_to(mask_dir).parts[:-1]]
        group = ""
        if grouped:
            group = dirs[0] if dirs and dirs[0] in DYNAMIC_MASK_GROUPS else "all"
        frame: Optional[int] = None
        cam: Optional[int] = None
        canonical = _CANONICAL_MASK_NAME.match(mask.stem)
        if canonical:
            frame, cam = int(canonical.group(1)), int(canonical.group(2))
        else:
            hits = [i for i, keys in enumerate(name_keys) if keys & set(dirs)]
            if len(hits) == 1:
                cam = hits[0]
            elif not hits and len(cameras) == 1:
                cam = 0
            if cam is not None:
                frame = frame_of[cam].get(mask.stem.lower())
        if frame is None or cam is None or cam >= len(cameras) or frame >= num_frames:
            continue
        name = f"{frame:03d}_{cam}.png"
        mapped.setdefault(f"{group}/{name}" if group else name, mask)
    return mapped


def _check_mask_mapping(
    checklist: list[ChecklistItem],
    role: str,
    mask_dir: Optional[Path],
    cameras: list[MatchedCamera],
    num_frames: int,
) -> Optional[Path]:
    """Ghi số mask khớp camera/khung vào dòng ``role``; không khớp file nào thì báo ``invalid``.

    Returns:
        ``mask_dir`` nếu có ít nhất một mask khớp, ngược lại ``None`` (ingest bỏ qua thư mục).
    """
    if mask_dir is None:
        return None
    count = len(map_masks_to_frames(mask_dir, cameras, num_frames, role == "dynamic_masks"))
    for item in checklist:
        if item.role != role or item.status != "ok":
            continue
        if count == 0:
            item.status = "invalid"
            item.detail = (
                "không khớp ảnh mask PNG nào với camera/khung (cần tên <khung>_<camera>.png, "
                "hoặc thư mục theo camera và trùng tên ảnh)"
            )
        else:
            item.detail = f"{item.detail}; khớp {count} ảnh với camera/khung"
    return mask_dir if count else None


# Vai trò mà mỗi kiểu nguồn có cấu trúc thực sự đưa được vào cảnh khi ingest. Nguồn bố cục chuẩn
# chép thêm box 3D chuẩn và các lớp phụ trợ; COLMAP, nerfstudio, scene_spec dựng cảnh từ chính
# định dạng của chúng nên không nhận gì thêm (báo rõ thay vì hiện ``ok`` rồi âm thầm bỏ qua).
STRUCTURED_EXTRA_ROLES: dict[str, frozenset[str]] = {
    "canonical": frozenset({"instances", "sky_masks", "dynamic_masks", "smpl", "road"}),
}


def _structured_override_error(kind: str, role: str, ov: OverrideValidation) -> Optional[str]:
    """Lý do một lựa chọn thủ công không áp dụng được cho nguồn có cấu trúc ``kind``."""
    if role not in STRUCTURED_EXTRA_ROLES.get(kind, frozenset()):
        return f"nguồn {kind} không nạp thêm mục này khi ingest"
    if role == "instances" and isinstance(ov.payload, tuple) and ov.payload[1] != "canonical":
        return "nguồn bố cục chuẩn chỉ nhận box 3D dạng thư mục instances/ chuẩn"
    return None


def _attach_structured_checklist(
    root: Path,
    report: ProbeReport,
    overrides: dict[str, OverrideValidation],
) -> ProbeReport:
    """Bổ sung bảng kiểm 12 mục và áp dụng ``role_overrides`` cho nguồn có cấu trúc tường minh.

    Chỉ những vai trò trong ``STRUCTURED_EXTRA_ROLES[report.kind]`` được nhận (tự phát hiện hoặc
    chọn thủ công); vai trò khác hiện ``missing``/``invalid`` kèm lý do vì ingest không chép.
    """
    kind = report.kind
    extra_roles = STRUCTURED_EXTRA_ROLES.get(kind, frozenset())
    overrides = dict(overrides)
    for role, ov in list(overrides.items()):
        error = _structured_override_error(kind, role, ov) if ov.valid else None
        if error:
            overrides[role] = OverrideValidation(
                role, ov.path, ov.display_path, False, error, error=error
            )

    detected: dict[str, tuple[str, Optional[str], str]] = {}
    if report.cameras and report.num_frames > 0:
        source_path = report.groups[0].path if report.groups else "."
        detected["images"] = (
            "ok",
            "images" if (root / "images").is_dir() else source_path,
            f"{len(report.cameras)} camera, {report.num_frames} khung",
        )
        detected["intrinsics"] = (
            "ok",
            "intrinsics" if (root / "intrinsics").is_dir() else source_path,
            ", ".join(report.camera_models) if report.camera_models else "đã khai báo",
        )
        detected["extrinsics"] = (
            "ok",
            "extrinsics" if (root / "extrinsics").is_dir() else source_path,
            f"{len(report.cameras)} camera",
        )
        detected["ego_pose"] = (
            "ok",
            "ego_pose" if (root / "ego_pose").is_dir() else source_path,
            f"{report.num_frames} khung",
        )
    if kind == "canonical":
        # Bố cục chuẩn: hiện đúng thư mục có thật và lý do khi thiếu (không dùng đường dẫn ảnh).
        for problem in report.missing:
            if problem.startswith("extrinsics/"):
                detected["extrinsics"] = ("invalid", "extrinsics", problem)
            elif problem.startswith("ego_pose/"):
                has_lidar_pose = (root / "lidar_pose").is_dir()
                detected["ego_pose"] = (
                    "invalid" if has_lidar_pose else "missing",
                    "lidar_pose" if has_lidar_pose else None,
                    "chỉ có lidar_pose/ (bố cục nuScenes), cần ego_pose/<khung>.txt"
                    if has_lidar_pose
                    else "cần ego_pose/<khung>.txt",
                )
    if (root / "timestamps.txt").is_file() and parse_timestamps_file(root / "timestamps.txt"):
        detected["timestamps"] = ("ok", "timestamps.txt", "timestamps chuẩn")
    if report.has_lidar:
        detected["lidar"] = ("ok", "lidar", "LiDAR hợp lệ")
    if (root / "ego_masks").is_dir():
        ego_cnt = len(
            [p for p in (root / "ego_masks").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
        )
        if ego_cnt:
            detected["ego_masks"] = ("ok", "ego_masks", f"{ego_cnt} mask thân xe")
    if report.has_cuboids:
        detected["instances"] = ("ok", "instances", "box 3D hợp lệ")

    for opt_role, (opt_path, opt_detail) in detect_optional_dirs(root).items():
        if opt_role in detected:
            continue
        if opt_role not in extra_roles:
            detected[opt_role] = (
                "missing",
                _rel(root, opt_path),
                f"có {opt_detail} nhưng nguồn {kind} không nạp mục này",
            )
            continue
        detected[opt_role] = ("ok", _rel(root, opt_path), opt_detail)
        if opt_role == "sky_masks":
            report.sky_masks_dir = opt_path
        elif opt_role == "dynamic_masks":
            report.dynamic_masks_dir = opt_path
        elif opt_role == "smpl":
            report.smpl_dir = opt_path
        elif opt_role == "road":
            report.road_source = opt_path

    readiness_changed = False
    for role, ov in overrides.items():
        if not ov.valid:
            continue
        if role == "instances" and isinstance(ov.payload, tuple):
            report.boxes_source, report.boxes_kind = ov.payload
            readiness_changed = readiness_changed or not report.has_cuboids
            report.has_cuboids = True
            report.groups.append(FileGroup("cuboids", ov.display_path, ov.count, True, ov.detail))
        elif role == "sky_masks" and isinstance(ov.payload, Path):
            report.sky_masks_dir = ov.payload
        elif role == "dynamic_masks" and isinstance(ov.payload, Path):
            report.dynamic_masks_dir = ov.payload
        elif role == "smpl" and isinstance(ov.payload, Path):
            report.smpl_dir = ov.payload
        elif role == "road" and isinstance(ov.payload, Path):
            report.road_source = ov.payload

    if readiness_changed and report.camera_models and report.num_frames > 0:
        report.method_readiness = assess_probe_readiness(
            report.camera_models,
            report.num_frames,
            has_lidar=report.has_lidar,
            has_cuboids=report.has_cuboids,
            dataset="colmap" if kind == "colmap" else "custom",
            camera_ids=report.cameras,
        )

    report.checklist = build_checklist(
        detected,
        num_cameras=len(report.cameras),
        overrides=overrides,
        # Bố cục chuẩn không chiếu mask vật động từ box lúc ingest: không hứa điều đó.
        has_instances=report.has_cuboids and kind != "canonical",
        overridable=extra_roles,
    )
    return report


def probe_folder(root: Path, role_overrides: Optional[dict[str, str]] = None) -> ProbeReport:
    """Quét sâu thư mục ``root``, phân loại file theo nội dung và đánh giá khả năng chuyển đổi.

    Args:
        root: Thư mục dữ liệu gốc cần phân tích.
        role_overrides: Đường dẫn file/thư mục người dùng chọn thủ công theo vai trò trong
            ``CHECKLIST_ROLES`` (ví dụ ``{"instances": "/path/to/boxes.json"}``). Hệ thống đọc
            và kiểm định từng mục; mục hợp lệ được nối vào danh sách và cập nhật độ sẵn sàng.

    Raises:
        ValueError: Nếu ``role_overrides`` có vai trò ngoài ``CHECKLIST_ROLES``.

    Returns:
        ``ProbeReport`` gồm cây thư mục, các nhóm file, bảng kiểm 12 vai trò, lỗi file hỏng, các
        điểm mơ hồ (nếu có) và dự báo độ sẵn sàng cho từng method trong tool.
    """
    root = Path(root)
    unknown = sorted(set(role_overrides or {}) - set(CHECKLIST_ROLES))
    if unknown:
        raise ValueError(f"vai trò không hỗ trợ: {', '.join(unknown)}")
    tree = build_folder_tree(root)
    overrides: dict[str, OverrideValidation] = {
        role: validate_role_override(root, role, raw_path.strip())
        for role, raw_path in (role_overrides or {}).items()
        if raw_path and raw_path.strip()
    }

    # 1. Các bố cục có cấu trúc tường minh (chạy 1 bước ngay)
    spec_path = root / "scene_spec.json"
    if spec_path.is_file():
        return _attach_structured_checklist(
            root, _probe_scene_spec(root, spec_path, tree), overrides
        )

    sparse_dir = find_colmap_sparse_dir(root)
    if sparse_dir is not None:
        return _attach_structured_checklist(root, _probe_colmap(root, sparse_dir, tree), overrides)

    transforms_path = find_transforms_json(root)
    if transforms_path is not None:
        return _attach_structured_checklist(
            root, _probe_nerfstudio(root, transforms_path, tree), overrides
        )

    if (
        (root / "images").is_dir()
        and (root / "intrinsics").is_dir()
        and (root / "extrinsics").is_dir()
        and any(p.suffix.lower() in IMAGE_SUFFIXES for p in (root / "images").iterdir())
        and any(p.stem.isdigit() for p in (root / "intrinsics").iterdir() if p.is_file())
    ):
        return _attach_structured_checklist(root, _probe_canonical(root, tree), overrides)

    # 2. Quét sâu thư mục tự do (unstructured) theo nội dung từng file
    image_dirs: dict[Path, list[Path]] = {}
    lidar_dirs: dict[Path, list[Path]] = {}
    calib_intrinsics: list[tuple[Path, ParsedIntrinsics]] = []
    calib_extrinsics: list[tuple[Path, ParsedExtrinsics]] = []
    pose_sources: list[ParsedPoses] = []
    timestamps_us: Optional[list[int]] = None
    timestamps_path: Optional[Path] = None
    boxes_source: Optional[Path] = None
    boxes_kind: Optional[str] = None
    containers: Counter[str] = Counter()
    errors: list[str] = []
    groups: list[FileGroup] = []

    visited_dirs: list[Path] = []
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        visited_dirs.append(current)
        if depth >= _MAX_DEPTH:
            continue
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for child in children:
            if child.name.startswith("."):
                continue
            if child.is_dir():
                stack.append((child, depth + 1))

    pose_dir_set: set[Path] = set()
    box_dir_set: set[Path] = set()
    for directory in visited_dirs:
        low_dir = directory.name.lower()
        if is_canonical_instances_dir(directory):
            boxes_source, boxes_kind = directory, "canonical"
            box_dir_set.add(directory)
            groups.append(
                FileGroup("cuboids", _rel(root, directory), 2, True, "box 3D chuẩn instances/")
            )
            continue
        if looks_like_kitti_label_dir(directory):
            boxes_source, boxes_kind = directory, "kitti"
            box_dir_set.add(directory)
            cnt = len(list(directory.glob("*.txt")))
            groups.append(
                FileGroup(
                    "cuboids", _rel(root, directory), cnt, True, f"KITTI label_2 ({cnt} file)"
                )
            )
            continue
        # Kiểm tra thư mục pose (nhiều file .txt 4x4 theo khung)
        if directory != root and any(w in low_dir for w in ("pose", "odom", "traj")):
            parsed_dir = parse_pose_directory(directory)
            if parsed_dir is not None:
                pose_dir_set.add(directory)
                if parsed_dir.error:
                    errors.append(f"{_rel(root, directory)}: {parsed_dir.error}")
                    groups.append(
                        FileGroup(
                            "ego_pose",
                            _rel(root, directory),
                            0,
                            False,
                            parsed_dir.error,
                            errors=[parsed_dir.error],
                        )
                    )
                else:
                    pose_sources.append(parsed_dir)
                    groups.append(
                        FileGroup(
                            "ego_pose",
                            _rel(root, directory),
                            len(parsed_dir.poses),
                            True,
                            f"thư mục {len(parsed_dir.poses)} ma trận 4×4",
                        )
                    )
                continue

        for item in sorted(directory.iterdir()):
            if not item.is_file() or item.name.startswith("."):
                continue
            suffix = item.suffix.lower()
            if suffix in IMAGE_SUFFIXES:
                image_dirs.setdefault(directory, []).append(item)
            elif suffix in POINTCLOUD_SUFFIXES:
                lidar_dirs.setdefault(directory, []).append(item)
            elif suffix in _CONTAINER_SUFFIXES:
                containers[suffix] += 1
            elif suffix in CALIB_SUFFIXES or suffix == ".csv":
                if boxes_source is None and looks_like_boxes_json(item):
                    boxes_source, boxes_kind = item, "json"
                    groups.append(
                        FileGroup(
                            "cuboids", _rel(root, item), 1, True, f"box 3D JSON ({item.name})"
                        )
                    )
                    continue
                if timestamps_us is None and "time" in item.stem.lower():
                    ts = parse_timestamps_file(item)
                    if ts is not None:
                        timestamps_us = ts
                        timestamps_path = item
                        groups.append(
                            FileGroup(
                                "timestamps",
                                _rel(root, item),
                                len(ts),
                                True,
                                f"{len(ts)} mốc thời gian",
                            )
                        )
                        continue
                pose_parsed = parse_pose_file(item)
                if pose_parsed is not None:
                    if pose_parsed.error:
                        errors.append(f"{_rel(root, item)}: {pose_parsed.error}")
                        groups.append(
                            FileGroup(
                                "ego_pose",
                                _rel(root, item),
                                0,
                                False,
                                pose_parsed.error,
                                errors=[pose_parsed.error],
                            )
                        )
                    else:
                        pose_sources.append(pose_parsed)
                        groups.append(
                            FileGroup(
                                "ego_pose",
                                _rel(root, item),
                                len(pose_parsed.poses),
                                True,
                                f"{pose_parsed.format} ({len(pose_parsed.poses)} khung)",
                            )
                        )
                    continue
                intr_found, ext_found = parse_calib_file(item)
                for intr in intr_found:
                    calib_intrinsics.append((item, intr))
                for ext in ext_found:
                    calib_extrinsics.append((item, ext))
                if intr_found:
                    groups.append(
                        FileGroup(
                            "intrinsics",
                            _rel(root, item),
                            len(intr_found),
                            True,
                            ", ".join(i.model for i in intr_found),
                        )
                    )
                if ext_found:
                    groups.append(
                        FileGroup(
                            "extrinsics",
                            _rel(root, item),
                            len(ext_found),
                            True,
                            f"{len(ext_found)} ma trận SE(3)",
                        )
                    )
                if timestamps_us is None and not intr_found and not ext_found:
                    ts = parse_timestamps_file(item)
                    if ts is not None:
                        timestamps_us = ts
                        timestamps_path = item
                        groups.append(
                            FileGroup(
                                "timestamps",
                                _rel(root, item),
                                len(ts),
                                True,
                                f"{len(ts)} mốc thời gian",
                            )
                        )

    # Nếu chưa thấy thư mục pose theo tên, thử mọi thư mục có >= 2 file .txt 4x4 chưa gắn nhãn
    if not pose_sources:
        for directory in visited_dirs:
            if directory == root or directory in pose_dir_set or directory in box_dir_set:
                continue
            if any(w in directory.name.lower() for w in ("calib", "intr", "extr")):
                continue
            parsed_dir = parse_pose_directory(directory)
            if parsed_dir is not None and not parsed_dir.error and len(parsed_dir.poses) >= 2:
                pose_sources.append(parsed_dir)
                groups.append(
                    FileGroup(
                        "ego_pose",
                        _rel(root, directory),
                        len(parsed_dir.poses),
                        True,
                        f"thư mục {len(parsed_dir.poses)} ma trận 4×4",
                    )
                )
                break

    # Áp dụng override cho thư mục ảnh trước khi phân tách camera (nếu người dùng chọn thủ công)
    if "images" in overrides and overrides["images"].valid:
        ov_images = overrides["images"].payload
        if isinstance(ov_images, dict):
            image_dirs = dict(ov_images)

    # Nhận diện thêm các thư mục phụ trợ có sẵn (sky_masks, dynamic_masks, smpl, road)
    optional_dirs = detect_optional_dirs(root)
    sky_masks_dir: Optional[Path] = (
        optional_dirs["sky_masks"][0] if "sky_masks" in optional_dirs else None
    )
    dynamic_masks_dir: Optional[Path] = (
        optional_dirs["dynamic_masks"][0] if "dynamic_masks" in optional_dirs else None
    )
    smpl_dir: Optional[Path] = optional_dirs["smpl"][0] if "smpl" in optional_dirs else None
    road_source: Optional[Path] = optional_dirs["road"][0] if "road" in optional_dirs else None

    # Phân tách ảnh theo camera và mask (tách riêng sky_mask, dynamic_mask khỏi ego_mask)
    camera_image_groups: list[tuple[str, Path, list[Path], tuple[int, int]]] = []
    ego_masks: dict[str, Path] = {}
    ego_masks_path: Optional[str] = None
    for directory, img_list in sorted(image_dirs.items()):
        img_list.sort(key=lambda p: natural_sort_key(p.name))
        try:
            rel_parts = directory.relative_to(root).parts
        except ValueError:
            rel_parts = (directory.name,)
        low_parts = {part.lower() for part in rel_parts}
        if any("sky" in part and "mask" in part for part in low_parts):
            if sky_masks_dir is None:
                sky_masks_dir = _mask_root(root, rel_parts, "sky", directory)
            groups.append(
                FileGroup(
                    "sky_masks",
                    _rel(root, directory),
                    len(img_list),
                    True,
                    f"{len(img_list)} ảnh mask bầu trời",
                )
            )
            continue
        if any("dynamic" in part and "mask" in part for part in low_parts):
            if dynamic_masks_dir is None:
                dynamic_masks_dir = _mask_root(root, rel_parts, "dynamic", directory)
            groups.append(
                FileGroup(
                    "dynamic_masks",
                    _rel(root, directory),
                    len(img_list),
                    True,
                    f"{len(img_list)} ảnh mặt nạ vật động",
                )
            )
            continue
        if "mask" in directory.name.lower():
            for mask_file in img_list:
                ego_masks[mask_file.stem.lower()] = mask_file
            ego_masks_path = _rel(root, directory)
            groups.append(
                FileGroup(
                    "ego_mask",
                    ego_masks_path,
                    len(img_list),
                    True,
                    f"{len(img_list)} mask thân xe",
                )
            )
            continue
        fallback_name = directory.name if directory != root else "cam_0"
        for cam_name, cam_files in _split_shared_image_dir(directory, img_list, fallback_name):
            # Kiểm tra toàn bộ header ảnh (<= 200 ảnh) hoặc mẫu đều 64 ảnh để bắt ảnh hỏng
            sample_errs: list[str] = []
            resolution: Optional[tuple[int, int]] = None
            for sample in _sample_paths(cam_files, 200):
                size = read_image_size(sample)
                if size is None:
                    sample_errs.append(f"ảnh hỏng: {sample.name}")
                elif resolution is None:
                    resolution = size
                elif size != resolution:
                    sample_errs.append(f"lệch độ phân giải ở {sample.name}: {size[0]}x{size[1]}")
            valid = resolution is not None and not sample_errs
            rel_label = _rel(root, directory)
            if cam_name != fallback_name:
                rel_label = f"{rel_label} ({cam_name})"
            if sample_errs:
                errors.extend(f"{rel_label}: {e}" for e in sample_errs[:5])
            groups.append(
                FileGroup(
                    role="images",
                    path=rel_label,
                    count=len(cam_files),
                    valid=valid,
                    detail=f"{len(cam_files)} ảnh"
                    + (f" ({resolution[0]}×{resolution[1]})" if resolution else ""),
                    camera_hint=cam_name,
                    resolution=resolution,
                    errors=sample_errs[:5],
                )
            )
            if resolution is not None:
                camera_image_groups.append((cam_name, directory, cam_files, resolution))

    # Kiểm tra các nhóm LiDAR
    chosen_lidar: list[Path] = []
    chosen_lidar_path: Optional[str] = None
    for directory, pc_files in sorted(lidar_dirs.items()):
        pc_files.sort(key=lambda p: natural_sort_key(p.name))
        sample_info = [inspect_pointcloud(p) for p in _sample_paths(pc_files, 3)]
        bad = [info.error for info in sample_info if not info.valid and info.error]
        valid = bool(sample_info) and all(info.valid for info in sample_info)
        fmt = sample_info[0].format if sample_info else "?"
        pts = sample_info[0].num_points if sample_info else 0
        groups.append(
            FileGroup(
                role="lidar",
                path=_rel(root, directory),
                count=len(pc_files),
                valid=valid,
                detail=f"{len(pc_files)} file .{fmt} (~{pts} điểm/khung)",
                errors=bad,
            )
        )
        if valid and len(pc_files) > len(chosen_lidar):
            chosen_lidar = pc_files
            chosen_lidar_path = _rel(root, directory)
        elif bad:
            errors.append(f"{_rel(root, directory)}: {bad[0]}")

    # Nối các đường dẫn người dùng chọn thủ công (role_overrides) đã vượt qua kiểm định
    for role, ov in overrides.items():
        if not ov.valid:
            continue
        if role == "intrinsics" and isinstance(ov.payload, list):
            calib_intrinsics = list(ov.payload)
            groups.append(FileGroup("intrinsics", ov.display_path, ov.count, True, ov.detail))
        elif role == "extrinsics" and isinstance(ov.payload, list):
            calib_extrinsics = list(ov.payload)
            groups.append(FileGroup("extrinsics", ov.display_path, ov.count, True, ov.detail))
        elif role == "ego_pose" and isinstance(ov.payload, ParsedPoses):
            pose_sources = [ov.payload]
            groups.append(FileGroup("ego_pose", ov.display_path, ov.count, True, ov.detail))
        elif role == "timestamps" and isinstance(ov.payload, list):
            timestamps_us = list(ov.payload)
            timestamps_path = ov.path
            groups.append(FileGroup("timestamps", ov.display_path, ov.count, True, ov.detail))
        elif role == "lidar" and isinstance(ov.payload, list):
            chosen_lidar = list(ov.payload)
            chosen_lidar_path = ov.display_path
            groups.append(FileGroup("lidar", ov.display_path, ov.count, True, ov.detail))
        elif role == "ego_masks" and isinstance(ov.payload, dict):
            ego_masks.update(ov.payload)
            ego_masks_path = ov.display_path
            groups.append(FileGroup("ego_mask", ov.display_path, ov.count, True, ov.detail))
        elif role == "instances" and isinstance(ov.payload, tuple):
            boxes_source, boxes_kind = ov.payload
            groups.append(FileGroup("cuboids", ov.display_path, ov.count, True, ov.detail))
        elif role == "sky_masks" and isinstance(ov.payload, Path):
            sky_masks_dir = ov.payload
            groups.append(FileGroup("sky_masks", ov.display_path, ov.count, True, ov.detail))
        elif role == "dynamic_masks" and isinstance(ov.payload, Path):
            dynamic_masks_dir = ov.payload
            groups.append(FileGroup("dynamic_masks", ov.display_path, ov.count, True, ov.detail))
        elif role == "smpl" and isinstance(ov.payload, Path):
            smpl_dir = ov.payload
            groups.append(FileGroup("smpl", ov.display_path, ov.count, True, ov.detail))
        elif role == "road" and isinstance(ov.payload, Path):
            road_source = ov.payload
            groups.append(FileGroup("road", ov.display_path, ov.count, True, ov.detail))

    def _detected_map(final_frames: int) -> dict[str, tuple[str, Optional[str], str]]:
        detected: dict[str, tuple[str, Optional[str], str]] = {}
        if camera_image_groups:
            cam_paths = ", ".join(_rel(root, g[1]) for g in camera_image_groups[:3])
            if len(camera_image_groups) > 3:
                cam_paths += ", ..."
            detected["images"] = (
                "ok",
                cam_paths,
                f"{len(camera_image_groups)} camera, {final_frames} khung",
            )
        if calib_intrinsics:
            detected["intrinsics"] = (
                "ok",
                _rel(root, calib_intrinsics[0][0]),
                f"{len(calib_intrinsics)} camera ("
                + ", ".join(i.model for _, i in calib_intrinsics[:3])
                + ")",
            )
        if calib_extrinsics:
            detected["extrinsics"] = (
                "ok",
                _rel(root, calib_extrinsics[0][0]),
                f"{len(calib_extrinsics)} ma trận SE(3)",
            )
        if pose_sources:
            p0 = pose_sources[0]
            detected["ego_pose"] = (
                "ok",
                _rel(root, p0.source),
                f"{p0.format} ({len(p0.poses)} khung)",
            )
        if timestamps_us is not None:
            ts_label = _rel(root, timestamps_path) if timestamps_path else "trong file pose"
            detected["timestamps"] = ("ok", ts_label, f"{len(timestamps_us)} mốc thời gian")
        if chosen_lidar:
            detected["lidar"] = (
                "ok",
                chosen_lidar_path or _rel(root, chosen_lidar[0].parent),
                f"{len(chosen_lidar)} khung LiDAR",
            )
        if ego_masks:
            detected["ego_masks"] = (
                "ok",
                ego_masks_path,
                f"{len(ego_masks)} mask thân xe",
            )
        if sky_masks_dir is not None:
            detected["sky_masks"] = (
                "ok",
                _rel(root, sky_masks_dir),
                optional_dirs["sky_masks"][1] if "sky_masks" in optional_dirs else "mask bầu trời",
            )
        if boxes_source is not None:
            detected["instances"] = (
                "ok",
                _rel(root, boxes_source),
                f"box 3D ({boxes_kind})",
            )
        if dynamic_masks_dir is not None:
            detected["dynamic_masks"] = (
                "ok",
                _rel(root, dynamic_masks_dir),
                optional_dirs["dynamic_masks"][1]
                if "dynamic_masks" in optional_dirs
                else "mặt nạ vật động",
            )
        if smpl_dir is not None:
            detected["smpl"] = (
                "ok",
                _rel(root, smpl_dir),
                optional_dirs["smpl"][1] if "smpl" in optional_dirs else "dữ liệu SMPL",
            )
        if road_source is not None:
            detected["road"] = (
                "ok",
                _rel(root, road_source),
                optional_dirs["road"][1] if "road" in optional_dirs else "bản đồ đường",
            )
        return detected

    for suffix, count in containers.items():
        groups.append(
            FileGroup(
                role="container_unsupported",
                path=f"*{suffix}",
                count=count,
                valid=False,
                detail=_CONTAINER_SUFFIXES[suffix],
            )
        )

    # Kiểm tra các thành phần tối thiểu
    missing: list[str] = []
    if not camera_image_groups:
        missing.append("ảnh camera (.jpg/.png)")
    if not calib_intrinsics:
        missing.append("thông số nội tại camera (intrinsics)")
    if not pose_sources:
        missing.append("quỹ đạo xe (ego_pose)")
    if len(camera_image_groups) > 1 and not calib_extrinsics:
        missing.append("vị trí gắn giữa các camera (extrinsics)")

    if missing:
        notes = []
        if containers:
            notes.append(
                "phát hiện gói dữ liệu chưa giải nén: "
                + "; ".join(
                    f"{cnt} file {suf} ({_CONTAINER_SUFFIXES[suf]})"
                    for suf, cnt in containers.items()
                )
            )
        est_frames = min((len(c[2]) for c in camera_image_groups), default=0)
        return ProbeReport(
            root=root,
            kind="insufficient",
            status="insufficient",
            confidence="low",
            tree=tree,
            groups=groups,
            cameras=[c[0] for c in camera_image_groups],
            num_frames=est_frames,
            has_lidar=bool(chosen_lidar),
            has_cuboids=boxes_source is not None,
            missing=missing,
            errors=errors,
            notes=notes,
            checklist=build_checklist(
                _detected_map(est_frames),
                num_cameras=len(camera_image_groups),
                overrides=overrides,
                has_instances=boxes_source is not None,
            ),
            sky_masks_dir=sky_masks_dir,
            dynamic_masks_dir=dynamic_masks_dir,
            smpl_dir=smpl_dir,
            road_source=road_source,
        )

    # Ghép cặp từng camera ảnh ↔ intrinsics ↔ extrinsics
    intr_only = [item for _, item in calib_intrinsics]
    ext_only = [item for _, item in calib_extrinsics]
    used_intr: set[int] = set()
    used_ext: set[int] = set()
    matched: list[MatchedCamera] = []
    notes: list[str] = []
    for idx, (cam_name, _, img_list, res) in enumerate(camera_image_groups):
        i_idx = _match_by_hint(cam_name, idx, intr_only, used_intr, res)
        if i_idx is None:
            missing.append(f"intrinsics cho camera {cam_name}")
            continue
        used_intr.add(i_idx)
        intr = intr_only[i_idx]

        if ext_only:
            e_idx = _match_by_hint(cam_name, idx, ext_only, used_ext)
            if e_idx is None:
                missing.append(f"extrinsics cho camera {cam_name}")
                continue
            used_ext.add(e_idx)
            ext = ext_only[e_idx]
        else:
            # 1 camera duy nhất không có file extrinsics riêng -> đặt đơn vị (cam = ego)
            ext = ParsedExtrinsics(cam_name, identity_se3(), "cam_to_ego", True, "opencv", True)
            notes.append(
                f"{cam_name}: không có file extrinsics riêng, dùng ma trận đơn vị (camera = ego)"
            )

        mask = ego_masks.get(cam_name.lower())
        matched.append(MatchedCamera(cam_name, img_list, res, intr, ext, mask))

    if missing or not matched:
        est_frames = min((len(c[2]) for c in camera_image_groups), default=0)
        return ProbeReport(
            root=root,
            kind="insufficient",
            status="insufficient",
            confidence="low",
            tree=tree,
            groups=groups,
            cameras=[c[0] for c in camera_image_groups],
            num_frames=est_frames,
            has_lidar=bool(chosen_lidar),
            has_cuboids=boxes_source is not None,
            missing=missing,
            errors=errors,
            notes=notes,
            checklist=build_checklist(
                _detected_map(est_frames),
                num_cameras=len(camera_image_groups),
                overrides=overrides,
                has_instances=boxes_source is not None,
            ),
            sky_masks_dir=sky_masks_dir,
            dynamic_masks_dir=dynamic_masks_dir,
            smpl_dir=smpl_dir,
            road_source=road_source,
        )

    # Chọn nguồn pose có số khung khớp nhất với số khung ảnh và tự đồng bộ nếu rớt khung
    img_frame_count = min(len(m.image_files) for m in matched)
    best_pose = min(pose_sources, key=lambda p: abs(len(p.poses) - img_frame_count))
    matched, best_pose, chosen_lidar, timestamps_us, align_note = _align_streams(
        matched, best_pose, chosen_lidar, timestamps_us
    )
    if align_note:
        notes.append(align_note)
    num_frames = min(min(len(m.image_files) for m in matched), len(best_pose.poses))
    if chosen_lidar:
        num_frames = min(num_frames, len(chosen_lidar))
    if timestamps_us is None:
        timestamps_us = best_pose.timestamps_us
    if timestamps_us is not None and len(timestamps_us) < num_frames:
        timestamps_us = None
    if timestamps_path is not None and timestamps_us is not None:
        timestamps_us = timestamps_us[:num_frames]

    # Xác định các điểm mơ hồ (chỉ hỏi khi file calib không ghi nhãn rõ)
    need_dir = any(not m.extrinsics.direction_explicit for m in matched)
    need_conv = any(not m.extrinsics.convention_explicit for m in matched)
    suggested_dir = matched[0].extrinsics.direction
    suggested_conv = matched[0].extrinsics.convention

    if (need_dir or need_conv) and chosen_lidar:
        v_dir, v_conv, v_ok, v_note = _verify_convention_with_lidar(
            chosen_lidar[0], matched[0].intrinsics, matched[0].resolution, matched[0].extrinsics
        )
        if v_note:
            notes.append(v_note)
        suggested_dir, suggested_conv = v_dir, v_conv
        if v_ok:
            need_dir = False
            need_conv = False
            matched = [
                MatchedCamera(
                    m.camera_id,
                    m.image_files,
                    m.resolution,
                    m.intrinsics,
                    ParsedExtrinsics(
                        m.extrinsics.camera_hint,
                        m.extrinsics.matrix,
                        v_dir if not m.extrinsics.direction_explicit else m.extrinsics.direction,
                        True,
                        v_conv
                        if not m.extrinsics.convention_explicit
                        else m.extrinsics.convention,
                        True,
                    ),
                    m.ego_mask,
                )
                for m in matched
            ]

    ambiguities: list[Ambiguity] = []
    if need_dir:
        ambiguities.append(
            Ambiguity(
                field="extrinsics_direction",
                message="file extrinsics không ghi nhãn chiều ma trận (camera→ego hay ego→camera)",
                choices=["cam_to_ego", "ego_to_cam"],
                suggested=suggested_dir,
            )
        )
    if need_conv:
        ambiguities.append(
            Ambiguity(
                field="coordinate_convention",
                message="file extrinsics không ghi hệ trục camera (OpenCV hay FLU/ROS)",
                choices=["opencv", "flu", "opengl"],
                suggested=suggested_conv,
            )
        )
    if any(not m.intrinsics.model_explicit for m in matched):
        ambiguities.append(
            Ambiguity(
                field="camera_model",
                message="thông số méo gồm 4 hệ số không ghi nhãn mô hình ống kính",
                choices=["opencv_pinhole", "opencv_fisheye"],
                suggested="opencv_pinhole",
            )
        )

    cam_models = [m.intrinsics.model for m in matched]
    extra_warnings = [a.message for a in ambiguities]
    readiness = assess_probe_readiness(
        cam_models,
        num_frames,
        has_lidar=bool(chosen_lidar),
        has_cuboids=boxes_source is not None,
        extra_warnings=extra_warnings,
        camera_ids=[m.camera_id for m in matched],
    )
    status = "needs_confirmation" if ambiguities else "ready"
    confidence = "medium" if ambiguities else "high"
    checklist = build_checklist(
        _detected_map(num_frames),
        num_cameras=len(matched),
        overrides=overrides,
        has_instances=boxes_source is not None,
    )
    sky_masks_dir = _check_mask_mapping(checklist, "sky_masks", sky_masks_dir, matched, num_frames)
    if boxes_source is not None and dynamic_masks_dir is not None:
        # Như tiền xử lý DriveStudio/OmniRe: có box 3D thì mask vật động luôn chiếu từ box (đồng bộ
        # với box và track id); thư mục mask có sẵn bị bỏ qua, báo rõ thay vì im lặng.
        for item in checklist:
            if item.role == "dynamic_masks":
                item.status = "ok"
                item.detail = (
                    f"tự chiếu từ box 3D khi nạp cảnh (như DriveStudio); bỏ qua {item.path}"
                )
                item.path = None
                item.auto_hint = None
                item.auto_hint_key = None
        dynamic_masks_dir = None
    dynamic_masks_dir = _check_mask_mapping(
        checklist, "dynamic_masks", dynamic_masks_dir, matched, num_frames
    )
    return ProbeReport(
        root=root,
        kind="unstructured",
        status=status,
        confidence=confidence,
        tree=tree,
        groups=groups,
        cameras=[m.camera_id for m in matched],
        camera_models=cam_models,
        num_frames=num_frames,
        has_lidar=bool(chosen_lidar),
        has_cuboids=boxes_source is not None,
        ambiguities=ambiguities,
        errors=errors,
        notes=notes,
        method_readiness=readiness,
        checklist=checklist,
        matched_cameras=matched,
        lidar_files=chosen_lidar[:num_frames],
        poses=best_pose,
        timestamps_us=timestamps_us[:num_frames] if timestamps_us else None,
        boxes_source=boxes_source,
        boxes_kind=boxes_kind,
        sky_masks_dir=sky_masks_dir,
        dynamic_masks_dir=dynamic_masks_dir,
        smpl_dir=smpl_dir,
        road_source=road_source,
    )
