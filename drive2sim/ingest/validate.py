"""Kiểm tra một thư mục cảnh sau ingest và ghi ``reports/validation.json``.

Theo cách NVIDIA kiểm tra dữ liệu (ARCHITECTURE mục 4.2): không phép kiểm tra nào đủ một mình,
nên đi từ rẻ tới kỹ. File này làm tầng rẻ: kiểm tra **cấu trúc** của thư mục cảnh so với
manifest. Tầng kỹ hơn, chiếu LiDAR lên ảnh, chưa có; báo cáo ghi rõ điều đó bằng một mục
``info`` để người đọc không tưởng dữ liệu đã được kiểm tra hình học.

File này chứa:
- ``validate_scene``: chạy mọi phép kiểm tra, trả về ``ValidationReport`` (CONTRACTS mục 3.2).

Các phép kiểm tra, mỗi lỗi gộp theo camera để báo cáo không dài theo số khung:
- ``images.missing`` (lỗi): thiếu ảnh của một camera ở một số khung.
- ``images.unreadable`` (lỗi): ảnh đầu của camera không đọc được kích thước.
- ``images.resolution`` (cảnh báo): ảnh có kích thước khác manifest.
- ``calib.intrinsics_missing`` (lỗi): thiếu ``intrinsics/<camera>.txt``.
- ``calib.extrinsics_missing`` (lỗi): thiếu cả ``extrinsics/<camera>.txt`` lẫn extrinsics theo
  từng khung ``extrinsics/<khung>_<camera>.txt``.
- ``pose.missing`` (lỗi): có ``ego_pose/`` nhưng thiếu pose ở một số khung.
- ``lidar.missing`` (cảnh báo): manifest có LiDAR nhưng thiếu file ở một số khung.
- ``objects.unreadable`` (lỗi): file ``instances/*.json`` không đọc được.
- ``projection.not_run`` (thông tin): chưa chiếu LiDAR lên ảnh (chưa có
  ``reports/lidar_check.json``).
- ``projection.camera_sparse`` (cảnh báo): một camera gần như không có điểm LiDAR so với camera
  nhiều điểm nhất: dấu hiệu extrinsics sai hướng, sai vị trí, sai đơn vị.

Không bắt được: lệch nhỏ vài pixel, và calib của hai camera bị đổi chỗ cho nhau (cả hai vẫn đứng
thẳng, vẫn thấy LiDAR); hai lỗi này chỉ thấy khi xem ảnh chồng.
- ``projection.depth_range`` (cảnh báo): độ sâu trung vị của điểm LiDAR trên ảnh vô lý (dấu hiệu
  sai đơn vị, sai tỉ lệ).
- ``projection.camera_tilt`` (cảnh báo): camera nghiêng quá ``MAX_CAMERA_TILT_DEG`` so với các
  camera khác (``tilt_deg`` của ``reports/rig.json``): dấu hiệu extrinsics xoay sai. Phép này bắt
  được lỗi xoay của camera mắt cá: camera mắt cá nhìn rất rộng nên vẫn thấy nhiều điểm LiDAR dù bị
  khai quay sai.
- ``projection.done`` (thông tin): đã chiếu LiDAR lên ảnh; lệch nhỏ vài pixel không đo tự động,
  xem ảnh chồng ở trang cảnh.
- ``ingest.camera_skipped``: converter bỏ một camera của nguồn (``cameras_skipped`` dạng
  ``{camera: lý do}`` trong ``reports/ingest.json``, hiện có ở PHENIKAA). Cảnh báo khi camera có
  ảnh nhưng thiếu ở một số mốc (mất dữ liệu); thông tin khi nguồn không có ảnh của camera đó hoặc
  người dùng không chọn nó.
- ``converter.outdated`` (cảnh báo): cảnh được ingest bằng converter cũ (phiên bản đầu ra trong
  manifest khác phiên bản hiện tại, ``outdated_output_version``); cảnh vẫn dùng được.
- ``timestamps.missing`` (cảnh báo): thiếu ``timestamps.txt`` (cảnh ingest trước khi converter ghi
  mốc thời gian; ghi bù bằng ``d2s scene timestamps``).
- ``timestamps.invalid`` (lỗi): ``timestamps.txt`` không đọc được, có dòng không phải số nguyên,
  số dòng khác số khung trong manifest, hoặc mốc không tăng ngặt.
"""

import json
import math
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from drive2sim.core.schema import SCHEMA_VERSIONS, Check, Manifest, ReportSummary, ValidationReport
from drive2sim.engine.workdir import KAGGLE_SCENE_FILE
from drive2sim.ingest.images import read_image_size
from drive2sim.ingest.manifest import frame_indices, outdated_message, outdated_output_version

_SHOWN_FRAMES = 10
_LIDAR_FLOATS_DEFAULT = 4
_LIDAR_FLOATS = {"waymo": 14, "pandaset": 5, "nuplan": 6}
"""Số float32 mỗi điểm trong ``lidar/*.bin`` theo dataset, như loader đọc (recon/data/loaders):
Waymo của DriveStudio ghi gốc tia, điểm, flow... 14 số; PandaSet 5; nuPlan 6; còn lại x, y, z,
cường độ (4)."""
_SAMPLE_LIMIT = 200
_SE3_TOL = 5e-2
_POSE_JUMP_MIN_M = 5.0
_POSE_JUMP_RATIO = 5.0
_POSE_JUMP_DEG = 45.0
_TIMESTAMP_JITTER_RATIO = 3.0
_FTHETA_REQUIRED_KEYS = (
    "resolution",
    "principal_point",
    "reference_poly",
    "pixeldist_to_angle_poly",
    "angle_to_pixeldist_poly",
    "max_angle",
    "linear_cde",
)


def _check(
    check_id: str,
    severity: str,
    message: str,
    camera_id: Optional[str] = None,
    missing: Optional[list[int]] = None,
) -> Check:
    """Tạo một mục kiểm tra; với danh sách khung thiếu thì ghi số lượng và 10 khung đầu."""
    details: dict[str, object] = {}
    frame_index = None
    if missing:
        details = {"count": len(missing), "frames": missing[:_SHOWN_FRAMES]}
        frame_index = missing[0]
    return Check(
        check_id=check_id,
        severity=severity,  # type: ignore[arg-type]
        message=message,
        camera_id=camera_id,
        frame_index=frame_index,
        details=details,
    )


def _missing(expected: range, present: set[int]) -> list[int]:
    """Các khung trong ``expected`` không có trong ``present``."""
    return [frame for frame in expected if frame not in present]


def _frames_in(directory: Path, pattern: str) -> set[int]:
    """Đọc chỉ số khung từ tên file ``<khung>.<đuôi>`` hoặc ``<khung>_...`` trong một thư mục."""
    frames = set()
    for path in directory.glob(pattern):
        head = path.stem.split("_", 1)[0]
        if head.isdigit():
            frames.add(int(head))
    return frames


def _sample_indices(items: Sequence[int], limit: int = _SAMPLE_LIMIT) -> list[int]:
    """Lấy mẫu đều tối đa ``limit`` chỉ số (luôn gồm đầu và cuối) để kiểm tra nhanh."""
    if len(items) <= limit:
        return list(items)
    step = (len(items) - 1) / (limit - 1)
    chosen = sorted({items[round(i * step)] for i in range(limit)})
    return chosen


def _parse_floats(path: Path) -> Optional[list[float]]:
    """Đọc mọi số thực hữu hạn từ một file văn bản; trả ``None`` nếu lỗi hoặc có NaN/Inf."""
    try:
        tokens = path.read_text(encoding="utf-8").split()
    except OSError:
        return None
    if not tokens:
        return None
    values: list[float] = []
    for token in tokens:
        try:
            num = float(token)
        except ValueError:
            return None
        if not math.isfinite(num):
            return None
        values.append(num)
    return values


def _is_se3_matrix(values: Sequence[float], tol: float = _SE3_TOL) -> bool:
    """Kiểm tra 12 số (3×4) hoặc 16 số (4×4) có lập thành phép biến đổi cứng SE(3) hợp lệ không."""
    if len(values) not in (12, 16):
        return False
    rows = [values[i * 4 : i * 4 + 4] for i in range(3)]
    if len(values) == 16:
        last = values[12:16]
        expected = (0.0, 0.0, 0.0, 1.0)
        if any(abs(a - b) > tol for a, b in zip(last, expected)):
            return False
    r = [row[:3] for row in rows]
    for i in range(3):
        for j in range(3):
            dot = sum(r[k][i] * r[k][j] for k in range(3))
            target = 1.0 if i == j else 0.0
            if abs(dot - target) > tol:
                return False
    det = (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )
    return abs(det - 1.0) <= tol


def _validate_intrinsics_file(path: Path, model: str, camera_id: str) -> Optional[Check]:
    """Kiểm tra nội dung file ``intrinsics/<idx>.txt``: đủ số phần tử, hữu hạn, ``fx, fy > 0``."""
    values = _parse_floats(path)
    if values is None:
        return _check(
            "calib.intrinsics_invalid",
            "error",
            f"intrinsics/{path.name} của {camera_id} không đọc được hoặc có NaN/Inf",
            camera_id,
        )
    if model == "opencv_fisheye" and len(values) != 8:
        return _check(
            "calib.intrinsics_invalid",
            "error",
            f"intrinsics/{path.name} của {camera_id} (opencv_fisheye) cần 8 số, có {len(values)}",
            camera_id,
        )
    if len(values) < 4:
        return _check(
            "calib.intrinsics_invalid",
            "error",
            f"intrinsics/{path.name} của {camera_id} có quá ít giá trị ({len(values)})",
            camera_id,
        )
    if values[0] <= 0 or values[1] <= 0:
        return _check(
            "calib.intrinsics_invalid",
            "error",
            f"intrinsics/{path.name} của {camera_id} có tiêu cự không dương "
            f"(fx={values[0]}, fy={values[1]})",
            camera_id,
        )
    return None


def _validate_ftheta_payload(payload: object) -> Optional[str]:
    """Kiểm tra trường và kiểu giá trị số của file F-theta JSON; trả lý do lỗi nếu sai."""
    if not isinstance(payload, dict):
        return "không phải đối tượng JSON"
    missing_keys = [key for key in _FTHETA_REQUIRED_KEYS if key not in payload]
    if missing_keys:
        return f"thiếu trường F-theta: {', '.join(missing_keys)}"
    try:
        max_angle = float(payload["max_angle"])
        if not math.isfinite(max_angle) or max_angle <= 0:
            return "max_angle phải là số dương hữu hạn"
        for key in ("resolution", "principal_point", "linear_cde"):
            arr = payload[key]
            if not isinstance(arr, list) or not all(
                isinstance(v, (int, float)) and math.isfinite(float(v)) for v in arr
            ):
                return f"trường {key} chứa giá trị không hợp lệ"
        for key in ("pixeldist_to_angle_poly", "angle_to_pixeldist_poly"):
            arr = payload[key]
            if (
                not isinstance(arr, list)
                or not arr
                or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in arr)
            ):
                return f"đa thức {key} rỗng hoặc chứa giá trị không hợp lệ"
    except (TypeError, ValueError):
        return "giá trị số trong file F-theta không hợp lệ"
    return None


def _pose_checks(scene_dir: Path, frames: range, uses_static_extrinsics: bool) -> list[Check]:
    """Kiểm tra ``ego_pose/``: đủ khung, SE(3) hợp lệ và bước nhảy pose bất thường."""
    pose_dir = scene_dir / "ego_pose"
    if not pose_dir.is_dir():
        if uses_static_extrinsics:
            return [
                _check(
                    "pose.missing",
                    "error",
                    "thiếu thư mục ego_pose/ (bắt buộc khi extrinsics cố định theo camera)",
                )
            ]
        return []
    present = sorted(_frames_in(pose_dir, "*.txt"))
    missing = _missing(frames, set(present))
    checks: list[Check] = []
    if missing:
        checks.append(_check("pose.missing", "error", "thiếu pose xe", missing=missing))
    invalid_frames: list[int] = []
    poses: list[tuple[int, list[float]]] = []
    for frame in present:
        values = _parse_floats(pose_dir / f"{frame:03d}.txt")
        if values is None or not _is_se3_matrix(values):
            invalid_frames.append(frame)
        else:
            poses.append((frame, values))
    if invalid_frames:
        checks.append(
            _check(
                "pose.invalid",
                "error",
                "ego_pose không phải ma trận SE(3) hợp lệ hoặc có NaN/Inf",
                missing=invalid_frames,
            )
        )
    if len(poses) >= 3:
        steps: list[tuple[int, float, float]] = []
        for idx in range(1, len(poses)):
            _, prev = poses[idx - 1]
            frame, curr = poses[idx]
            dx = curr[3] - prev[3]
            dy = curr[7] - prev[7]
            dz = curr[11] - prev[11]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            trace = sum(prev[r * 4 + c] * curr[r * 4 + c] for r in range(3) for c in range(3))
            cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
            deg = math.degrees(math.acos(cos_theta))
            steps.append((frame, dist, deg))
        dists = sorted(s[1] for s in steps)
        median_dist = dists[len(dists) // 2]
        jump_limit = max(_POSE_JUMP_MIN_M, _POSE_JUMP_RATIO * median_dist)
        jumped = [frame for frame, dist, deg in steps if dist > jump_limit or deg > _POSE_JUMP_DEG]
        if jumped:
            max_dist = max(s[1] for s in steps)
            max_deg = max(s[2] for s in steps)
            checks.append(
                Check(
                    check_id="quality.pose_jump",
                    severity="warning",
                    message=(
                        f"quỹ đạo ego_pose nhảy bất thường tại {len(jumped)} khung "
                        f"(tối đa {max_dist:.1f} m, {max_deg:.1f}° giữa hai khung liên tiếp): "
                        "kiểm tra lỗi GNSS/SLAM hoặc sai thứ tự khung"
                    ),
                    frame_index=jumped[0],
                    details={
                        "count": len(jumped),
                        "frames": jumped[:_SHOWN_FRAMES],
                        "max_step_m": round(max_dist, 3),
                        "max_step_deg": round(max_deg, 2),
                    },
                )
            )
    return checks


def validate_scene(scene_dir: Path, manifest: Manifest) -> ValidationReport:
    """Kiểm tra cấu trúc và tính hợp lệ nội dung của một thư mục cảnh so với manifest.

    Args:
        scene_dir: Thư mục cảnh ``data/<scene_id>/``.
        manifest: Manifest của cảnh.

    Returns:
        Báo cáo kiểm tra; ``summary.errors > 0`` nghĩa là cảnh không dùng được.

    Raises:
        ValueError: Nếu cảnh chỉ có trên Kaggle (``kaggle_scene.json``): máy không có ảnh, LiDAR
            để kiểm tra; báo cáo đã kiểm lúc ingest trên Kaggle nằm trong ``reports/``.
    """
    if (scene_dir / KAGGLE_SCENE_FILE).is_file():
        raise ValueError(
            f"cảnh {scene_dir.name} chỉ có trên Kaggle; báo cáo kiểm tra lúc ingest ở "
            "reports/validation.json"
        )
    checks: list[Check] = []
    frames = range(manifest.timeline.num_frames)
    uses_static_extrinsics = False
    for index, camera in enumerate(manifest.cameras):
        camera_id = camera.camera_id
        present_frames = frame_indices(scene_dir, index)
        missing = _missing(frames, set(present_frames))
        if missing:
            checks.append(
                _check("images.missing", "error", f"thiếu ảnh của {camera_id}", camera_id, missing)
            )
        unreadable_frames: list[int] = []
        mismatched_size: Optional[tuple[int, int]] = None
        mismatched_frames: list[int] = []
        for frame in _sample_indices(present_frames):
            found = sorted((scene_dir / "images").glob(f"{frame:03d}_{index}.*"))
            if not found:
                continue
            size = read_image_size(found[0])
            if size is None:
                unreadable_frames.append(frame)
            elif list(size) != list(camera.resolution):
                if mismatched_size is None:
                    mismatched_size = size
                mismatched_frames.append(frame)
        if unreadable_frames:
            checks.append(
                _check(
                    "images.unreadable",
                    "error",
                    f"không đọc được ảnh của {camera_id}",
                    camera_id,
                    unreadable_frames
                    if len(unreadable_frames) > 1 or unreadable_frames[0]
                    else None,
                )
            )
        if mismatched_frames and mismatched_size is not None:
            width, height = mismatched_size
            checks.append(
                _check(
                    "images.resolution",
                    "warning",
                    f"ảnh của {camera_id} có kích thước {width}x{height}, "
                    f"manifest ghi {camera.resolution[0]}x{camera.resolution[1]}",
                    camera_id,
                    mismatched_frames
                    if len(mismatched_frames) > 1 or mismatched_frames[0]
                    else None,
                )
            )
        if camera.model == "ftheta":
            ftheta_path = scene_dir / "intrinsics" / f"{index}.json"
            if not ftheta_path.is_file():
                checks.append(
                    _check(
                        "calib.intrinsics_missing",
                        "error",
                        f"thiếu intrinsics/{index}.json (F-theta) của {camera_id}",
                        camera_id,
                    )
                )
            else:
                try:
                    payload = json.loads(ftheta_path.read_text(encoding="utf-8"))
                    reason = _validate_ftheta_payload(payload)
                except (OSError, ValueError):
                    reason = "không đọc được JSON"
                if reason is not None:
                    checks.append(
                        _check(
                            "calib.intrinsics_missing",
                            "error",
                            f"intrinsics/{index}.json của {camera_id}: {reason}",
                            camera_id,
                        )
                    )
        else:
            intr_path = scene_dir / "intrinsics" / f"{index}.txt"
            if not intr_path.is_file():
                checks.append(
                    _check(
                        "calib.intrinsics_missing",
                        "error",
                        f"thiếu intrinsics của {camera_id}",
                        camera_id,
                    )
                )
            else:
                invalid_intr = _validate_intrinsics_file(intr_path, camera.model, camera_id)
                if invalid_intr is not None:
                    checks.append(invalid_intr)
        static_path = scene_dir / "extrinsics" / f"{index}.txt"
        if static_path.is_file():
            uses_static_extrinsics = True
            ext_values = _parse_floats(static_path)
            if ext_values is None or not _is_se3_matrix(ext_values):
                checks.append(
                    _check(
                        "calib.extrinsics_invalid",
                        "error",
                        f"extrinsics/{index}.txt của {camera_id} không phải ma trận SE(3) hợp lệ",
                        camera_id,
                    )
                )
        else:
            per_frame = sorted(_frames_in(scene_dir / "extrinsics", f"*_{index}.txt"))
            missing = _missing(frames, set(per_frame))
            if missing:
                checks.append(
                    _check(
                        "calib.extrinsics_missing",
                        "error",
                        f"thiếu extrinsics của {camera_id}",
                        camera_id,
                        missing,
                    )
                )
            bad_ext = [
                frame
                for frame in _sample_indices(per_frame)
                if not _is_se3_matrix(
                    _parse_floats(scene_dir / "extrinsics" / f"{frame:03d}_{index}.txt") or ()
                )
            ]
            if bad_ext:
                checks.append(
                    _check(
                        "calib.extrinsics_invalid",
                        "error",
                        f"extrinsics theo khung của {camera_id} không phải ma trận SE(3) hợp lệ",
                        camera_id,
                        bad_ext,
                    )
                )
    checks.extend(_pose_checks(scene_dir, frames, uses_static_extrinsics))
    if manifest.available.lidar:
        lidar_present = sorted(_frames_in(scene_dir / "lidar", "*.bin"))
        missing = _missing(frames, set(lidar_present))
        if missing:
            checks.append(_check("lidar.missing", "warning", "thiếu LiDAR", missing=missing))
        sampled_lidar = _sample_indices(lidar_present)
        floats = _LIDAR_FLOATS.get(manifest.source.dataset, _LIDAR_FLOATS_DEFAULT)
        point_bytes = 4 * floats
        bad_lidar = [
            frame
            for frame in sampled_lidar
            if (scene_dir / "lidar" / f"{frame:03d}.bin").stat().st_size % point_bytes != 0
        ]
        if bad_lidar:
            checks.append(
                _check(
                    "lidar.invalid",
                    "error",
                    f"file LiDAR .bin có kích thước không chia hết cho {point_bytes} byte "
                    f"({floats} float32 mỗi điểm với {manifest.source.dataset})",
                    missing=bad_lidar,
                )
            )
        elif sampled_lidar and all(
            (scene_dir / "lidar" / f"{frame:03d}.bin").stat().st_size == 0
            for frame in sampled_lidar
        ):
            checks.append(
                _check(
                    "lidar.invalid",
                    "error",
                    "các file LiDAR .bin đều rỗng (0 điểm)",
                    missing=sampled_lidar,
                )
            )
    for path in sorted((scene_dir / "instances").glob("*.json")):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            checks.append(
                _check("objects.unreadable", "error", f"không đọc được instances/{path.name}")
            )
    outdated = outdated_output_version(manifest.source)
    if outdated is not None:
        checks.append(
            Check(
                check_id="converter.outdated",
                severity="warning",
                message=outdated_message(manifest) or "",
                details={"output_version": outdated[0], "current_output_version": outdated[1]},
            )
        )
    checks.extend(timestamps_checks(scene_dir, manifest))
    checks.extend(ingest_checks(scene_dir))
    checks.extend(ego_mask_checks(scene_dir, manifest))
    checks.extend(projection_checks(scene_dir, manifest))
    checks.extend(rig_checks(scene_dir))
    return ValidationReport(
        schema_version=SCHEMA_VERSIONS["report"],
        scene_id=manifest.scene_id,
        created_utc=datetime.now(timezone.utc),
        summary=ReportSummary(
            errors=sum(check.severity == "error" for check in checks),
            warnings=sum(check.severity == "warning" for check in checks),
        ),
        checks=checks,
    )


def check_timestamps_file(path: Path, expected_frames: int) -> Optional[Check]:
    """Kiểm tra nội dung một file ``timestamps.txt`` so với số khung kỳ vọng.

    Hàm dùng chung cho ``timestamps_checks`` (kiểm tra cảnh) và ``backfill_timestamps`` (kiểm tra
    file tạm trước khi chép vào cảnh). Một file hợp lệ phải đọc được, mỗi dòng không rỗng là một
    số nguyên, số dòng đúng bằng ``expected_frames`` và các giá trị tăng ngặt.

    Args:
        path: Đường dẫn tới file ``timestamps.txt`` cần kiểm tra.
        expected_frames: Số khung kỳ vọng (``manifest.timeline.num_frames``).

    Returns:
        ``None`` nếu file hợp lệ; ngược lại trả ``Check`` mức ``error`` mã ``timestamps.invalid``.
    """
    try:
        raw_lines = [
            line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    except OSError as error:
        return Check(
            check_id="timestamps.invalid",
            severity="error",
            message=f"không đọc được timestamps.txt: {error}",
        )
    values: list[int] = []
    for line_no, raw in enumerate(raw_lines, start=1):
        try:
            values.append(int(raw))
        except ValueError:
            return Check(
                check_id="timestamps.invalid",
                severity="error",
                message=f"timestamps.txt dòng {line_no} không phải số nguyên: {raw!r}",
                details={"line": line_no, "value": raw},
            )
    if len(values) != expected_frames:
        return Check(
            check_id="timestamps.invalid",
            severity="error",
            message=(
                f"timestamps.txt có {len(values)} dòng, không khớp số khung trong manifest "
                f"({expected_frames})"
            ),
            details={"found": len(values), "expected": expected_frames},
        )
    for idx in range(1, len(values)):
        if values[idx] <= values[idx - 1]:
            return Check(
                check_id="timestamps.invalid",
                severity="error",
                message=(
                    f"timestamps.txt không tăng ngặt tại khung {idx} "
                    f"({values[idx - 1]} -> {values[idx]})"
                ),
                frame_index=idx,
                details={"previous_us": values[idx - 1], "current_us": values[idx]},
            )
    return None


def timestamps_checks(scene_dir: Path, manifest: Manifest) -> list[Check]:
    """Kiểm tra file ``timestamps.txt`` ở cấp gốc của cảnh (CONTRACTS mục 2.1, 3.2).

    - Không có file: cảnh báo ``timestamps.missing`` (cảnh vẫn chạy được; L2 dùng mốc giả nội bộ).
    - Có file nhưng sai số dòng, có dòng không phải số nguyên, hoặc mốc không tăng ngặt: lỗi
      ``timestamps.invalid``.

    Args:
        scene_dir: Thư mục cảnh.
        manifest: Manifest của cảnh (lấy ``timeline.num_frames`` và ``scene_id``).

    Returns:
        Danh sách mục kiểm tra (rỗng khi file hợp lệ).
    """
    path = scene_dir / "timestamps.txt"
    if not path.is_file():
        return [
            Check(
                check_id="timestamps.missing",
                severity="warning",
                message=(
                    "thiếu timestamps.txt (cảnh ingest trước khi converter ghi mốc thời gian); "
                    f"ghi bù bằng: d2s scene timestamps {manifest.scene_id} --source <thư mục gốc>"
                ),
            )
        ]
    invalid = check_timestamps_file(path, manifest.timeline.num_frames)
    if invalid is not None:
        return [invalid]
    values = [
        int(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(values) >= 4:
        dts = [values[i] - values[i - 1] for i in range(1, len(values))]
        sorted_dts = sorted(dts)
        median_dt = sorted_dts[len(sorted_dts) // 2]
        if median_dt > 0:
            jitter = [
                i + 1 for i, dt in enumerate(dts) if dt > _TIMESTAMP_JITTER_RATIO * median_dt
            ]
            if jitter:
                return [
                    Check(
                        check_id="quality.timestamp_jitter",
                        severity="warning",
                        message=(
                            f"mốc thời gian có {len(jitter)} khoảng hở lớn hơn "
                            f"{_TIMESTAMP_JITTER_RATIO:.0f}× trung vị "
                            f"(trung vị {median_dt / 1000:.1f} ms, lớn nhất "
                            f"{max(dts) / 1000:.1f} ms): có thể bị rơi khung"
                        ),
                        frame_index=jitter[0],
                        details={
                            "count": len(jitter),
                            "frames": jitter[:_SHOWN_FRAMES],
                            "median_dt_us": median_dt,
                            "max_dt_us": max(dts),
                        },
                    )
                ]
    return []


def ingest_checks(scene_dir: Path) -> list[Check]:
    """Tạo các mục kiểm tra giải thích camera bị bỏ trong lúc ingest.

    Cảnh ingest trước khi converter ghi lý do (``cameras_skipped`` là danh sách) không có mục nào.

    Args:
        scene_dir: Thư mục cảnh có ``reports/ingest.json`` do converter ghi.

    Returns:
        Các mục cảnh báo khi mất một phần ảnh, hoặc thông tin khi không có ảnh hay không chọn
        camera. Trả danh sách rỗng khi báo cáo không có hoặc không đọc được.
    """
    path = scene_dir / "reports" / "ingest.json"
    try:
        skipped = json.loads(path.read_text("utf-8")).get("cameras_skipped")
    except (OSError, ValueError, AttributeError):
        return []
    if not isinstance(skipped, dict):
        return []
    checks = []
    for camera, reason in skipped.items():
        # "27/200 ảnh" (phenikaa.coverage_text): có ảnh nhưng thiếu, mất dữ liệu; lý do khác
        # (không có thư mục ảnh, thư mục rỗng, không chọn) chỉ để biết.
        lost = re.fullmatch(r"\d+/\d+ ảnh", str(reason)) is not None
        checks.append(
            Check(
                check_id="ingest.camera_skipped",
                severity="warning" if lost else "info",
                message=f"bỏ camera {camera} khi ingest: {reason}"
                + ("; chọn camera có đủ ảnh hoặc bổ sung ảnh còn thiếu" if lost else ""),
                camera_id=None,
                details={"camera": camera, "reason": reason},
            )
        )
    return checks


def ego_mask_checks(scene_dir: Path, manifest: Manifest) -> list[Check]:
    """Mask thân xe của từng camera (``ego_masks.camera_states``).

    Camera chưa có mask và chưa được xác nhận không thấy thân xe: cảnh báo ``ego_mask.pending``
    (vẫn train được; nếu camera thấy thân xe thì thân xe bị dựng lẫn vào cảnh). Mục
    ``ego_mask.summary`` (info) ghi trạng thái của mọi camera.
    """
    from drive2sim.ingest.ego_masks import camera_states

    states = camera_states(scene_dir, manifest)
    checks = [
        Check(
            check_id="ego_mask.summary",
            severity="info",
            message="mask thân xe: "
            + ", ".join(
                f"{s['camera_id']} {s['state']}" + (f" ({s['source']})" if s["source"] else "")
                for s in states
            ),
            details={"cameras": states},
        )
    ]
    pending = [s["camera_id"] for s in states if s["state"] == "pending"]
    if pending:
        checks.append(
            Check(
                check_id="ego_mask.pending",
                severity="warning",
                message=(
                    f"{len(pending)} camera chưa có mask thân xe và chưa xác nhận không thấy thân "
                    f"xe: {', '.join(pending)}. Vẽ mask hoặc xác nhận ở Studio (tab Kiểm tra, mục "
                    "Mask thân xe); bỏ qua thì thân xe (nếu có) bị dựng lẫn vào cảnh"
                ),
                details={"cameras": pending},
            )
        )
    return checks


# Ngưỡng của projection_checks: camera có mật độ điểm LiDAR (trên ảnh) dưới ngần này lần camera
# nhiều điểm nhất thì cảnh báo; độ sâu trung vị ngoài khoảng này (mét) thì cảnh báo.
SPARSE_CAMERA_RATIO = 0.02
# Camera nghiêng (giữa hướng lên của nó và của xe) quá ngần này độ thì cảnh báo. Camera lái xe
# thường nghiêng dưới 20 độ; 60 độ chừa chỗ cho camera nhìn chéo xuống.
MAX_CAMERA_TILT_DEG = 60.0
DEPTH_RANGE_M = (1.0, 150.0)
LIDAR_CHECK_FILE = "lidar_check.json"


def projection_checks(scene_dir: Path, manifest: Manifest) -> list[Check]:
    """Kiểm tra thô từ ``reports/lidar_check.json`` (``recon/tools/lidar_overlay.py``).

    Bắt lỗi lớn của calib, pose, đơn vị; lệch vài pixel không đo được tự động (người xem ảnh
    chồng).
    """
    if not manifest.available.lidar:
        return []
    try:
        data = json.loads((scene_dir / "reports" / LIDAR_CHECK_FILE).read_text("utf-8"))
        cameras = list(data["cameras"])
        frames = list(data["frames"])
    except (OSError, ValueError, KeyError, TypeError):
        return [
            _check(
                "projection.not_run",
                "info",
                "chưa chiếu LiDAR lên ảnh; calib và mốc thời gian chưa được kiểm tra hình học "
                f"(d2s scene lidar-check {manifest.scene_id})",
            )
        ]
    checks: list[Check] = []
    densest = max((c.get("points_per_megapixel") or 0 for c in cameras), default=0)
    for camera in cameras:
        camera_id = camera.get("camera_id")
        density = camera.get("points_per_megapixel") or 0
        if densest > 0 and density < SPARSE_CAMERA_RATIO * densest:
            check = Check(
                check_id="projection.camera_sparse",
                severity="warning",
                message=f"{camera_id} gần như không có điểm LiDAR ({density:.0f} điểm mỗi "
                f"megapixel, camera nhiều nhất {densest:.0f}): có thể extrinsics sai hướng, sai "
                "vị trí hoặc sai đơn vị; xem ảnh chồng LiDAR ở trang cảnh",
                camera_id=camera_id,
                details={"points_per_megapixel": density, "densest": densest},
            )
            checks.append(check)
        median = camera.get("median_depth_m")
        if median is not None and not DEPTH_RANGE_M[0] <= median <= DEPTH_RANGE_M[1]:
            check = Check(
                check_id="projection.depth_range",
                severity="warning",
                message=f"độ sâu trung vị của điểm LiDAR trên ảnh {camera_id} là {median:.2f} m, "
                f"ngoài {DEPTH_RANGE_M[0]:.0f}–{DEPTH_RANGE_M[1]:.0f} m: có thể sai đơn vị hoặc "
                "tỉ lệ",
                camera_id=camera_id,
                details={"median_depth_m": median},
            )
            checks.append(check)
    checks.append(
        _check(
            "projection.done",
            "info",
            f"đã chiếu LiDAR lên {len(frames)} khung của {len(cameras)} camera; lệch nhỏ vài "
            "pixel không đo tự động, xem ảnh chồng LiDAR ở trang cảnh",
        )
    )
    return checks


def rig_checks(scene_dir: Path) -> list[Check]:
    """Kiểm tra góc nghiêng camera từ ``reports/rig.json`` cho cả cảnh có và không có LiDAR.

    Camera lái xe thường nghiêng dưới 20 độ; nghiêng quá ``MAX_CAMERA_TILT_DEG`` là dấu hiệu
    extrinsics xoay sai trục hoặc lộn ngược.
    """
    try:
        rig = json.loads((scene_dir / "reports" / "rig.json").read_text("utf-8"))
        rig_cameras = list(rig["cameras"])
    except (OSError, ValueError, KeyError, TypeError):
        return []
    checks: list[Check] = []
    for camera in rig_cameras:
        tilt = camera.get("tilt_deg")
        if tilt is not None and tilt > MAX_CAMERA_TILT_DEG:
            checks.append(
                Check(
                    check_id="projection.camera_tilt",
                    severity="warning",
                    message=f"{camera.get('camera_id')} nghiêng {tilt:.0f} độ so với các camera "
                    f"khác (camera trên xe thường dưới {MAX_CAMERA_TILT_DEG:.0f} độ): có thể "
                    "extrinsics xoay sai; xem sơ đồ camera ở trang cảnh",
                    camera_id=camera.get("camera_id"),
                    details={"tilt_deg": tilt},
                )
            )
    return checks
