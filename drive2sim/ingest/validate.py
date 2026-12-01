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
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from drive2sim.core.schema import SCHEMA_VERSIONS, Check, Manifest, ReportSummary, ValidationReport
from drive2sim.engine.workdir import KAGGLE_SCENE_FILE
from drive2sim.ingest.images import read_image_size
from drive2sim.ingest.manifest import frame_indices, outdated_message, outdated_output_version

_SHOWN_FRAMES = 10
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


def validate_scene(scene_dir: Path, manifest: Manifest) -> ValidationReport:
    """Kiểm tra cấu trúc của một thư mục cảnh so với manifest.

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
    for index, camera in enumerate(manifest.cameras):
        camera_id = camera.camera_id
        missing = _missing(frames, set(frame_indices(scene_dir, index)))
        if missing:
            checks.append(
                _check("images.missing", "error", f"thiếu ảnh của {camera_id}", camera_id, missing)
            )
        first = sorted((scene_dir / "images").glob(f"{frames.start:03d}_{index}.*"))
        size = read_image_size(first[0]) if first else None
        if first and size is None:
            checks.append(
                _check(
                    "images.unreadable", "error", f"không đọc được ảnh của {camera_id}", camera_id
                )
            )
        elif size is not None and list(size) != list(camera.resolution):
            checks.append(
                _check(
                    "images.resolution",
                    "warning",
                    f"ảnh của {camera_id} có kích thước {size[0]}x{size[1]}, manifest ghi "
                    f"{camera.resolution[0]}x{camera.resolution[1]}",
                    camera_id,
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
                    missing_keys = [
                        key
                        for key in _FTHETA_REQUIRED_KEYS
                        if not isinstance(payload, dict) or key not in payload
                    ]
                except (OSError, ValueError):
                    missing_keys = ["<json>"]
                if missing_keys:
                    checks.append(
                        _check(
                            "calib.intrinsics_missing",
                            "error",
                            f"intrinsics/{index}.json của {camera_id} thiếu trường F-theta: "
                            f"{', '.join(missing_keys)}",
                            camera_id,
                        )
                    )
        elif not (scene_dir / "intrinsics" / f"{index}.txt").is_file():
            checks.append(
                _check(
                    "calib.intrinsics_missing",
                    "error",
                    f"thiếu intrinsics của {camera_id}",
                    camera_id,
                )
            )
        static = (scene_dir / "extrinsics" / f"{index}.txt").is_file()
        if not static:
            per_frame = _frames_in(scene_dir / "extrinsics", f"*_{index}.txt")
            missing = _missing(frames, per_frame)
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
    if (scene_dir / "ego_pose").is_dir():
        missing = _missing(frames, _frames_in(scene_dir / "ego_pose", "*.txt"))
        if missing:
            checks.append(_check("pose.missing", "error", "thiếu pose xe", missing=missing))
    if manifest.available.lidar:
        missing = _missing(frames, _frames_in(scene_dir / "lidar", "*.bin"))
        if missing:
            checks.append(_check("lidar.missing", "warning", "thiếu LiDAR", missing=missing))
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
    return [invalid] if invalid is not None else []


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
    try:
        rig = json.loads((scene_dir / "reports" / "rig.json").read_text("utf-8"))
        rig_cameras = list(rig["cameras"])
    except (OSError, ValueError, KeyError, TypeError):
        rig_cameras = []
    for camera in rig_cameras:
        tilt = camera.get("tilt_deg")
        if tilt is not None and tilt > MAX_CAMERA_TILT_DEG:
            checks.append(
                Check(
                    check_id="projection.camera_tilt",
                    severity="warning",
                    message=f"{camera.get('camera_id')} nghiêng {tilt:.0f} độ so với các camera "
                    f"khác (camera trên xe thường dưới {MAX_CAMERA_TILT_DEG:.0f} độ): có thể "
                    "extrinsics xoay sai; xem ảnh chồng LiDAR ở trang cảnh",
                    camera_id=camera.get("camera_id"),
                    details={"tilt_deg": tilt},
                )
            )
    checks.append(
        _check(
            "projection.done",
            "info",
            f"đã chiếu LiDAR lên {len(frames)} khung của {len(cameras)} camera; lệch nhỏ vài "
            "pixel không đo tự động, xem ảnh chồng LiDAR ở trang cảnh",
        )
    )
    return checks
