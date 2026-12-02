"""Đánh giá mức độ sẵn sàng của một cảnh đối với toàn bộ phương pháp trong tool.

File này gom kết quả kiểm tra điều kiện dữ liệu của từng approach (tái dùng ``resolve``) cùng các
cảnh báo chất lượng từ ``reports/validation.json`` thành một bảng thống nhất cho CLI và Studio.

File này chứa:
- ``assess_scene_readiness``: đánh giá mọi approach hiện có trong ``drive2sim/approaches/`` trên
  một ``Manifest`` (và ``ValidationReport`` tuỳ chọn), tự thử cấu hình mặc định, các preset và
  renderer tương thích track để biết phương pháp chạy được ngay, chạy được kèm cảnh báo, bị chặn
  (thiếu LiDAR, thiếu box 3D, ống kính không hỗ trợ...) hay đang bị tắt.
- ``assess_probe_readiness``: ước lượng trước độ sẵn sàng ngay từ kết quả ``probe`` trước khi
  ingest bằng cách dựng ``Manifest`` tạm trong bộ nhớ rồi gọi lại ``assess_scene_readiness``.

Được gọi bởi ``d2s scene validate``, ``d2s scene show``, ``d2s scene ingest``, ``d2s source
inspect`` và API ``GET /api/scenes/{scene_id}`` của Studio. Xem ARCHITECTURE mục 4.2, CONTRACTS
mục 3.2 và 11.1.
"""

from collections.abc import Sequence
from typing import Optional

from drive2sim.core.schema import (
    CAMERA_TRACK,
    SCHEMA_VERSIONS,
    Approach,
    Manifest,
    OptionValue,
    Split,
    ValidationReport,
)
from drive2sim.core.split import make_split
from drive2sim.engine.approaches import list_approach_ids, load_approach
from drive2sim.engine.registry import REGISTRY, StageRegistry, load_builtin_stages
from drive2sim.engine.resolve import ApproachDisabledError, BlockedError, ResolveError, resolve

MIN_RECOMMENDED_FRAMES = 10
_KIND_ORDER = {"per_scene": 0, "feed_forward": 1, "hybrid": 2, "slam": 3}


def _normalize_model(model: str) -> str:
    """Quy đổi ``ideal_pinhole`` về ``opencv_pinhole`` như ``engine/resolve.py``."""
    return "opencv_pinhole" if model == "ideal_pinhole" else model


def _probe_split(manifest: Manifest, cameras: Sequence[str]) -> Split:
    """Dựng split thử tối giản cho toàn bộ đoạn khung của cảnh để kiểm tra ``resolve``."""
    num_frames = manifest.timeline.num_frames
    last = max(0, num_frames - 1)
    if num_frames <= 1:
        return Split.model_validate(
            {
                "schema_version": SCHEMA_VERSIONS["split"],
                "split_id": "probe_all",
                "scene_id": manifest.scene_id,
                "strategy": "every_nth_frame:1",
                "frame_range": [0, 0],
                "cameras": list(cameras),
                "train": [(0, cam) for cam in cameras],
                "test": [],
            }
        )
    stride = 8 if num_frames > 8 else 1
    return make_split(
        manifest.scene_id,
        cameras,
        (0, last),
        f"every_nth_frame:{stride}",
        split_id="probe_all",
    )


def _candidate_option_sets(approach: Approach) -> list[dict[str, OptionValue]]:
    """Tạo danh sách tổ hợp tuỳ chọn ứng viên theo thứ tự ưu tiên: mặc định → preset → renderer."""
    candidates: list[dict[str, OptionValue]] = [{}]
    seen: set[tuple[tuple[str, OptionValue], ...]] = {()}

    def _add(options: dict[str, OptionValue]) -> None:
        key = tuple(sorted(options.items()))
        if key not in seen:
            seen.add(key)
            candidates.append(dict(options))

    for preset_values in approach.presets.values():
        _add(dict(preset_values))

    renderer_spec = approach.options.get("renderer")
    if renderer_spec is not None:
        has_campose = "campose" in approach.options
        for renderer in ("3dgeer", "3dgut", "3dgs"):
            if renderer not in renderer_spec.choices:
                continue
            _add({"renderer": renderer})
            if has_campose:
                _add({"renderer": renderer, "campose": False})
    return candidates


def _try_resolve_approach(
    approach: Approach,
    manifest: Manifest,
    cameras: Sequence[str],
    registry: StageRegistry = REGISTRY,
) -> tuple[bool, dict[str, OptionValue], list[str]]:
    """Thử tìm một tổ hợp lựa chọn hợp lệ cho ``approach`` trên tập ``cameras``.

    Returns:
        ``(chạy_được, lựa_chọn_gợi_ý, danh_sách_lý_do_chặn)``.
    """
    split = _probe_split(manifest, cameras)
    best_reasons: list[str] = []
    for options in _candidate_option_sets(approach):
        try:
            plan = resolve(approach, manifest, split, option_values=options, registry=registry)
            return True, dict(plan.options), []
        except BlockedError as error:
            reasons = [reason.message for reason in error.reasons]
            if not best_reasons or len(reasons) < len(best_reasons):
                best_reasons = reasons
        except ResolveError as error:
            if not best_reasons:
                best_reasons = [str(error)]
    return False, {}, best_reasons


def _scene_quality_warnings(
    manifest: Manifest, validation: Optional[ValidationReport]
) -> tuple[list[str], list[str]]:
    """Tách lỗi cứng và cảnh báo chất lượng từ ``manifest`` và ``validation``."""
    errors: list[str] = []
    warnings: list[str] = []
    if validation is not None:
        for check in validation.checks:
            if check.severity == "error":
                errors.append(check.message)
            elif check.severity == "warning":
                warnings.append(check.message)
    if manifest.timeline.num_frames < MIN_RECOMMENDED_FRAMES:
        warnings.append(
            f"cảnh chỉ có {manifest.timeline.num_frames} khung (nên có ít nhất "
            f"{MIN_RECOMMENDED_FRAMES} khung để tách train/test ổn định)"
        )
    return errors, warnings


def assess_scene_readiness(
    manifest: Manifest,
    validation: Optional[ValidationReport] = None,
    registry: Optional[StageRegistry] = None,
) -> list[dict[str, object]]:
    """Đánh giá khả năng chạy của cảnh đối với mọi approach đang có trong tool.

    Không cần tạo split trước: hàm tự dựng split thử cho toàn bộ camera của cảnh; nếu một method
    chỉ hỗ trợ một phần ống kính (ví dụ ``mcgs`` chỉ nhận pinhole trên cảnh hỗn hợp), hàm tự thử
    thêm tập con camera tương thích và ghi chú rõ ``camera_subset``.

    Args:
        manifest: Manifest của cảnh cần đánh giá.
        validation: Báo cáo kiểm tra ``ValidationReport``, nếu đã có.
        registry: Bảng stage tuỳ chọn (mặc định dùng ``REGISTRY`` sau khi nạp stage sẵn có).

    Returns:
        Danh sách dict theo thứ tự nhóm hướng tiếp cận rồi tên method, mỗi mục gồm:
        ``approach_id``, ``name``, ``kind``, ``level``, ``status``
        (``"ready" | "ready_with_warnings" | "blocked" | "disabled"``),
        ``recommended_options``, ``camera_subset``, ``reasons``, ``warnings``.
    """
    if registry is None:
        load_builtin_stages()
        active_registry = REGISTRY
    else:
        active_registry = registry
    validation_errors, base_warnings = _scene_quality_warnings(manifest, validation)
    all_cameras = [camera.camera_id for camera in manifest.cameras]
    approaches = sorted(
        (load_approach(approach_id) for approach_id in list_approach_ids()),
        key=lambda a: (_KIND_ORDER.get(a.kind, 99), a.approach_id),
    )

    results: list[dict[str, object]] = []
    for approach in approaches:
        if approach.disabled:
            results.append(
                {
                    "approach_id": approach.approach_id,
                    "name": approach.name,
                    "kind": approach.kind,
                    "level": approach.level,
                    "status": "disabled",
                    "recommended_options": {},
                    "camera_subset": None,
                    "reasons": [approach.disabled],
                    "warnings": [],
                }
            )
            continue

        camera_subset: Optional[list[str]] = None
        extra_warnings: list[str] = []
        try:
            ok, options, reasons = _try_resolve_approach(
                approach, manifest, all_cameras, registry=active_registry
            )
        except ApproachDisabledError as error:
            results.append(
                {
                    "approach_id": approach.approach_id,
                    "name": approach.name,
                    "kind": approach.kind,
                    "level": approach.level,
                    "status": "disabled",
                    "recommended_options": {},
                    "camera_subset": None,
                    "reasons": [str(error)],
                    "warnings": [],
                }
            )
            continue

        if not ok:
            compatible = [
                camera.camera_id
                for camera in manifest.cameras
                if _normalize_model(camera.model) in approach.requires.camera_models
            ]
            if compatible and len(compatible) < len(all_cameras):
                sub_ok, sub_options, _ = _try_resolve_approach(
                    approach, manifest, compatible, registry=active_registry
                )
                if sub_ok:
                    ok = True
                    options = sub_options
                    reasons = []
                    camera_subset = compatible
                    extra_warnings.append(
                        f"chỉ dùng được trên {len(compatible)}/{len(all_cameras)} camera tương "
                        f"thích: {', '.join(compatible)}"
                    )

        all_warnings = [*extra_warnings, *base_warnings]
        if validation_errors:
            status = "blocked"
            reasons = [
                f"cảnh còn {len(validation_errors)} lỗi kiểm tra dữ liệu ({validation_errors[0]})",
                *reasons,
            ]
        elif not ok:
            status = "blocked"
        elif all_warnings:
            status = "ready_with_warnings"
        else:
            status = "ready"

        results.append(
            {
                "approach_id": approach.approach_id,
                "name": approach.name,
                "kind": approach.kind,
                "level": approach.level,
                "status": status,
                "recommended_options": options if ok else {},
                "camera_subset": camera_subset,
                "reasons": reasons,
                "warnings": all_warnings if ok else [],
            }
        )
    return results


def assess_probe_readiness(
    camera_models: Sequence[str],
    num_frames: int,
    has_lidar: bool,
    has_cuboids: bool,
    dataset: str = "custom",
    extra_warnings: Sequence[str] = (),
    camera_ids: Optional[Sequence[str]] = None,
) -> list[dict[str, object]]:
    """Dự báo độ sẵn sàng của từng method ngay từ kết quả quét nguồn (trước khi ingest).

    Args:
        camera_models: Danh sách mô hình camera phát hiện được (ví dụ ``["opencv_pinhole", ...]``).
        num_frames: Số khung ước lượng.
        has_lidar: Có dữ liệu LiDAR hợp lệ không.
        has_cuboids: Có dữ liệu box 3D không.
        dataset: Tên dataset nguồn (mặc định ``"custom"``).
        extra_warnings: Cảnh báo bổ sung từ bước quét nguồn.
        camera_ids: Tên camera thật tương ứng với ``camera_models``; bỏ trống thì đặt ``cam_0..``.

    Returns:
        Danh sách kết quả cùng định dạng với ``assess_scene_readiness``; rỗng nếu không có camera.
    """
    if not camera_models or num_frames < 1:
        return []
    track = "fisheye" if any(CAMERA_TRACK[m] == "fisheye" for m in camera_models) else "pinhole"
    names = (
        [str(c) for c in camera_ids]
        if camera_ids is not None and len(camera_ids) == len(camera_models)
        else [f"cam_{index}" for index in range(len(camera_models))]
    )
    cameras = [
        {
            "camera_id": names[index],
            "model": model,
            "resolution": [1280, 720],
            "shutter": "GLOBAL",
        }
        for index, model in enumerate(camera_models)
    ]
    manifest = Manifest.model_validate(
        {
            "schema_version": SCHEMA_VERSIONS["manifest"],
            "scene_id": f"{dataset}_probe",
            "source": {
                "dataset": dataset,
                "sequence_id": "probe",
                "converter": dataset,
                "converter_version": "0.0.0",
            },
            "track": track,
            "cameras": cameras,
            "lidars": ["LIDAR"] if has_lidar else [],
            "timeline": {"reference_sensor": cameras[0]["camera_id"], "num_frames": num_frames},
            "available": {
                "lidar": has_lidar,
                "cuboids": "gt" if has_cuboids else "none",
                "egocar_mask": False,
            },
        }
    )
    items = assess_scene_readiness(manifest)
    if extra_warnings:
        for item in items:
            if item["status"] in ("ready", "ready_with_warnings"):
                item["warnings"] = [*list(extra_warnings), *list(item["warnings"])]  # type: ignore[arg-type]
                item["status"] = "ready_with_warnings"
    return items
