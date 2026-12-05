"""Chọn dataset, phiên bản và chuỗi cần ingest, rồi gọi converter.

``d2s scene ingest`` và Studio cùng gọi file này, nên hai nơi chọn và báo lỗi giống nhau.

File này chứa:
- ``IngestRequestError``: lỗi do yêu cầu thiếu hoặc sai (mã lỗi ``invalid_request``).
- ``IngestTarget``: dataset, phiên bản, chuỗi đã chọn.
- ``plan_ingest``: từ kết quả ``inspect_source`` và lựa chọn của người dùng, chọn đúng một chuỗi;
  tự chọn khi chỉ có một khả năng, báo rõ các lựa chọn khi có nhiều. Từ chối sớm (trước khi chạy
  script) khi dataset nằm ở thư mục con, cha (báo tên thư mục cần truyền) hoặc khi nuScenes thiếu
  ``sweeps/`` mà ingest có nội suy.
- ``converter_options``: dựng lựa chọn của converter KITTI-360, PHENIKAA (camera, calib, khung)
  từ tham số người dùng, cho CLI và Studio.
- ``run_ingest``: gọi converter của dataset: ``ingest_drivestudio`` với tham số riêng của
  dataset (nuScenes: nội suy), hoặc ``ingest_kitti360`` (khung đầu, số khung, camera, khoảng hở).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from drive2sim.engine.workdir import Workdir
from drive2sim.ingest import custom, kitti360, phenikaa
from drive2sim.ingest.detect import INGEST_SUPPORTED, SourceReport
from drive2sim.ingest.drivestudio import ingest_drivestudio


class IngestRequestError(ValueError):
    """Yêu cầu ingest thiếu hoặc sai: dataset không nhận ra, phiên bản hay chuỗi không có."""


def converter_options(
    dataset: str,
    cameras: Optional[Sequence[str]] = None,
    calib: Optional[Path] = None,
    start_frame: int = 0,
    num_frames: Optional[int] = None,
    max_gap: int = kitti360.DEFAULT_MAX_GAP,
) -> tuple[kitti360.Kitti360Options, phenikaa.PhenikaaOptions]:
    """Lựa chọn của converter KITTI-360 và PHENIKAA từ tham số người dùng.

    ``d2s scene ingest`` và Studio cùng gọi, nên hai nơi nhận cùng tuỳ chọn. Tuỳ chọn không áp
    dụng cho dataset đang ingest bị bỏ qua (camera của KITTI-360 chỉ dùng khi ingest KITTI-360).

    Args:
        dataset: Dataset đang ingest.
        cameras: Camera cần ghi; rỗng là mặc định của converter.
        calib: PHENIKAA: thư mục calib.
        start_frame: KITTI-360: số hiệu khung gốc nhỏ nhất.
        num_frames: KITTI-360: số khung tối đa.
        max_gap: KITTI-360: khoảng hở tối đa giữa hai khung.

    Returns:
        ``(Kitti360Options, PhenikaaOptions)``.
    """
    chosen = tuple(c.strip() for c in cameras or () if c.strip()) or None
    kitti = kitti360.Kitti360Options(
        start_frame=start_frame,
        num_frames=num_frames,
        cameras=chosen if dataset == kitti360.DATASET and chosen else kitti360.CAMERAS,
        max_gap=max_gap,
    )
    return kitti, phenikaa.PhenikaaOptions(
        cameras=chosen, calib_dir=Path(calib).expanduser() if calib else None
    )


@dataclass(frozen=True)
class IngestTarget:
    """Chuỗi đã chọn để ingest.

    Attributes:
        dataset: Khoá trong ``SOURCES`` của DriveStudio, ví dụ ``nuscenes``, hoặc ``kitti360``.
        version: Phiên bản hoặc split; chuỗi rỗng nếu dataset không chia phiên bản.
        sequence: Tên chuỗi trong nguồn.
    """

    dataset: str
    version: str
    sequence: str


def custom_options(
    extrinsics_direction: Optional[str] = None,
    coordinate_convention: Optional[str] = None,
    camera_model: Optional[str] = None,
    spec_path: Optional[Path] = None,
    role_overrides: Optional[dict[str, str]] = None,
) -> custom.CustomOptions:
    """Dựng ``CustomOptions`` giải mơ hồ và đường dẫn bổ sung cho nguồn ``custom``."""
    cleaned_overrides = (
        {k: v.strip() for k, v in role_overrides.items() if v and v.strip()}
        if role_overrides
        else None
    )
    return custom.CustomOptions(
        extrinsics_direction=extrinsics_direction or None,
        coordinate_convention=coordinate_convention or None,
        camera_model=camera_model or None,
        spec_path=Path(spec_path).expanduser() if spec_path else None,
        role_overrides=cleaned_overrides or None,
    )


def plan_ingest(
    report: SourceReport,
    source_type: Optional[str] = None,
    version: Optional[str] = None,
    sequence: Optional[str] = None,
    interpolate_n: int = 4,
    custom_opts: Optional[custom.CustomOptions] = None,
) -> IngestTarget:
    """Chọn đúng một chuỗi để ingest.

    Args:
        report: Kết quả ``inspect_source`` của thư mục nguồn.
        source_type: Dataset người dùng chỉ định; mặc định theo nhận dạng.
        version: Phiên bản; tự chọn khi thư mục chỉ có một.
        sequence: Chuỗi; tự chọn khi phiên bản chỉ có một chuỗi.
        interpolate_n: nuScenes: số khung nội suy giữa hai keyframe; ``> 0`` thì cần
            ``sweeps/``.
        custom_opts: Dữ liệu tự thu ``custom``: tuỳ chọn giải mơ hồ hoặc ``--spec``.

    Returns:
        Chuỗi đã chọn.

    Raises:
        IngestRequestError: Nếu không nhận ra dataset (thông báo nêu thư mục con, cha có dataset
            nếu tìm thấy), dataset chưa hỗ trợ ingest, nuScenes thiếu ``sweeps/`` mà
            ``interpolate_n > 0``, hoặc phải chọn phiên bản, chuỗi mà người dùng chưa chọn hay
            chọn sai; thông báo liệt kê lựa chọn hợp lệ.
    """
    dataset = source_type or report.dataset
    if dataset is None:
        if report.candidates:
            places = "; ".join(f"{c['dataset']} ở {c['path']}" for c in report.candidates)
            raise IngestRequestError(
                f"không nhận ra dataset ở {report.path}, nhưng thấy {places}; truyền đúng thư "
                "mục gốc của dataset đó"
            )
        raise IngestRequestError(
            "không nhận ra dataset; chạy d2s source inspect để xem thư mục có gì"
        )
    if dataset == "nuscenes" and interpolate_n > 0 and report.missing_sweeps:
        raise IngestRequestError(report.errors[0] if report.errors else "nuScenes thiếu sweeps/")
    if dataset not in INGEST_SUPPORTED:
        raise IngestRequestError(
            f"chưa hỗ trợ ingest {dataset}; hỗ trợ: {', '.join(sorted(INGEST_SUPPORTED))}"
        )
    if dataset == custom.DATASET and report.probe and not (custom_opts and custom_opts.spec_path):
        ambiguities = report.probe.get("ambiguities") or []
        opts = custom_opts or custom.CustomOptions()
        provided = {
            "extrinsics_direction": opts.extrinsics_direction,
            "coordinate_convention": opts.coordinate_convention,
            "camera_model": opts.camera_model,
        }
        flag_map = {
            "extrinsics_direction": "--extrinsics-dir",
            "coordinate_convention": "--convention",
            "camera_model": "--camera-model",
        }
        pending = [
            f"{flag_map.get(str(a['field']), str(a['field']))} "
            f"<{'|'.join(str(c) for c in a['choices'])}>"
            for a in ambiguities  # type: ignore[union-attr]
            if isinstance(a, dict) and not provided.get(str(a.get("field")))
        ]
        if pending:
            raise IngestRequestError(
                "dữ liệu tự thu còn mục mơ hồ chưa xác nhận; truyền thêm: "
                + " ".join(pending)
                + " (hoặc chạy d2s source inspect để xem chi tiết)"
            )
    if dataset == custom.DATASET and custom_opts and custom_opts.spec_path is not None:
        return IngestTarget(dataset, "", sequence or custom_opts.spec_path.parent.name)
    versions = report.versions
    if not any(versions.values()):
        # Ví dụ ép --source-type mà thư mục không có chuỗi nào đúng cấu trúc của dataset đó.
        detail = f": {'; '.join(report.errors)}" if report.errors else ""
        raise IngestRequestError(
            f"không thấy chuỗi nào của {dataset} trong {report.path}{detail}; chạy d2s source "
            "inspect để xem thư mục có gì"
        )
    if version is None:
        if len(versions) != 1:
            raise IngestRequestError(
                f"chọn phiên bản trong: {', '.join(versions) or '(không có)'}"
            )
        version = next(iter(versions))
    if version not in versions:
        raise IngestRequestError(f"không có phiên bản {version}; có: {', '.join(versions)}")
    sequences = versions[version]
    if sequence is None:
        if len(sequences) != 1:
            shown = ", ".join(sequences[:10]) + (", ..." if len(sequences) > 10 else "")
            raise IngestRequestError(f"chọn một chuỗi; có {len(sequences)}: {shown}")
        sequence = sequences[0]
    if sequence not in sequences:
        raise IngestRequestError(f"không có chuỗi {sequence} trong thư mục nguồn")
    return IngestTarget(dataset, version, sequence)


def run_ingest(
    raw_dir: Path,
    workdir: Workdir,
    target: IngestTarget,
    scene_id: Optional[str] = None,
    interpolate_n: int = 4,
    workers: int = 4,
    kitti360_options: Optional[kitti360.Kitti360Options] = None,
    phenikaa_options: Optional[phenikaa.PhenikaaOptions] = None,
    custom_opts: Optional[custom.CustomOptions] = None,
) -> Path:
    """Ingest chuỗi đã chọn.

    Args:
        raw_dir: Thư mục dữ liệu gốc.
        workdir: Thư mục làm việc.
        target: Chuỗi đã chọn bằng ``plan_ingest``.
        scene_id: Định danh cảnh trong tool; mặc định ``<dataset>_<chuỗi>``.
        interpolate_n: nuScenes: số khung nội suy giữa hai keyframe 2 Hz; ``4`` cho 10 Hz như
            teammate đang dùng, ``0`` để giữ 2 Hz. Dataset khác bỏ qua.
        workers: Số tiến trình song song của script.
        kitti360_options: KITTI-360: khung đầu, số khung, camera, khoảng hở tối đa; mặc định
            ``Kitti360Options()``. Dataset khác bỏ qua.
        phenikaa_options: PHENIKAA: camera, thư mục calib; mặc định ``PhenikaaOptions()``.
        custom_opts: Dữ liệu tự thu ``custom``: giải mơ hồ chiều/trục/mô hình hoặc ``--spec``.

    Returns:
        Thư mục cảnh ``data/<scene_id>/``.

    Raises:
        IngestError: Nếu ingest lỗi (xem ``ingest_drivestudio``, ``ingest_kitti360``,
            ``ingest_custom``).
    """
    if target.dataset == custom.COLMAP_DATASET:
        return custom.ingest_colmap(raw_dir, workdir, target.sequence, scene_id=scene_id)
    if target.dataset == custom.DATASET:
        return custom.ingest_custom(
            raw_dir, workdir, target.sequence, scene_id=scene_id, options=custom_opts
        )
    if target.dataset == phenikaa.DATASET:
        return phenikaa.ingest_phenikaa(
            raw_dir, workdir, target.sequence, scene_id=scene_id, options=phenikaa_options
        )
    if target.dataset == kitti360.DATASET:
        return kitti360.ingest_kitti360(
            raw_dir, workdir, target.sequence, scene_id=scene_id, options=kitti360_options
        )
    extra = ["--interpolate_N", str(interpolate_n)] if target.dataset == "nuscenes" else []
    return ingest_drivestudio(
        raw_dir,
        workdir,
        target.dataset,
        target.sequence,
        version=target.version or None,
        scene_id=scene_id,
        workers=workers,
        extra_args=extra,
    )
