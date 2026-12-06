"""Nhóm lệnh ``d2s scene``: xem các cảnh đã ingest trong thư mục làm việc.

File này chứa:
- ``register``: thêm các lệnh ``scene list`` và ``scene show`` vào parser.
- ``list_scenes``: liệt kê các cảnh có ``manifest.yaml`` trong ``data/``.
- ``show_scene``: in manifest và tóm tắt báo cáo kiểm tra của một cảnh.
- ``ingest_scene``: chuyển một chuỗi của dữ liệu gốc thành ``data/<scene_id>/`` (mọi dataset có
  script tiền xử lý của DriveStudio, và KITTI-360), ghi manifest và báo cáo kiểm tra.

- ``validate_scene``: kiểm tra lại một cảnh, ghi ``reports/validation.json``.
- ``delete_scene``: xoá cảnh cùng split, cache và run của nó, sau khi hỏi xác nhận.
- ``rig_scene``: tạo ``reports/rig.json`` (sơ đồ camera, quỹ đạo xe) cho một cảnh.
- ``lidar_check_scene``: chiếu LiDAR lên ảnh (ảnh chồng, ``reports/lidar_check.json``) rồi kiểm
  tra lại.
- ``map_scene``: ghi ``map/lanes.json`` (làn của HD map quanh quỹ đạo) cho cảnh đã ingest.
"""

import argparse
import json
from pathlib import Path

from drive2sim.cli.output import CommandError, UsageError, confirm, emit, format_table, info
from drive2sim.core import files
from drive2sim.core.schema import Manifest, ValidationReport
from drive2sim.engine import housekeeping, scenes
from drive2sim.engine.readiness import assess_scene_readiness
from drive2sim.engine.rig import RigError, generate_lidar_check, generate_rig
from drive2sim.engine.workdir import Workdir
from drive2sim.ingest import kitti360
from drive2sim.ingest.detect import inspect_source
from drive2sim.ingest.dispatch import (
    IngestRequestError,
    converter_options,
    custom_options,
    plan_ingest,
    run_ingest,
)
from drive2sim.ingest.drivestudio import IngestError, backfill_timestamps
from drive2sim.ingest.maps import nuplan as nuplan_map
from drive2sim.ingest.reports import revalidate, scene_reports
from drive2sim.ingest.validate import validate_scene


def register(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
    common: argparse.ArgumentParser,
) -> None:
    """Thêm nhóm lệnh ``scene`` vào parser của ``d2s``.

    Args:
        subparsers: Nơi thêm nhóm lệnh.
        common: Parser chứa tuỳ chọn chung (``--workdir``, ``--json``...).
    """
    group = subparsers.add_parser("scene", help="xem các cảnh đã ingest")
    actions = group.add_subparsers(dest="action", required=True)
    list_parser = actions.add_parser("list", parents=[common], help="liệt kê cảnh")
    list_parser.set_defaults(handler=list_scenes)
    show_parser = actions.add_parser("show", parents=[common], help="xem manifest của một cảnh")
    show_parser.add_argument("scene_id")
    show_parser.set_defaults(handler=show_scene)
    ingest = actions.add_parser(
        "ingest", parents=[common], help="chuyển một cảnh của dữ liệu gốc sang dữ liệu chuẩn"
    )
    ingest.add_argument("path", type=Path, help="thư mục dữ liệu gốc")
    add_ingest_options(ingest)
    ingest.set_defaults(handler=ingest_scene)
    validate = actions.add_parser("validate", parents=[common], help="kiểm tra lại một cảnh")
    validate.add_argument("scene_id")
    validate.set_defaults(handler=validate_scene_command)
    delete = actions.add_parser("delete", parents=[common], help="xoá cảnh, split, cache và run")
    delete.add_argument("scene_id")
    delete.set_defaults(handler=delete_scene)
    rig = actions.add_parser(
        "rig", parents=[common], help="tạo sơ đồ camera và quỹ đạo xe (reports/rig.json)"
    )
    rig.add_argument("scene_id")
    rig.set_defaults(handler=rig_scene)
    lidar = actions.add_parser(
        "lidar-check",
        parents=[common],
        help="chiếu LiDAR lên ảnh: ảnh chồng để xem, kiểm tra thô calib",
    )
    lidar.add_argument("scene_id")
    lidar.set_defaults(handler=lidar_check_scene)
    prepare = actions.add_parser("prepare", parents=[common], help="làm giàu dữ liệu cấp cảnh")
    prepare.add_argument("scene_id")
    prepare.add_argument("stage_id", help="stage prep.* hoặc init.* có cache")
    prepare.add_argument("--params", default="{}", help="tham số stage dạng JSON object")
    prepare.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="NAME=CACHE_KEY",
        help="artifact đầu vào cùng cảnh; dùng nhiều lần cho instances và depth",
    )
    prepare.set_defaults(handler=prepare_scene)
    ts = actions.add_parser(
        "timestamps",
        parents=[common],
        help="ghi bù timestamps.txt cho cảnh ingest trước 28/11/2026",
    )
    ts.add_argument("scene_id")
    ts.add_argument("--source", type=Path, help="thư mục dữ liệu gốc của dataset")
    ts.add_argument("--version", help="phiên bản hoặc split nguồn (vd. v1.0-mini)")
    ts.add_argument(
        "--interpolate-n",
        type=int,
        default=None,
        help="nuScenes: số khung nội suy lúc ingest (mặc định đọc từ ingest_log.txt hoặc 4)",
    )
    ts.add_argument(
        "--start-frame-idx",
        type=int,
        default=None,
        help="nuPlan: chỉ số khung đầu lúc ingest",
    )
    ts.add_argument(
        "--max-frame-limit",
        type=int,
        default=None,
        help="nuPlan: số khung tối đa lúc ingest",
    )
    ts.add_argument("--workers", type=int, default=1, help="số tiến trình của script")
    ts.add_argument(
        "--force",
        action="store_true",
        help="ghi đè timestamps.txt đã có (kể cả khi file hiện có hỏng)",
    )
    ts.set_defaults(handler=timestamps_scene)
    road_map = actions.add_parser(
        "map",
        parents=[common],
        help="ghi map/lanes.json (làn của HD map quanh quỹ đạo) cho cảnh đã ingest",
    )
    road_map.add_argument("scene_id")
    road_map.add_argument(
        "--source", type=Path, required=True, help="thư mục dữ liệu gốc (có file log và maps/)"
    )
    road_map.set_defaults(handler=map_scene)


# Tuỳ chọn của scene ingest, theo thứ tự in ra lệnh (``ingest_arguments``): tên cờ, tên thuộc tính.
INGEST_FLAGS = (
    ("--source-type", "source_type"),
    ("--version", "version"),
    ("--sequence", "sequence"),
    ("--scene", "scene_id"),
    ("--interpolate-n", "interpolate_n"),
    ("--workers", "workers"),
    ("--start-frame", "start_frame"),
    ("--num-frames", "num_frames"),
    ("--cameras", "cameras"),
    ("--max-gap", "max_gap"),
    ("--calib", "calib"),
    ("--extrinsics-dir", "extrinsics_direction"),
    ("--convention", "coordinate_convention"),
    ("--camera-model", "camera_model"),
    ("--spec", "spec_path"),
)


def add_ingest_options(ingest: argparse.ArgumentParser) -> None:
    """Thêm các tuỳ chọn của ``scene ingest`` (trừ thư mục nguồn) vào một parser.

    ``d2s scene ingest`` và ``d2s kaggle ingest`` dùng chung, nên hai lệnh nhận cùng tuỳ chọn.
    """
    ingest.add_argument("--source-type", help="dataset gốc; bỏ trống thì tự nhận dạng")
    ingest.add_argument("--version", help="phiên bản hoặc split, ví dụ v1.0-mini, training")
    ingest.add_argument("--sequence", help="chuỗi (cảnh gốc) cần ingest, ví dụ scene-0061")
    ingest.add_argument(
        "--scene",
        dest="scene_id",
        help="scene_id trong tool, dạng <dataset>_<tên> (chữ thường, số, '-', '_'), ví dụ "
        "phenikaa_nha-a; mặc định <dataset>_<chuỗi>",
    )
    ingest.add_argument(
        "--interpolate-n",
        type=int,
        default=4,
        help="nuScenes: số khung nội suy giữa hai keyframe; 4 cho 10 Hz (mặc định), 0 cho 2 Hz",
    )
    ingest.add_argument("--workers", type=int, default=4, help="số tiến trình của script")
    ingest.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="KITTI-360: số hiệu khung gốc nhỏ nhất được xét (mặc định 0)",
    )
    ingest.add_argument(
        "--num-frames",
        type=int,
        help="KITTI-360: số khung tối đa; bỏ trống thì lấy cả đoạn liền nhau dài nhất",
    )
    ingest.add_argument(
        "--cameras",
        help="KITTI-360, PHENIKAA: camera cần ghi, cách nhau bằng dấu phẩy; mặc định mọi "
        "camera (KITTI-360: image_00..image_03; PHENIKAA: camera có đủ ảnh)",
    )
    ingest.add_argument(
        "--calib",
        help="PHENIKAA: thư mục calib (Camera_Intrinsics.json, Sensor_Extrinsics.json); mặc định "
        "tìm calib/ cạnh các chuỗi",
    )
    ingest.add_argument(
        "--max-gap",
        type=int,
        default=kitti360.DEFAULT_MAX_GAP,
        help="KITTI-360: hai khung liền nhau cách nhau quá số này (theo số hiệu gốc) thì cắt "
        f"đoạn (mặc định {kitti360.DEFAULT_MAX_GAP})",
    )
    ingest.add_argument(
        "--extrinsics-dir",
        dest="extrinsics_direction",
        choices=("cam_to_ego", "ego_to_cam"),
        help="custom: xác nhận chiều ma trận extrinsics (cam_to_ego hoặc ego_to_cam)",
    )
    ingest.add_argument(
        "--convention",
        dest="coordinate_convention",
        choices=("opencv", "flu", "opengl"),
        help="custom: xác nhận hệ trục camera gốc (opencv, flu hoặc opengl)",
    )
    ingest.add_argument(
        "--camera-model",
        dest="camera_model",
        choices=("opencv_pinhole", "opencv_fisheye"),
        help="custom: xác nhận mô hình ống kính khi file calib không ghi nhãn",
    )
    ingest.add_argument(
        "--spec",
        dest="spec_path",
        type=Path,
        help="custom: file scene_spec.json mô tả cảnh (tuỳ chọn)",
    )


_READINESS_LABELS = {
    "ready": "sẵn sàng",
    "ready_with_warnings": "chạy được (cảnh báo)",
    "blocked": "chưa đủ dữ liệu",
    "disabled": "tạm tắt",
}


def _format_readiness(readiness: list[dict[str, object]]) -> str:
    """Định dạng bảng độ sẵn sàng theo từng phương pháp cho CLI."""
    rows = []
    for item in readiness:
        status = _READINESS_LABELS.get(str(item["status"]), str(item["status"]))
        detail = ""
        if item["status"] in ("ready", "ready_with_warnings"):
            opts = item.get("recommended_options") or {}
            if isinstance(opts, dict) and opts:
                detail = ", ".join(f"{k}={v}" for k, v in opts.items())
            if item.get("camera_subset"):
                subset = ", ".join(str(c) for c in item["camera_subset"])  # type: ignore[union-attr]
                detail = (f"{detail}; " if detail else "") + f"camera: {subset}"
        else:
            reasons = item.get("reasons") or []
            detail = str(reasons[0]) if isinstance(reasons, list) and reasons else ""
        rows.append([item["approach_id"], status, detail])
    return format_table(["phương pháp", "trạng thái", "gợi ý / lý do"], rows)


def ingest_arguments(args: argparse.Namespace) -> list[str]:
    """Dựng lại tuỳ chọn của ``scene ingest`` từ ``args`` (bỏ tuỳ chọn để trống).

    Returns:
        Ví dụ ``["--sequence", "scene-0061", "--interpolate-n", "4", ...]``.
    """
    arguments: list[str] = []
    for flag, attribute in INGEST_FLAGS:
        value = getattr(args, attribute)
        if value is not None:
            arguments += [flag, str(value)]
    return arguments


def list_scenes(args: argparse.Namespace) -> int:
    """Liệt kê mọi cảnh có ``manifest.yaml`` trong ``data/``.

    Args:
        args: Tham số dòng lệnh.

    Returns:
        Mã thoát ``0``.

    Raises:
        ValueError: Nếu một manifest sai schema.
    """
    manifests = scenes.list_scenes(Workdir.from_env(args.workdir))
    rows = [
        [m.scene_id, m.track, len(m.cameras), m.timeline.num_frames, m.available.lidar]
        for m in manifests
    ]
    emit(
        args,
        [m.model_dump(mode="json") for m in manifests],
        format_table(["scene_id", "track", "camera", "khung", "lidar"], rows),
    )
    return 0


def show_scene(args: argparse.Namespace) -> int:
    """In manifest của một cảnh và tóm tắt báo cáo kiểm tra nếu có.

    Args:
        args: Tham số dòng lệnh, có ``scene_id``.

    Returns:
        Mã thoát ``0``.

    Raises:
        WorkdirError: Nếu cảnh chưa ingest.
    """
    workdir = Workdir.from_env(args.workdir)
    scene = workdir.load_scene(args.scene_id)
    data = scene.manifest.model_dump(mode="json")
    report_path = scene.root / "reports" / "validation.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else None
    val_model = ValidationReport.model_validate(report) if report else None
    readiness = assess_scene_readiness(scene.manifest, val_model)
    data_out = {
        "manifest": data,
        "validation_summary": report["summary"] if report else None,
        "readiness": readiness,
    }
    text = [
        f"cảnh     {scene.scene_id} ({scene.manifest.source.dataset}, "
        f"track {scene.manifest.track})",
        f"khung    {scene.manifest.timeline.num_frames}",
        f"lidar    {', '.join(scene.manifest.lidars) or 'không có'}",
        f"box 3D   {scene.manifest.available.cuboids}",
        "camera:",
        format_table(
            ["camera_id", "mô hình", "độ phân giải", "shutter"],
            [
                [c.camera_id, c.model, f"{c.resolution[0]}x{c.resolution[1]}", c.shutter]
                for c in scene.manifest.cameras
            ],
        ),
    ]
    if report:
        summary = report["summary"]
        text.append(f"kiểm tra {summary['errors']} lỗi, {summary['warnings']} cảnh báo")
    text.append("phương pháp:\n" + _format_readiness(readiness))
    emit(args, data_out, "\n".join(text))
    return 0


def ingest_scene(args: argparse.Namespace) -> int:
    """Chuyển một chuỗi của dữ liệu gốc sang ``data/<scene_id>/``.

    Bỏ ``--source-type`` thì nhận dạng như ``source inspect``. Phiên bản và chuỗi được chọn tự
    động khi chỉ có một khả năng (``drive2sim.ingest.dispatch.plan_ingest``).

    Args:
        args: Tham số dòng lệnh: ``path``, ``source_type``, ``version``, ``sequence``,
            ``scene_id``, ``interpolate_n``, ``workers``; với KITTI-360 thêm ``start_frame``,
            ``num_frames``, ``cameras``, ``max_gap``.

    Returns:
        ``0`` nếu ingest xong và báo cáo kiểm tra không có lỗi; ``1`` nếu báo cáo có lỗi.

    Raises:
        UsageError: Nếu thiếu hoặc sai dataset, phiên bản, chuỗi.
        CommandError: Nếu ingest lỗi.
    """
    workdir = Workdir.from_env(args.workdir)
    c_opts = custom_options(
        getattr(args, "extrinsics_direction", None),
        getattr(args, "coordinate_convention", None),
        getattr(args, "camera_model", None),
        getattr(args, "spec_path", None),
    )
    try:
        target = plan_ingest(
            inspect_source(args.path, Path(args.calib) if args.calib else None),
            args.source_type,
            args.version,
            args.sequence,
            interpolate_n=args.interpolate_n,
            custom_opts=c_opts,
        )
    except IngestRequestError as error:
        raise UsageError(str(error)) from None
    options, phenikaa_options = converter_options(
        target.dataset,
        args.cameras.split(",") if args.cameras else None,
        Path(args.calib) if args.calib else None,
        args.start_frame,
        args.num_frames,
        args.max_gap,
    )
    try:
        scene_dir = run_ingest(
            args.path,
            workdir,
            target,
            scene_id=args.scene_id,
            interpolate_n=args.interpolate_n,
            workers=args.workers,
            kitti360_options=options,
            phenikaa_options=phenikaa_options,
            custom_opts=c_opts,
        )
    except IngestError as error:
        raise CommandError(str(error)) from None
    info(args, f"đã ghi {workdir.relative(scene_dir)}")
    # Sơ đồ camera, ảnh chồng LiDAR (cần PyTorch); lỗi ở đây không làm hỏng cảnh vừa ingest
    # (tạo lại bằng scene rig, scene lidar-check).
    for warning in scene_reports(scene_dir):
        info(args, f"cảnh báo: {warning}")
    manifest = files.load(scene_dir / "manifest.yaml", Manifest)
    report_data = json.loads((scene_dir / "reports" / "validation.json").read_text("utf-8"))
    val_model = ValidationReport.model_validate(report_data)
    readiness = assess_scene_readiness(manifest, val_model)
    summary = report_data["summary"]
    # Camera converter bỏ (thiếu ảnh, không chọn): in ra để người dùng biết vì sao cảnh có ít
    # camera hơn thư mục nguồn (reports/ingest.json, mục ingest.camera_skipped).
    for check in report_data["checks"]:
        if check["check_id"].startswith("ingest.") or check["severity"] != "info":
            label = {"error": "lỗi", "warning": "cảnh báo"}.get(check["severity"], "lưu ý")
            info(args, f"{label}: {check['message']}")
    emit(
        args,
        {
            "manifest": manifest.model_dump(mode="json"),
            "validation": report_data,
            "readiness": readiness,
        },
        f"cảnh {manifest.scene_id}: {manifest.timeline.num_frames} khung, "
        f"{len(manifest.cameras)} camera; kiểm tra {summary['errors']} lỗi, "
        f"{summary['warnings']} cảnh báo\n" + _format_readiness(readiness),
    )
    return 0 if summary["errors"] == 0 else 1


def validate_scene_command(args: argparse.Namespace) -> int:
    """Kiểm tra lại một cảnh và ghi ``reports/validation.json``.

    Dùng sau khi sửa tay thư mục cảnh, hoặc khi bộ kiểm tra có phép kiểm tra mới.

    Args:
        args: Tham số dòng lệnh, có ``scene_id``.

    Returns:
        ``0`` nếu không có lỗi; ``1`` nếu báo cáo có lỗi.
    """
    workdir = Workdir.from_env(args.workdir)
    scene = workdir.load_scene(args.scene_id)
    report = validate_scene(scene.root, scene.manifest)
    files.dump(report, scene.root / "reports" / "validation.json")
    readiness = assess_scene_readiness(scene.manifest, report)
    lines = [f"{report.summary.errors} lỗi, {report.summary.warnings} cảnh báo"]
    lines += [f"  {c.severity}: {c.check_id} {c.message}" for c in report.checks]
    lines.append("phương pháp:\n" + _format_readiness(readiness))
    payload = report.model_dump(mode="json")
    payload["readiness"] = readiness
    emit(args, payload, "\n".join(lines))
    return 0 if report.summary.errors == 0 else 1


def delete_scene(args: argparse.Namespace) -> int:
    """Xoá một cảnh cùng split, cache và run của nó, sau khi hỏi xác nhận.

    Args:
        args: Tham số dòng lệnh, có ``scene_id`` và ``yes``.

    Returns:
        Mã thoát ``0``.

    Raises:
        InUseError: Nếu một run của cảnh đang chạy.
    """
    workdir = Workdir.from_env(args.workdir)
    workdir.load_scene(args.scene_id)
    targets = [
        workdir.relative(path)
        for path in (
            workdir.scene_dir(args.scene_id),
            workdir.cache_dir / args.scene_id,
            workdir.runs_dir / args.scene_id,
        )
        if path.exists()
    ]
    confirm(args, f"Xoá cảnh {args.scene_id} cùng mọi split, cache và run của nó?", targets)
    removed = housekeeping.delete_scene(workdir, args.scene_id)
    emit(args, {"removed": removed}, f"đã xoá {', '.join(removed)}")
    return 0


def rig_scene(args: argparse.Namespace) -> int:
    """Tạo ``reports/rig.json`` của một cảnh (cảnh ingest trước khi có file này).

    Cảnh ingest trên Kaggle chỉ cần pose, calib trên máy (``d2s kaggle scene-files``).

    Returns:
        Mã thoát ``0``.

    Raises:
        CommandError: Nếu cảnh không có hoặc không tạo được.
    """
    workdir = Workdir.from_env(args.workdir)
    scene_dir = workdir.scene_dir(args.scene_id)
    if not (scene_dir / "manifest.yaml").is_file():
        raise CommandError(f"không có cảnh {args.scene_id}")
    try:
        rig = generate_rig(scene_dir)
    except RigError as error:
        raise CommandError(str(error)) from None
    # Báo cáo kiểm tra đọc tilt_deg của rig.json (projection.camera_tilt); cảnh chỉ có trên Kaggle
    # thì giữ báo cáo của notebook.
    if not (scene_dir / "kaggle_scene.json").is_file():
        revalidate(scene_dir)
    emit(
        args,
        rig,
        f"đã ghi {workdir.relative(scene_dir / 'reports' / 'rig.json')}: "
        f"{len(rig['cameras'])} camera, {len(rig['trajectory'])} khung",
    )
    return 0


def lidar_check_scene(args: argparse.Namespace) -> int:
    """Chiếu LiDAR lên ảnh của một cảnh có ảnh trên máy, rồi kiểm tra lại cảnh.

    Returns:
        ``0``; ``1`` nếu kiểm tra lại có cảnh báo ``projection.*``.

    Raises:
        CommandError: Nếu cảnh không có, không có LiDAR, chỉ có trên Kaggle, hoặc không chạy được.
    """
    workdir = Workdir.from_env(args.workdir)
    scene_dir = workdir.scene_dir(args.scene_id)
    if not (scene_dir / "manifest.yaml").is_file():
        raise CommandError(f"không có cảnh {args.scene_id}")
    if (scene_dir / "kaggle_scene.json").is_file():
        raise CommandError(
            f"cảnh {args.scene_id} chỉ có trên Kaggle (máy không có ảnh); notebook ingest đã "
            "chiếu LiDAR, kết quả ở reports/lidar_check.json"
        )
    if not files.load(scene_dir / "manifest.yaml", Manifest).available.lidar:
        raise CommandError(f"cảnh {args.scene_id} không có LiDAR")
    try:
        data = generate_lidar_check(scene_dir)
    except RigError as error:
        raise CommandError(str(error)) from None
    revalidate(scene_dir)
    report = json.loads((scene_dir / "reports" / "validation.json").read_text("utf-8"))
    warnings = [
        c
        for c in report["checks"]
        if c["check_id"].startswith("projection.") and c["severity"] != "info"
    ]
    emit(
        args,
        {"lidar_check": data, "warnings": warnings},
        f"đã chiếu LiDAR lên {len(data['frames'])} khung; ảnh chồng ở "
        f"{workdir.relative(scene_dir / 'reports' / 'lidar_overlay')}; {len(warnings)} cảnh báo",
    )
    return 1 if warnings else 0


def timestamps_scene(args: argparse.Namespace) -> int:
    """Ghi bù ``timestamps.txt`` cho một cảnh đã ingest trước khi converter ghi mốc thời gian.

    Cảnh đã có ``timestamps.txt`` thì báo "đã có" và thoát ``0``. Ghi xong chạy lại
    ``scene validate``; trả ``1`` nếu báo cáo kiểm tra có lỗi (ví dụ ``timestamps.invalid``).

    Args:
        args: Tham số dòng lệnh, có ``scene_id``, ``source`` và các tuỳ chọn ingest.

    Returns:
        ``0`` nếu file đã có hoặc ghi xong không lỗi; ``1`` nếu báo cáo kiểm tra có lỗi.

    Raises:
        CommandError: Nếu cảnh không có, thiếu nguồn hoặc script lỗi.
    """
    workdir = Workdir.from_env(args.workdir)
    scene_dir = workdir.scene_dir(args.scene_id)
    if not (scene_dir / "manifest.yaml").is_file():
        raise CommandError(f"không có cảnh {args.scene_id}")
    try:
        result = backfill_timestamps(
            scene_dir,
            workdir,
            raw_dir=args.source,
            version=args.version,
            interpolate_n=args.interpolate_n,
            start_frame_idx=args.start_frame_idx,
            max_frame_limit=args.max_frame_limit,
            workers=args.workers,
            force=args.force,
        )
    except IngestError as error:
        raise CommandError(str(error)) from None
    if result["status"] == "exists":
        emit(
            args,
            result,
            f"cảnh {result['scene_id']} đã có {result['path']} ({result['num_frames']} khung)",
        )
        return 0
    emit(
        args,
        result,
        f"đã ghi {result['path']} ({result['num_frames']} khung); "
        f"kiểm tra {result['errors']} lỗi, {result['warnings']} cảnh báo",
    )
    return 0 if result["errors"] == 0 else 1


def prepare_scene(args: argparse.Namespace) -> int:
    """Chạy stage chuẩn bị cảnh và in đường dẫn artifact có cache.

    Args:
        args: Cảnh, stage và tham số JSON do parser CLI cung cấp.

    Returns:
        Mã thoát 0 khi stage thành công hoặc tái sử dụng cache.

    Raises:
        UsageError: Nếu tham số không phải JSON object.
    """
    from drive2sim.engine.enrich import SceneEnricher
    from drive2sim.engine.registry import load_builtin_stages

    try:
        params = json.loads(args.params)
    except ValueError as error:
        raise UsageError(f"--params không phải JSON: {error}") from None
    if not isinstance(params, dict):
        raise UsageError("--params phải là JSON object")
    input_keys: dict[str, str] = {}
    for value in args.input:
        name, separator, key = value.partition("=")
        if not separator or not name or not key or name in input_keys:
            raise UsageError("--input cần NAME=CACHE_KEY, không lặp tên đầu vào")
        input_keys[name] = key
    load_builtin_stages()
    enricher = SceneEnricher(Workdir.from_env(args.workdir))
    result = enricher.run_stage(
        args.scene_id,
        args.stage_id,
        params,
        extra_inputs=enricher.resolve_inputs(args.scene_id, args.stage_id, input_keys),
    )
    payload = {
        "scene_id": result.scene_id,
        "stage_id": result.stage_id,
        "cache_key": result.cache_key,
        "cache_hit": result.cache_hit,
        "output_dir": str(result.output_dir),
    }
    emit(args, payload, f"{result.stage_id}: {result.output_dir}")
    return 0


def map_scene(args: argparse.Namespace) -> int:
    """Ghi ``map/lanes.json`` cho một cảnh đã ingest từ HD map của dataset (CONTRACTS mục 2.3).

    Ingest nuPlan ghi file này khi nguồn có ``maps/``; lệnh này dùng cho cảnh ingest trước đó hoặc
    khi bản đồ tải về sau. Chỉ đọc file log và bản đồ, không đụng tới ảnh, LiDAR.

    Args:
        args: Tham số dòng lệnh, có ``scene_id`` và ``source``.

    Returns:
        ``0`` khi đã ghi.

    Raises:
        CommandError: Nếu cảnh không có, không phải dataset có HD map, hoặc thiếu log, bản đồ.
    """
    workdir = Workdir.from_env(args.workdir)
    scene_dir = workdir.scene_dir(args.scene_id)
    if not (scene_dir / "manifest.yaml").is_file():
        raise CommandError(f"không có cảnh {args.scene_id}")
    try:
        result = nuplan_map.write_scene_map(scene_dir, args.source)
    except (ValueError, FileNotFoundError) as error:
        raise CommandError(str(error)) from None
    result["path"] = workdir.relative(Path(result["path"]))
    emit(
        args,
        result,
        f"đã ghi {result['path']} ({result['map_version']}): {result['lanes']} làn, "
        f"{result['connectors']} đoạn nối",
    )
    return 0
