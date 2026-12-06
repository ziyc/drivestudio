"""Nhóm lệnh ``d2s source``: xem trước thư mục dữ liệu gốc, trước khi ingest.

File này chứa:
- ``register``: thêm lệnh ``source inspect`` vào parser.
- ``inspect``: in kết quả của ``drive2sim.ingest.detect.inspect_source`` và gợi ý lệnh ingest.

Lệnh chỉ đọc, không ghi gì (CONTRACTS mục 10.4).
"""

import argparse
import shlex
from pathlib import Path

from drive2sim.cli.output import CommandError, emit, format_table
from drive2sim.ingest.detect import SourceReport, inspect_source


def register(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
    common: argparse.ArgumentParser,
) -> None:
    """Thêm nhóm lệnh ``source`` vào parser của ``d2s``.

    Args:
        subparsers: Nơi thêm nhóm lệnh.
        common: Parser chứa tuỳ chọn chung.
    """
    group = subparsers.add_parser("source", help="xem trước thư mục dữ liệu gốc")
    actions = group.add_subparsers(dest="action", required=True)
    inspect_parser = actions.add_parser(
        "inspect", parents=[common], help="nhận ra dataset, báo có gì, gợi ý lệnh ingest"
    )
    inspect_parser.add_argument("path", type=Path)
    inspect_parser.add_argument(
        "--calib",
        type=Path,
        help="PHENIKAA: thư mục calib khi nó không nằm cạnh các chuỗi (như --calib của ingest)",
    )
    inspect_parser.set_defaults(handler=inspect)
    slam_parser = actions.add_parser("slam", parents=[common], help="ước lượng pose trước ingest")
    slam_parser.add_argument("path", type=Path)
    slam_parser.add_argument("--output", type=Path)
    slam_parser.add_argument("--camera")
    slam_parser.add_argument("--camera-height", type=float)
    slam_parser.add_argument("--max-frames", type=int)
    slam_parser.add_argument("--gt", type=Path)
    slam_parser.set_defaults(handler=slam)
    evaluate_parser = actions.add_parser("evaluate-poses", parents=[common], help="chấm ATE/RPE")
    evaluate_parser.add_argument("estimated", type=Path)
    evaluate_parser.add_argument("ground_truth", type=Path)
    evaluate_parser.set_defaults(handler=evaluate_poses)


def _yes_no(value: object) -> str:
    """Viết ``True``/``False``/``None`` thành ``có``/``không``/``không rõ``."""
    return {True: "có", False: "không"}.get(value, "không rõ")  # type: ignore[call-overload]


def _suggestion(report: SourceReport) -> str:
    """Dựng lệnh ingest gợi ý cho một nguồn đã nhận ra.

    Kèm các tuỳ chọn bắt buộc mà ``inspect`` thấy thiếu (``report.suggested_args``, ví dụ
    ``--calib``) và ``--calib`` người dùng đã truyền, để lệnh chép ra chạy được ngay.
    """
    # Đặt trong ngoặc khi cần: tên chuỗi, đường dẫn có thể có dấu cách (PHENIKAA: COMPLEX CITY).
    if report.dataset in ("custom", "colmap"):
        command = f"d2s scene ingest {shlex.quote(str(report.path))}"
    else:
        command = (
            f"d2s scene ingest {shlex.quote(str(report.path))} --source-type {report.dataset}"
        )
        for version, sequences in report.versions.items():
            if sequences:
                if version:
                    command += f" --version {shlex.quote(version)}"
                command += f" --sequence {shlex.quote(sequences[0])}"
                break
    if report.calib:
        command += f" --calib {shlex.quote(str(report.calib))}"
    elif report.suggested_args:
        command += " " + " ".join(
            arg if arg.startswith("<") else shlex.quote(arg) for arg in report.suggested_args
        )
    return command


_STATUS_LABELS = {
    "ready": "sẵn sàng",
    "ready_with_warnings": "chạy được (có cảnh báo)",
    "blocked": "chưa đủ dữ liệu",
    "disabled": "tạm tắt",
}


def _format_probe_sections(probe: dict[str, object]) -> list[str]:
    """Định dạng phần cây thư mục, nhóm file, mục mơ hồ và dự báo method cho ``source inspect``."""
    lines: list[str] = []
    tree = probe.get("tree")
    if isinstance(tree, list) and tree:
        lines.append("cây thư mục:\n" + "\n".join(f"  {line}" for line in tree))
    groups = probe.get("groups")
    if isinstance(groups, list) and groups:
        rows = [
            [
                g.get("role", ""),
                g.get("path", ""),
                g.get("count", 0),
                "hợp lệ" if g.get("valid") else "lỗi",
                g.get("detail", ""),
            ]
            for g in groups
            if isinstance(g, dict)
        ]
        if rows:
            lines.append(
                format_table(["nhóm", "vị trí", "số file", "trạng thái", "chi tiết"], rows)
            )
    ambiguities = probe.get("ambiguities")
    if isinstance(ambiguities, list) and ambiguities:
        lines.append("cần xác nhận trước khi ingest:")
        for amb in ambiguities:
            if isinstance(amb, dict):
                choices = "/".join(str(c) for c in amb.get("choices") or ())
                lines.append(
                    f"  - {amb.get('field')}: {amb.get('message')} "
                    f"[{choices}] (gợi ý: {amb.get('suggested')})"
                )
    readiness = probe.get("method_readiness")
    if isinstance(readiness, list) and readiness:
        rows = []
        for item in readiness:
            if not isinstance(item, dict):
                continue
            status = _STATUS_LABELS.get(str(item.get("status")), str(item.get("status")))
            detail = ""
            if item.get("status") in ("ready", "ready_with_warnings"):
                opts = item.get("recommended_options") or {}
                if isinstance(opts, dict) and opts:
                    detail = ", ".join(f"{k}={v}" for k, v in opts.items())
                if item.get("camera_subset"):
                    subset = ", ".join(str(c) for c in item["camera_subset"])  # type: ignore[union-attr]
                    detail = (f"{detail}; " if detail else "") + f"camera: {subset}"
            else:
                reasons = item.get("reasons") or []
                detail = str(reasons[0]) if isinstance(reasons, list) and reasons else ""
            rows.append([item.get("approach_id", ""), status, detail])
        if rows:
            lines.append(
                "dự báo theo phương pháp:\n"
                + format_table(["phương pháp", "trạng thái", "gợi ý / lý do"], rows)
            )
    return lines


def inspect(args: argparse.Namespace) -> int:
    """In những gì có trong một thư mục dữ liệu gốc.

    Args:
        args: Tham số dòng lệnh, có ``path``.

    Returns:
        Mã thoát ``0``.

    Raises:
        FileNotFoundError: Nếu thư mục không tồn tại; ``main`` đổi thành lỗi ``not_found``.
    """
    report = inspect_source(args.path, getattr(args, "calib", None))
    lines = [f"nhận ra:  {report.dataset or 'không nhận ra'}"]
    for version, sequences in report.versions.items():
        shown = ", ".join(sequences[:5]) + (", ..." if len(sequences) > 5 else "")
        label = f"{version}: " if version else ""
        lines.append(f"chuỗi:    {label}{len(sequences)} ({shown})")
    if report.cameras:
        lines.append(f"camera:   {len(report.cameras)} ({', '.join(report.cameras)})")
    if report.dataset:
        lines.append(f"LiDAR:    {_yes_no(report.has_lidar)}")
        lines.append(f"box 3D:   {_yes_no(report.has_cuboids)}")
    if report.probe:
        lines.extend(_format_probe_sections(report.probe))
    elif report.inventory:
        images = [item for item in report.inventory if item["kind"] == "images"]
        others = [item for item in report.inventory if item["kind"] == "files"]
        if images:
            rows = [
                [i["path"], i["count"], "x".join(map(str, i["resolution"] or ["?"]))]
                for i in images
            ]
            lines.append(format_table(["thư mục ảnh", "số ảnh", "độ phân giải"], rows))
        if others:
            lines.append(
                "file khác: " + ", ".join(f"{i['suffix']} ({i['count']})" for i in others)
            )
    lines += report.notes
    lines += [f"lỗi:      {error}" for error in report.errors]
    if report.ingest_supported and not report.errors:
        lines.append(f"lệnh tiếp theo:\n  {_suggestion(report)}")
    elif report.ingest_supported:
        lines.append("khắc phục các lỗi trên rồi chạy lại d2s source inspect trước khi ingest")
    emit(args, report.to_dict(), "\n".join(lines))
    return 0


def slam(args: argparse.Namespace) -> int:
    """Ước lượng pose nguồn bằng COLMAP rồi in đường dẫn gắn vào ego_pose.

    Args:
        args: Tham số nguồn, camera, output, chiều cao và GT tùy chọn.

    Returns:
        Mã 0 khi hoàn tất.
    """
    from drive2sim.slam import SlamParams
    from drive2sim.slam.evaluate import evaluate_files
    from drive2sim.slam.runner import run_slam

    try:
        result = run_slam(
            args.path,
            args.output,
            args.camera,
            params=SlamParams(
                scale="camera_height" if args.camera_height else "none",
                camera_height=args.camera_height,
                max_frames=args.max_frames,
            ),
        )
    except RuntimeError as error:
        raise CommandError(str(error)) from None
    if args.gt:
        result["evaluation"] = evaluate_files(Path(result["poses_file"]), args.gt)
    emit(args, result, str(result))
    return 0


def evaluate_poses(args: argparse.Namespace) -> int:
    """Chấm quỹ đạo bằng căn chỉnh Sim(3) và SE(3).

    Args:
        args: Đường dẫn hai quỹ đạo theo cùng thứ tự hoặc frame keys.

    Returns:
        Mã 0 khi đọc và chấm thành công.
    """
    from drive2sim.slam.evaluate import evaluate_files

    result = evaluate_files(args.estimated, args.ground_truth)
    emit(args, result, str(result))
    return 0
