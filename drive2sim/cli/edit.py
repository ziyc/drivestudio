"""Nhóm lệnh ``d2s edit``: liệt kê, xem, xoá phiên bản chỉnh actor (L3) của một run.

File này chứa:
- ``register``: thêm nhóm lệnh ``edit`` (``list``, ``show``, ``delete``) vào parser ``d2s``.
- ``edit_list``: bảng các phiên bản (mới nhất trước) kèm số actor ẩn, xoá, dời và vân tay gói
  còn khớp không.
- ``edit_show``: in ``meta.json`` và ``edit.json`` của một phiên bản, kèm track không còn trong
  gói.
- ``edit_delete``: xoá một phiên bản sau khi hỏi xác nhận.

Lệnh mỏng, gọi ``drive2sim/engine/edits.py`` như API Studio; tạo và sửa phiên bản làm trên
trang Xem 3D. Xem docs/drive2sim/L3_ACTOR_EDIT_PLAN.md mục 3, 4.
"""

import argparse
from pathlib import Path
from typing import Optional

from drive2sim.cli.output import confirm, emit, format_table
from drive2sim.engine import edits
from drive2sim.engine.workdir import Workdir
from drive2sim.sim import actors


def register(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
    common: argparse.ArgumentParser,
) -> None:
    """Thêm nhóm lệnh ``edit`` vào parser của ``d2s``.

    Args:
        subparsers: Nơi thêm nhóm lệnh.
        common: Parser chứa tuỳ chọn chung.
    """
    group = subparsers.add_parser("edit", help="phiên bản chỉnh actor trên gói xem trước (L3)")
    actions = group.add_subparsers(dest="action", required=True)
    listing = actions.add_parser("list", parents=[common], help="liệt kê phiên bản của run")
    listing.add_argument("run_id")
    listing.set_defaults(handler=edit_list)
    show = actions.add_parser("show", parents=[common], help="in một phiên bản")
    show.add_argument("run_id")
    show.add_argument("edit_id")
    show.set_defaults(handler=edit_show)
    delete = actions.add_parser("delete", parents=[common], help="xoá một phiên bản")
    delete.add_argument("run_id")
    delete.add_argument("edit_id")
    delete.set_defaults(handler=edit_delete)
    render = actions.add_parser("render", parents=[common], help="render video gói có phiên bản")
    render.add_argument("run_id")
    render.add_argument("edit_id")
    render.add_argument("--out", required=True, type=Path, help="thư mục kết quả mới")
    render.add_argument("--camera", default=None, help="camera của gói")
    render.add_argument("--width", type=int, default=640)
    render.add_argument("--height", type=int, default=360)
    render.add_argument("--fps", type=float, default=None)
    render.add_argument("--start", type=int, default=0)
    render.add_argument("--stop", type=int, default=None)
    render.set_defaults(handler=edit_render)


def _current_fingerprint(run_dir: Path) -> Optional[str]:
    """Vân tay gói hiện tại của run, ``None`` nếu run chưa có gói."""
    package = edits.package_dir(run_dir)
    return (
        actors.package_fingerprint(package) if (package / actors.PREVIEW_FILE).is_file() else None
    )


def edit_list(args: argparse.Namespace) -> int:
    """Liệt kê phiên bản chỉnh actor của run."""
    run_dir = Workdir.from_env(args.workdir).find_run(args.run_id)
    current = _current_fingerprint(run_dir)
    items = edits.list_edits(run_dir)
    payload = [
        {**item.model_dump(mode="json"), "fingerprint_ok": item.fingerprint == current}
        for item in items
    ]
    if not items:
        emit(args, payload, "run chưa có phiên bản chỉnh actor nào")
        return 0
    rows = [
        [
            item.edit_id,
            item.name or "–",
            item.parent or "–",
            item.summary.hidden,
            item.summary.deleted,
            item.summary.moved,
            "khớp" if item.fingerprint == current else "lệch",
            item.created_utc.strftime("%Y-%m-%d %H:%M:%SZ"),
        ]
        for item in items
    ]
    headers = ["edit_id", "name", "parent", "hidden", "deleted", "moved", "package", "created_utc"]
    emit(args, payload, format_table(headers, rows))
    return 0


def edit_show(args: argparse.Namespace) -> int:
    """In ``meta.json`` và ``edit.json`` của một phiên bản."""
    run_dir = Workdir.from_env(args.workdir).find_run(args.run_id)
    meta, edit = edits.load_edit(run_dir, args.edit_id)
    package = edits.package_dir(run_dir)
    missing = actors.missing_tracks(edit, package) if _current_fingerprint(run_dir) else []
    payload = {
        "meta": meta.model_dump(mode="json"),
        "edit": edit.model_dump(mode="json"),
        "fingerprint_ok": meta.fingerprint == _current_fingerprint(run_dir),
        "missing_tracks": missing,
    }
    lines = [f"{meta.edit_id}  {meta.name or '–'}  (gốc: {meta.parent or '–'})"]
    for track_id, entry in sorted(edit.actors.items()):
        keys = ", ".join(str(key.frame) for key in entry.keys) or "–"
        lines.append(f"  {track_id}: {entry.state}, mốc ở khung {keys}")
    if missing:
        lines.append(f"  track không còn trong gói: {', '.join(missing)}")
    emit(args, payload, "\n".join(lines))
    return 0


def edit_delete(args: argparse.Namespace) -> int:
    """Xoá một phiên bản chỉnh actor sau khi hỏi xác nhận."""
    workdir = Workdir.from_env(args.workdir)
    run_dir = workdir.find_run(args.run_id)
    edits.load_edit(run_dir, args.edit_id)  # không có thì báo lỗi trước khi hỏi
    rel = workdir.relative(edits.edits_dir(run_dir) / args.edit_id)
    confirm(args, f"Xoá phiên bản {args.edit_id} của run {args.run_id}?", [rel])
    edits.delete_edit(run_dir, args.edit_id)
    emit(args, {"removed": args.edit_id}, f"đã xoá {rel}")
    return 0


def edit_render(args: argparse.Namespace) -> int:
    """Render camera ghi sẵn từ gói có phiên bản trong môi trường GPU hiện tại.

    Args:
        args: Tham số dòng lệnh có run, edit, camera, kích thước và dải khung.

    Returns:
        Mã thoát 0 sau khi đã ghi video và nguồn gốc nguyên tử.
    """
    from drive2sim.sim.package_video import render_package_video

    run_dir = Workdir.from_env(args.workdir).find_run(args.run_id)
    result = render_package_video(
        run_dir,
        args.edit_id,
        args.out,
        camera_id=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        start=args.start,
        stop=args.stop,
    )
    emit(args, result, f"đã ghi {args.out / 'video.mp4'}")
    return 0
