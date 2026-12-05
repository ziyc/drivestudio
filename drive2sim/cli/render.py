"""Nhóm lệnh ``d2s render``: render video quỹ đạo mới (L2), liệt kê và xoá các lần render.

File này chứa:
- ``register``: thêm nhóm lệnh ``render`` (``novel``, ``list``, ``delete``) vào parser ``d2s``.
- ``render_novel``: dựng tham số đầy đủ, kiểm điều kiện L2 và môi trường cục bộ, chạy stage
  ``render.novel`` qua ``reset_stage`` + ``execute_run``.
- ``render_list``: đọc mọi ``render.novel/*/novel.json`` của run, in bảng hoặc JSON.
- ``render_delete``: xoá một thư mục ``render.novel/<render_id>/`` sau khi hỏi xác nhận.

Theo CONTRACTS mục 8.1, 10.4 và ARCHITECTURE mục 2.20.
"""

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional

from drive2sim.cli.output import UsageError, confirm, emit, event_printer, format_table
from drive2sim.core import files, identifiers
from drive2sim.core.schema import NovelRender, RunRecord
from drive2sim.engine.approaches import load_approach
from drive2sim.engine.environment import require_local_environment
from drive2sim.engine.registry import produces_artifact
from drive2sim.engine.run import (
    D2S_DIR,
    RUN_FILE,
    RunActiveError,
    execute_run,
    require_enabled_approach,
    reset_stage,
    run_is_active,
)
from drive2sim.engine.workdir import Workdir
from drive2sim.stages.render.novel import (
    META_FILE,
    STAGE_ID,
    NovelParams,
    delete_render,
    list_renders,
    require_renderable_run,
    validate_novel_params,
)


def _parse_size(raw: Optional[str]) -> tuple[Optional[int], Optional[int]]:
    """Tách chuỗi ``WxH`` (ví dụ ``800x450``) thành ``(width, height)``."""
    if raw is None:
        return None, None
    parts = raw.lower().split("x")
    if len(parts) != 2:
        raise UsageError(f"--size {raw!r}: cần dạng <rộng>x<cao>, ví dụ 800x450")
    try:
        width, height = int(parts[0]), int(parts[1])
    except ValueError:
        raise UsageError(f"--size {raw!r}: chiều rộng và chiều cao phải là số nguyên") from None
    if width <= 0 or height <= 0:
        raise UsageError(f"--size {raw!r}: chiều rộng và chiều cao phải dương")
    return width, height


def _parse_frames(raw: Optional[str]) -> Optional[tuple[int, int]]:
    """Tách chuỗi ``a,b`` (ví dụ ``0,50``) thành đoạn khung ``(đầu, cuối)``."""
    if raw is None:
        return None
    parts = raw.split(",")
    if len(parts) != 2:
        raise UsageError(f"--frames {raw!r}: cần dạng <đầu>,<cuối>, ví dụ 0,50")
    try:
        start, end = int(parts[0]), int(parts[1])
    except ValueError:
        raise UsageError(f"--frames {raw!r}: chỉ số khung phải là số nguyên") from None
    if start < 0 or end < start:
        raise UsageError(f"--frames {raw!r}: cần 0 <= đầu <= cuối")
    return start, end


def _stage_trajectory_file(source: Path, run_dir: Path, workdir: Workdir, render_id: str) -> str:
    """Bảo đảm file quỹ đạo nằm trong ``workdir`` và trả về đường dẫn tương đối.

    Nếu file nguồn nằm ngoài ``workdir``, chép vào ``<run>/d2s/inputs/<render_id>.trajectory.json``
    để ``render_video.py`` đọc an toàn mà không cần thoát ra ngoài thư mục làm việc.
    """
    resolved = source.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"không tìm thấy file quỹ đạo: {source}")
    root = workdir.root.resolve()
    if root in resolved.parents:
        return workdir.relative(resolved)
    inputs_dir = run_dir / D2S_DIR / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    dest = inputs_dir / f"{render_id}.trajectory.json"
    shutil.copy2(resolved, dest)
    return workdir.relative(dest)


def register(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
    common: argparse.ArgumentParser,
) -> None:
    """Thêm nhóm lệnh ``render`` vào parser của ``d2s``."""
    group = subparsers.add_parser("render", help="render quỹ đạo mới (L2), liệt kê và xoá")
    actions = group.add_subparsers(dest="action", required=True)

    novel_p = actions.add_parser("novel", parents=[common], help="render video theo quỹ đạo mới")
    novel_p.add_argument("run_id")
    novel_p.add_argument("--name", default="", help="nhãn ngắn cho lần render")
    novel_p.add_argument("--camera", default=None, help="camera nguồn (mặc định camera đầu)")
    novel_p.add_argument(
        "--shift-right", type=float, default=0.0, help="dời sang phải theo trục +x camera (m)"
    )
    novel_p.add_argument(
        "--shift-up", type=float, default=0.0, help="dời lên trên theo trục -y camera (m)"
    )
    novel_p.add_argument(
        "--yaw", type=float, default=0.0, help="quay ngang quanh trục -y camera (độ, dương trái)"
    )
    novel_p.add_argument(
        "--pitch", type=float, default=0.0, help="ngẩng/cúi quanh trục +x camera (độ, dương lên)"
    )
    novel_p.add_argument(
        "--trajectory", type=Path, default=None, help="file trajectory.json thay cho offset"
    )
    novel_p.add_argument(
        "--model",
        choices=["opencv_pinhole", "opencv_fisheye", "ftheta"],
        default=None,
        help="mô hình ống kính ảo",
    )
    novel_p.add_argument("--fov", type=float, default=None, help="góc nhìn ngang (độ)")
    novel_p.add_argument("--size", default=None, help="kích thước ảnh <rộng>x<cao>, ví dụ 800x450")
    novel_p.add_argument(
        "--frames", default=None, help="đoạn khung <đầu>,<cuối> tính cả hai đầu, ví dụ 0,50"
    )
    novel_p.add_argument("--fps", type=float, default=10.0, help="FPS của video đầu ra")
    novel_p.add_argument(
        "--preset",
        choices=["chase"],
        default=None,
        help=(
            "quỹ đạo dựng sẵn: chase = góc nhìn Reality View, camera bay sau xe kiểu Tesla "
            "Reality View (mặc định 1024x576)"
        ),
    )
    novel_p.add_argument(
        "--fixer", action="store_true", help="vá từng khung bằng Fixer, ghi thêm novel_fixer.mp4"
    )
    novel_p.add_argument(
        "--fixer-mode",
        choices=["full", "holes"],
        default="full",
        help="full: nguyên ảnh Fixer; holes: chỉ thay chỗ splat phủ ít (trộn theo alpha)",
    )
    novel_p.add_argument(
        "--fixer-dtype",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="kiểu số của Fixer; auto: bf16 nếu GPU hỗ trợ, không thì fp16 rồi fp32",
    )
    novel_p.add_argument(
        "--keep-frames",
        action="store_true",
        help="giữ fixer_frames/ (render, alpha, fixed) sau vòng Fixer để đo bằng novel_metrics",
    )
    novel_p.add_argument(
        "--chase-distance",
        type=float,
        default=None,
        help="với --preset chase: khoảng cách camera tới pivot (m); mặc định của ChaseRig",
    )
    novel_p.add_argument(
        "--chase-elevation",
        type=float,
        default=None,
        help="với --preset chase: góc nâng camera (độ); mặc định của ChaseRig",
    )
    novel_p.add_argument(
        "--chase-shift-right",
        type=float,
        default=0.0,
        help="với --preset chase: dời thêm sang phải theo trục +x camera chase (m)",
    )
    novel_p.set_defaults(handler=render_novel)

    list_p = actions.add_parser(
        "list", parents=[common], help="liệt kê các lần render quỹ đạo mới"
    )
    list_p.add_argument("run_id")
    list_p.set_defaults(handler=render_list)

    del_p = actions.add_parser("delete", parents=[common], help="xoá một lần render quỹ đạo mới")
    del_p.add_argument("run_id")
    del_p.add_argument("render_id")
    del_p.set_defaults(handler=render_delete)


def render_novel(args: argparse.Namespace) -> int:
    """Chạy ``render.novel`` cho một run đã train và in ``render_id``."""
    workdir = Workdir.from_env(args.workdir)
    run_dir = workdir.find_run(args.run_id)
    record = files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)

    require_enabled_approach(record.approach.approach_id)
    require_renderable_run(run_dir, record)
    codebase = load_approach(record.approach.approach_id).codebase
    require_local_environment(
        codebase,
        needs_smpl=produces_artifact([s.stage_id for s in record.stages], "smpl"),
        workdir_root=workdir.root,
    )

    width, height = _parse_size(args.size)
    frames = _parse_frames(args.frames)
    render_id = identifiers.make_render_id()

    trajectory_rel: Optional[str] = None
    if args.trajectory is not None:
        trajectory_rel = _stage_trajectory_file(args.trajectory, run_dir, workdir, render_id)

    try:
        # Truyền đủ mọi khoá của NovelParams để reset_stage không ghép nhầm tham số lần trước.
        params = NovelParams(
            render_id=render_id,
            name=args.name,
            camera=args.camera,
            shift_right_m=args.shift_right,
            shift_up_m=args.shift_up,
            yaw_deg=args.yaw,
            pitch_deg=args.pitch,
            trajectory_file=trajectory_rel,
            model=args.model,
            fov_deg=args.fov,
            width=width,
            height=height,
            frames=frames,
            fps=args.fps,
            preset=args.preset,
            fixer=args.fixer,
            fixer_mode=args.fixer_mode,
            fixer_dtype=args.fixer_dtype,
            keep_frames=args.keep_frames,
            chase_distance_m=args.chase_distance,
            chase_elevation_deg=args.chase_elevation,
            chase_shift_right_m=args.chase_shift_right,
        )
        validate_novel_params(run_dir, record, workdir, params)
    except ValueError as error:
        raise UsageError(str(error)) from None
    reset_stage(run_dir, STAGE_ID, params=params.model_dump())
    finished = execute_run(run_dir, workdir, sink=event_printer(args))
    novel_stage = next((s for s in finished.stages if s.stage_id == STAGE_ID), None)
    if finished.status != "succeeded" or (novel_stage and novel_stage.status != "succeeded"):
        detail = (
            novel_stage.error.message
            if novel_stage and novel_stage.error
            else f"stage {STAGE_ID}: {novel_stage.status if novel_stage else finished.status}"
        )
        emit(args, finished.model_dump(mode="json"), detail)
        return 1

    meta_path = run_dir / D2S_DIR / "stages" / STAGE_ID / render_id / META_FILE
    meta = files.load(meta_path, NovelRender)
    if meta.synthetic_timeline and not getattr(args, "quiet", False):
        print(
            f"cảnh báo: cảnh {record.scene_id} chưa có timestamps.txt nên đang dùng mốc giả "
            f"10 Hz; ghi bù bằng: d2s scene timestamps {record.scene_id} --source <thư mục gốc>",
            file=sys.stderr,
        )
    emit(args, meta.model_dump(mode="json"), render_id)
    return 0


def render_list(args: argparse.Namespace) -> int:
    """Liệt kê mọi lần render quỹ đạo mới của run."""
    workdir = Workdir.from_env(args.workdir)
    run_dir = workdir.find_run(args.run_id)
    items = list_renders(run_dir)
    payload = [item.model_dump(mode="json") for item in items]
    if not items:
        emit(args, payload, "chưa có lần render quỹ đạo mới nào")
        return 0
    rows = [
        [
            item.render_id,
            item.name or "–",
            item.camera or "–",
            item.model,
            f"{item.width}x{item.height}",
            item.num_frames,
            f"{item.render_ms_mean:.1f} ms",
            item.created_utc.strftime("%Y-%m-%d %H:%M:%SZ"),
        ]
        for item in items
    ]
    table = format_table(
        ["render_id", "name", "camera", "model", "size", "frames", "ms/frame", "created_utc"],
        rows,
    )
    emit(args, payload, table)
    return 0


def render_delete(args: argparse.Namespace) -> int:
    """Xoá một lần render quỹ đạo mới khỏi run."""
    workdir = Workdir.from_env(args.workdir)
    run_dir = workdir.find_run(args.run_id)
    if run_is_active(run_dir):
        raise RunActiveError(f"run {args.run_id} đang chạy; chờ chạy xong rồi mới xoá")
    identifiers.check_render_id(args.render_id)
    target = run_dir / D2S_DIR / "stages" / STAGE_ID / args.render_id
    if not target.is_dir():
        raise FileNotFoundError(f"run {args.run_id} không có lần render {args.render_id}")
    rel = workdir.relative(target)
    confirm(args, f"Xoá lần render {args.render_id} của run {args.run_id}?", [rel])
    delete_render(run_dir, args.render_id)
    emit(args, {"removed": rel}, f"đã xoá {rel}")
    return 0
