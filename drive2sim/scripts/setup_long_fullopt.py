"""Chuẩn bị run tối ưu đầy đủ cảnh dài KITTI-360: split chunk c3 và file định nghĩa benchmark.

File này chứa:
- ``C3_SPLIT_PLAN``: split ``every8_stereo_t464_c3`` (khung 288–463) của chunk thứ ba, cùng kiểu
  với ``TRIAL_CHUNK_SPLITS`` của tuần 04.
- ``create_c3_split``: tạo split đó trên cảnh dài (bỏ qua nếu đã có).
- ``build_definition``, ``write_definition``: dựng và ghi ``benchmarks/long_fullopt.yaml`` có mục
  ``chunked`` c1 + c2 + c3 và nhóm track B của các run cả cảnh.

Dòng lệnh (``D2S_WORKDIR`` hoặc ``--workdir`` chọn thư mục làm việc):

    python -m drive2sim.scripts.setup_long_fullopt splits [--dry-run]
    python -m drive2sim.scripts.setup_long_fullopt definition --c3 <run_id> [--c1 ..] [--c2 ..]
        [--run <run_id> ...] [--out benchmarks/long_fullopt.yaml]

Dùng ở bước 3.5 (tạo split trên máy thuê) và mục 6 (ghi file định nghĩa) của
``docs/experiments/long_drive_fullopt_vast.md``. Không sửa ``week05.yaml``.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from drive2sim.core import files
from drive2sim.core.schema import (
    SCHEMA_VERSIONS,
    BenchmarkChunk,
    BenchmarkChunkedEntry,
    BenchmarkEntry,
    BenchmarkFile,
)
from drive2sim.engine import scenes
from drive2sim.engine.workdir import Workdir, WorkdirError
from drive2sim.scripts import setup_benchmark_week04 as week04

C3_RANGE = (288, 463)
"""Khung của chunk c3, 176 khung như c1, c2. Khung đầu là bội của 8 nên khung test (``288 + 8k``)
thẳng hàng với c2 và với cả cảnh; đoạn chồng với c2 (288–319) có 3 khung test chung."""
C3_SPLIT = "every8_stereo_t464_c3"
C3_SPLIT_PLAN = week04.SplitPlan(
    week04.LONG_SCENE,
    C3_SPLIT,
    week04.STEREO,
    ("image_01",),
    index_range=C3_RANGE,
    purpose="chunk c3 của run tối ưu đầy đủ",
)
C1_RUN = "20261127-201027-omnire-2f64"
C2_RUN = "20261127-205220-omnire-f7f0"
"""Run c1, c2 cũ (tuần 04, #16); đổi bằng ``--c1``, ``--c2`` nếu chạy lại để lấy checkpoint."""
DEFINITION_FILE = "long_fullopt.yaml"


def create_c3_split(workdir: Workdir, dry_run: bool = False) -> int:
    """Tạo split c3 trên cảnh dài nếu chưa có.

    Args:
        workdir: Thư mục làm việc.
        dry_run: Chỉ in, không ghi file.

    Returns:
        0 nếu split đã có hoặc vừa tạo, 1 nếu thiếu cảnh hoặc tạo lỗi.
    """
    plan = C3_SPLIT_PLAN
    if not (workdir.scene_dir(plan.scene_id) / "manifest.yaml").is_file():
        print(f"chưa có cảnh {plan.scene_id}; ingest bằng:\n  {week04.LONG_SCENE_INGEST}")
        return 1
    label = f"{plan.scene_id}/{plan.split_id} (khung {C3_RANGE[0]}–{C3_RANGE[1]})"
    if workdir.split_path(plan.scene_id, plan.split_id).is_file():
        print(f"đã có  {label}")
        return 0
    if dry_run:
        print(f"sẽ tạo {label}")
        return 0
    try:
        scenes.create_split(
            workdir,
            plan.scene_id,
            week04.STRATEGY,
            cameras=list(plan.cameras),
            frame_range=C3_RANGE,
            split_id=plan.split_id,
            test_only_cameras=list(plan.test_only),
        )
    except (scenes.SplitError, WorkdirError) as error:
        print(f"lỗi {label}: {error}")
        return 1
    print(f"đã tạo {label}")
    return 0


def build_definition(
    c1_run: str, c2_run: str, c3_run: str, long_runs: Sequence[str]
) -> BenchmarkFile:
    """Dựng file định nghĩa: mục ``chunked`` c1 + c2 + c3 và nhóm các run cả cảnh.

    Args:
        c1_run: Run của chunk c1 (khung 0–175).
        c2_run: Run của chunk c2 (khung 144–319).
        c3_run: Run của chunk c3 (khung 288–463).
        long_runs: Các run trên cả cảnh dài (``every8_stereo_long``); rỗng thì không có nhóm.

    Returns:
        File định nghĩa ``d2s-benchmark`` cho ``d2s benchmark``.
    """
    chunks = [
        BenchmarkChunk(split_id=week04.TRIAL_CHUNK_SPLITS[0], run_id=c1_run),
        BenchmarkChunk(split_id=week04.TRIAL_CHUNK_SPLITS[1], run_id=c2_run),
        BenchmarkChunk(split_id=C3_SPLIT, run_id=c3_run),
    ]
    chunked = BenchmarkChunkedEntry(
        bench_track="B",
        label="C3: 3 chunk trên 464 khung (c1 + c2 + c3)",
        scene_id=week04.LONG_SCENE,
        chunks=chunks,
    )
    entries = []
    if long_runs:
        entries.append(
            BenchmarkEntry(
                bench_track="B",
                scene_id=week04.LONG_SCENE,
                split_id=week04.LONG_SPLIT,
                runs=list(long_runs),
            )
        )
    return BenchmarkFile(
        schema_version=SCHEMA_VERSIONS["benchmark"], entries=entries, chunked=[chunked]
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm vào dòng lệnh."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workdir", type=Path, help="thư mục làm việc; mặc định D2S_WORKDIR")
    actions = parser.add_subparsers(dest="action", required=True)
    splits = actions.add_parser("splits", help="tạo split chunk c3")
    splits.add_argument("--dry-run", action="store_true", help="chỉ in, không ghi file")
    definition = actions.add_parser("definition", help="ghi file định nghĩa benchmark")
    definition.add_argument("--c1", default=C1_RUN, help="run của chunk c1")
    definition.add_argument("--c2", default=C2_RUN, help="run của chunk c2")
    definition.add_argument("--c3", required=True, help="run của chunk c3")
    definition.add_argument(
        "--run", action="append", default=[], help="run cả cảnh dài (lặp lại cho nhiều run)"
    )
    definition.add_argument("--out", type=Path, help=f"mặc định benchmarks/{DEFINITION_FILE}")
    args = parser.parse_args(argv)
    workdir = Workdir.from_env(args.workdir)
    if args.action == "splits":
        return create_c3_split(workdir, args.dry_run)
    benchmark = build_definition(args.c1, args.c2, args.c3, args.run)
    path = files.dump(benchmark, args.out or workdir.benchmarks_dir / DEFINITION_FILE)
    print(f"đã ghi {path}; xem bằng: d2s benchmark {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
