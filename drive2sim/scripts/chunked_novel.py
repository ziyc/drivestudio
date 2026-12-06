"""Nối Reality View của các chunk thành một video cho cảnh dài chia chunk (c1 + c2 + c3).

File này chứa:
- ``ChunkPlan``, ``plan_chunks``: mỗi chunk chỉ render phần lõi (cắt giữa đoạn chồng, như
  ``drive2sim.engine.chunked.owner_ranges``) và đoạn khung đó tính từ khung đầu của chunk, là chỉ
  số khung mà ``render.novel`` nhận.
- ``seam_video_frames``, ``write_seams``: chỉ số khung video của chỗ nối, ghi ``seams.json`` để
  ``novel_metrics.py`` đo số trong ±24 khung quanh chỗ nối.
- ``concat_list``, ``build_concat_command``: nối các video bằng ffmpeg (``-c copy``: các video
  cùng codec, cỡ, fps vì cùng ``render.novel``).

Dòng lệnh:

    python -m drive2sim.scripts.chunked_novel plan --chunk 0-175 --chunk 144-319 --chunk 288-463
    python -m drive2sim.scripts.chunked_novel concat --chunk 0-175 --chunk 144-319 \
        --chunk 288-463 --video c1/novel.mp4 --video c2/novel.mp4 --video c3/novel.mp4 \
        --out chunked/novel.mp4

``plan`` in đoạn khung ``--frames`` của từng chunk để chạy ``d2s render novel <run_id> --preset
chase --frames <đầu>,<cuối>``; ``concat`` nối các video đã render (``novel.mp4`` hoặc
``novel_fixer.mp4``) theo thứ tự chunk và ghi ``seams.json`` cạnh video. Dùng ở mục 5 của
``docs/experiments/long_drive_fullopt_vast.md``; cần checkpoint ``checkpoint_final.pth`` của cả ba
chunk để render.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from drive2sim.engine.chunked import owner_ranges


@dataclass(frozen=True)
class ChunkPlan:
    """Phần một chunk phải render.

    Attributes:
        frame_range: Đoạn khung của chunk trong cảnh, tính cả hai đầu.
        core: Đoạn khung lõi trong cảnh (sau khi cắt giữa đoạn chồng).
        local_frames: ``core`` tính từ khung đầu của chunk, là ``--frames`` của ``render.novel``.
    """

    frame_range: tuple[int, int]
    core: tuple[int, int]
    local_frames: tuple[int, int]


def plan_chunks(ranges: Sequence[tuple[int, int]]) -> list[ChunkPlan]:
    """Chia lõi các chunk (đã xếp theo khung đầu) và đổi sang chỉ số khung cục bộ.

    Args:
        ranges: ``frame_range`` của các chunk, ví dụ ``((0, 175), (144, 319), (288, 463))``.

    Returns:
        Một ``ChunkPlan`` cho mỗi chunk.
    """
    cores = owner_ranges(ranges)
    return [
        ChunkPlan(rng, core, (core[0] - rng[0], core[1] - rng[0]))
        for rng, core in zip(ranges, cores)
    ]


def seam_video_frames(plans: Sequence[ChunkPlan]) -> list[int]:
    """Chỉ số khung video (từ 0) của khung đầu tiên sau mỗi chỗ nối."""
    seams, total = [], 0
    for plan in plans[:-1]:
        total += plan.core[1] - plan.core[0] + 1
        seams.append(total)
    return seams


def write_seams(plans: Sequence[ChunkPlan], path: Path) -> Path:
    """Ghi ``seams.json`` (chỗ nối, lõi từng chunk, tổng số khung)."""
    total = sum(plan.core[1] - plan.core[0] + 1 for plan in plans)
    doc = {
        "seam_video_frames": seam_video_frames(plans),
        "cores": [list(plan.core) for plan in plans],
        "total_frames": total,
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return path


def concat_list(videos: Sequence[Path]) -> str:
    """Nội dung file danh sách cho concat demuxer của ffmpeg (thoát dấu nháy đơn)."""
    lines = []
    for video in videos:
        escaped = str(video.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    return "\n".join(lines) + "\n"


def build_concat_command(list_file: Path, out: Path) -> list[str]:
    """Câu lệnh ffmpeg nối các video trong ``list_file`` mà không mã hoá lại."""
    return [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
        "-i", str(list_file), "-c", "copy", str(out),
    ]  # fmt: skip


def parse_range(text: str) -> tuple[int, int]:
    """Đọc ``<đầu>-<cuối>`` thành cặp số."""
    first, last = text.split("-")
    return int(first), int(last)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm vào dòng lệnh."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "concat"):
        sub = actions.add_parser(name)
        sub.add_argument("--chunk", action="append", required=True, type=parse_range)
    concat = actions.choices["concat"]
    concat.add_argument("--video", action="append", required=True, type=Path)
    concat.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    plans = plan_chunks(sorted(args.chunk))
    if args.action == "plan":
        for plan in plans:
            first, last = plan.local_frames
            print(f"chunk {plan.frame_range}: lõi {plan.core}, --frames {first},{last}")
        return 0
    if len(args.video) != len(plans):
        print(f"cần {len(plans)} --video (một cho mỗi chunk), có {len(args.video)}")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        list_file = Path(tmp) / "list.txt"
        list_file.write_text(concat_list(args.video), encoding="utf-8")
        subprocess.run(build_concat_command(list_file, args.out), check=True)
    seams = write_seams(plans, args.out.with_name("seams.json"))
    print(f"đã ghi {args.out} và {seams}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
