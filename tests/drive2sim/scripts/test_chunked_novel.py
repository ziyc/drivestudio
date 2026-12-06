"""Kiểm tra ``drive2sim/scripts/chunked_novel.py``: chia lõi chunk, đổi chỉ số khung, chỗ nối.

- Lõi của c1, c2, c3 (0–175, 144–319, 288–463) là 0–159, 160–303, 304–463, cắt giữa đoạn chồng.
- Chỉ số khung của ``render.novel`` tính từ khung đầu của chunk.
- ``seams.json`` ghi chỉ số khung video của chỗ nối.
"""

import json
from pathlib import Path

from drive2sim.scripts import chunked_novel

CHUNKS = ((0, 175), (144, 319), (288, 463))


def test_core_ranges_cut_the_middle_of_each_overlap() -> None:
    plans = chunked_novel.plan_chunks(CHUNKS)
    assert [plan.core for plan in plans] == [(0, 159), (160, 303), (304, 463)]
    assert plans[0].core[0] == 0 and plans[-1].core[1] == 463
    flat = [frame for plan in plans for frame in range(plan.core[0], plan.core[1] + 1)]
    assert flat == list(range(464))  # phủ đủ, không trùng


def test_local_frames_count_from_the_chunk_start() -> None:
    plans = chunked_novel.plan_chunks(CHUNKS)
    assert [plan.local_frames for plan in plans] == [(0, 159), (16, 159), (16, 175)]


def test_seams_are_video_frame_indices_of_the_first_frame_after_each_join() -> None:
    plans = chunked_novel.plan_chunks(CHUNKS)
    assert chunked_novel.seam_video_frames(plans) == [160, 304]


def test_concat_list_and_command_quote_paths(tmp_path: Path) -> None:
    videos = [tmp_path / "a b.mp4", tmp_path / "it's.mp4"]
    text = chunked_novel.concat_list(videos)
    assert text.splitlines()[0] == f"file '{tmp_path}/a b.mp4'"
    assert "'\\''" in text.splitlines()[1]  # dấu nháy đơn trong tên file được thoát
    command = chunked_novel.build_concat_command(tmp_path / "list.txt", tmp_path / "out.mp4")
    assert command[:2] == ["ffmpeg", "-y"] and command[-1].endswith("out.mp4")
    assert "-c" in command and "copy" in command


def test_write_seams_file(tmp_path: Path) -> None:
    plans = chunked_novel.plan_chunks(CHUNKS)
    path = chunked_novel.write_seams(plans, tmp_path / "seams.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seam_video_frames"] == [160, 304]
    assert data["cores"] == [[0, 159], [160, 303], [304, 463]]
    assert data["total_frames"] == 464
