"""Kiểm tra ``drive2sim.engine.chunk_group``: chia đoạn khung thành chunk chồng nhau."""

import subprocess
import sys
from pathlib import Path

import pytest

from drive2sim.engine.chunk_group import (
    Chunk,
    ChunkError,
    ChunkGroup,
    chunk_ranges,
    chunk_sources,
    chunk_split_id,
)
from drive2sim.engine.workdir import Workdir


def test_chunk_ranges_match_long_drive_layout() -> None:
    # Cách chia của cảnh dài KITTI-360 (c1, c2, c3): 176 khung, chồng 32.
    assert chunk_ranges((0, 463), 176, 32) == [(0, 175), (144, 319), (288, 463)]


def test_short_tail_is_merged_into_previous_chunk() -> None:
    # Chunk cuối (288, 300) chỉ 13 khung, không dài hơn đoạn chồng: gộp vào chunk trước.
    assert chunk_ranges((0, 300), 176, 32) == [(0, 175), (144, 300)]


def test_range_shorter_than_length_is_one_chunk() -> None:
    assert chunk_ranges((10, 50), 176, 32) == [(10, 50)]


@pytest.mark.parametrize(("length", "overlap"), [(4, 1), (40, 0), (40, 40)])
def test_bad_parameters_are_rejected(length: int, overlap: int) -> None:
    with pytest.raises(ChunkError):
        chunk_ranges((0, 463), length, overlap)


def test_split_id_names_chunk_and_frames() -> None:
    assert chunk_split_id("every8_stereo", 1, (144, 319)) == "every8_stereo_c2_144_319"


def _group(run_ids: list) -> ChunkGroup:
    """Nhóm chunk tối giản với các run cho trước (``None`` là chunk chưa có run)."""
    chunks = [
        Chunk(index=i, frame_range=(i * 10, i * 10 + 12), owned=(i * 10, i * 10 + 11),
              split_id=f"chunk{i}", run_id=run_id)
        for i, run_id in enumerate(run_ids)
    ]  # fmt: skip
    return ChunkGroup(
        group_id="g1", scene_id="s", base_split_id="all", length=12, overlap=2, chunks=chunks
    )


def _export(
    workdir: Path, run_id: str, files: tuple = ("done", "scene.ply", "cameras.json")
) -> Path:
    """Tạo thư mục ``export.ply_world`` giả của một run với các file cho trước."""
    folder = workdir / "runs" / "s" / "streetgs" / run_id / "d2s" / "stages" / "export.ply_world"
    folder.mkdir(parents=True)
    for name in files:
        (folder / name).write_text("x")
    return folder


def test_chunk_sources_lists_exported_chunks_in_order(tmp_path: Path) -> None:
    runs = ["20261201-000000-streetgs-aaaa", "20261201-000001-streetgs-bbbb"]
    folders = [_export(tmp_path, run_id) for run_id in runs]
    assert chunk_sources(Workdir(tmp_path), _group(runs)) == folders


def test_chunk_sources_waits_for_every_chunk(tmp_path: Path) -> None:
    runs = ["20261201-000000-streetgs-aaaa", "20261201-000001-streetgs-bbbb"]
    _export(tmp_path, runs[0])
    _export(tmp_path, runs[1], files=("scene.ply", "cameras.json"))  # chưa có done
    assert chunk_sources(Workdir(tmp_path), _group(runs)) is None
    assert chunk_sources(Workdir(tmp_path), _group([runs[0], None])) is None
    assert chunk_sources(Workdir(tmp_path), _group(runs[:1])) is None  # một chunk: không gộp


def test_chunk_group_does_not_import_numpy() -> None:
    # Studio bản nhẹ (.[studio]) không có numpy; GET /api/runs/{id}/splats gọi chunk_sources.
    code = "import sys, drive2sim.engine.chunk_group; print('numpy' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[3],  # gốc repo, để import được drive2sim
    )
    assert result.stdout.strip() == "False"
