"""Kiểm tra ``drive2sim.engine.chunk_group``: chia đoạn khung thành chunk chồng nhau."""

import pytest

from drive2sim.engine.chunk_group import ChunkError, chunk_ranges, chunk_split_id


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
