"""Kiểm tra ``drive2sim/scripts/setup_long_fullopt.py``: split chunk c3 và file định nghĩa.

- Split c3 phủ khung 288–463, thẳng hàng với c2 (khung test chung 3) và với block 0–463.
- ``build_definition``: mục ``chunked`` gồm c1, c2, c3; các run cả cảnh vào một nhóm track B.
"""

from drive2sim.core.split import every_nth_frame_pairs
from drive2sim.scripts import setup_benchmark_week04 as week04
from drive2sim.scripts import setup_long_fullopt as long_fullopt


def _tests(frame_range: tuple[int, int]) -> set[int]:
    _, test = every_nth_frame_pairs(frame_range, ["image_00"], 8, [])
    return {frame for frame, _ in test}


def test_c3_chunk_has_176_frames_and_test_frames_aligned_with_c2() -> None:
    start, end = long_fullopt.C3_RANGE
    assert end - start + 1 == 176
    assert start % 8 == 0
    c2_tests = _tests(week04.TRIAL_CHUNKS[1])
    c3_tests = _tests(long_fullopt.C3_RANGE)
    assert {frame for frame in c3_tests if frame <= 319} == c2_tests & c3_tests
    assert len(c2_tests & c3_tests) == 3
    assert min(c3_tests) == 288 + 8
    assert all((frame - 288) % 8 == 0 for frame in c3_tests)


def test_c3_split_plan_uses_stereo_with_image_01_test_only() -> None:
    plan = long_fullopt.C3_SPLIT_PLAN
    assert plan.split_id == "every8_stereo_t464_c3"
    assert plan.scene_id == week04.LONG_SCENE
    assert plan.cameras == week04.STEREO
    assert plan.test_only == ("image_01",)
    assert plan.index_range == (288, 463)


def test_definition_has_chunked_entry_with_three_chunks_and_long_group() -> None:
    result = long_fullopt.build_definition(
        c1_run="20261127-201027-omnire-2f64",
        c2_run="20261127-205220-omnire-f7f0",
        c3_run="20261204-100000-omnire-c3c3",
        long_runs=["20261127-225543-omnire-938c", "20261204-200000-omnire-f1f1"],
    )
    (item,) = result.chunked
    assert item.scene_id == week04.LONG_SCENE
    assert [(c.split_id, c.run_id) for c in item.chunks] == [
        (week04.TRIAL_CHUNK_SPLITS[0], "20261127-201027-omnire-2f64"),
        (week04.TRIAL_CHUNK_SPLITS[1], "20261127-205220-omnire-f7f0"),
        (long_fullopt.C3_SPLIT, "20261204-100000-omnire-c3c3"),
    ]
    (entry,) = result.entries
    assert (entry.scene_id, entry.split_id) == (week04.LONG_SCENE, week04.LONG_SPLIT)
    assert entry.runs == ["20261127-225543-omnire-938c", "20261204-200000-omnire-f1f1"]


def test_definition_without_long_runs_has_only_chunked() -> None:
    result = long_fullopt.build_definition("a", "b", "c", [])
    assert result.entries == []
    assert len(result.chunked) == 1
