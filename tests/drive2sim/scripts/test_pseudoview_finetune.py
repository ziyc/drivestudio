"""Kiểm tra các hàm thuần của ``pseudoview_finetune.py`` và ``export_test_frames.py``.

Chỉ kiểm phần không cần GPU: chọn khung train khỏi khung test, tên file ảnh test và lọc khung theo
đoạn chunk sở hữu.
"""

from drive2sim.scripts.export_test_frames import frame_name, in_owned_range
from drive2sim.scripts.pseudoview_finetune import select_training_frames


def test_select_training_frames_drops_test_frames_and_keeps_order() -> None:
    assert select_training_frames([5, 1, 8, 3], {1, 8}) == [5, 3]


def test_select_training_frames_accepts_numpy_like_integers() -> None:
    assert select_training_frames([0, 1, 2], [1.0, 2.0]) == [0]


def test_frame_name_pads_frame_to_three_digits() -> None:
    assert frame_name(7, 1) == "007_1"
    assert frame_name(863, 0) == "863_0"


def test_in_owned_range_includes_both_ends_and_none_means_all() -> None:
    assert in_owned_range(10, (10, 20))
    assert in_owned_range(20, (10, 20))
    assert not in_owned_range(21, (10, 20))
    assert in_owned_range(999, None)
