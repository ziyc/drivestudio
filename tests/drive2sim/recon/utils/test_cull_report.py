"""Kiểm tra ``recon/utils/cull_report.py``: gán lý do cull cho từng Gaussian và dòng log.

Mỗi Gaussian bị cull được tính đúng một lần, theo thứ tự ưu tiên opacity, oob, big, screen,
fastgs, nên tổng các lý do bằng tổng số bị cull.
"""

import pytest

torch = pytest.importorskip("torch")

from drive2sim.recon.utils.cull_report import (  # noqa: E402
    CULL_REASONS,
    attribute_culls,
    count_reasons,
    format_cull_report,
)


def one_hot(size: int, index: int) -> "torch.Tensor":
    mask = torch.zeros(size, dtype=torch.bool)
    mask[index] = True
    return mask


def test_each_reason_counts_its_own_gaussian() -> None:
    reasons = {name: one_hot(5, index) for index, name in enumerate(CULL_REASONS)}
    counts = attribute_culls(reasons)
    assert counts == {name: 1 for name in CULL_REASONS}


def test_gaussian_with_several_reasons_is_counted_once_by_priority() -> None:
    both = torch.tensor([True, False, False])
    reasons = {
        "opacity": both,
        "oob": torch.tensor([True, True, False]),
        "fastgs": torch.tensor([True, True, True]),
    }
    counts = attribute_culls(reasons)
    assert counts == {"opacity": 1, "oob": 1, "big": 0, "screen": 0, "fastgs": 1}
    assert sum(counts.values()) == 3


def test_missing_reasons_count_zero() -> None:
    counts = attribute_culls({"opacity": torch.tensor([True, False])})
    assert counts == {"opacity": 1, "oob": 0, "big": 0, "screen": 0, "fastgs": 0}


def test_format_line_lists_total_and_every_reason() -> None:
    counts = {"opacity": 3, "oob": 120, "big": 0, "screen": 4, "fastgs": 7}
    assert format_cull_report(counts) == (
        "     Cull: 134 (opacity 3, oob 120, big 0, screen 4, fastgs 7)"
    )


def test_format_line_has_class_and_overlapping_counts() -> None:
    counts = {"opacity": 3, "oob": 120, "big": 0, "screen": 4, "fastgs": 7}
    any_counts = {"opacity": 9, "oob": 130, "big": 0, "screen": 4, "fastgs": 7}
    assert format_cull_report(counts, any_counts, "RigidNodes#") == (
        "     Cull [RigidNodes#]: 134 (opacity 3, oob 120, big 0, screen 4, fastgs 7)"
        " | any: opacity 9, oob 130, big 0, screen 4, fastgs 7"
    )


def test_count_reasons_does_not_deduplicate() -> None:
    reasons = {
        "opacity": torch.tensor([True, False]),
        "oob": torch.tensor([True, True]),
    }
    assert count_reasons(reasons) == {"opacity": 1, "oob": 2, "big": 0, "screen": 0, "fastgs": 0}


def test_unknown_reason_is_rejected() -> None:
    with pytest.raises(ValueError):
        attribute_culls({"banana": torch.tensor([True])})
