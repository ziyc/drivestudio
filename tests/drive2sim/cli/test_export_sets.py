"""Kiểm tra ``--set`` của ``d2s export``: giá trị đọc như JSON, sai dạng thì báo lỗi dùng lệnh."""

import pytest

from drive2sim.cli.export import parse_sets
from drive2sim.cli.output import UsageError


def test_parse_sets_reads_json_values_and_keeps_plain_strings() -> None:
    sets = ["preset=chase", "sky=true", "distance_m=12", "frames=[0, 4]"]
    assert parse_sets(sets) == {"preset": "chase", "sky": True, "distance_m": 12, "frames": [0, 4]}


def test_parse_sets_rejects_items_without_equal_sign() -> None:
    with pytest.raises(UsageError, match="KHOÁ=GIÁ_TRỊ"):
        parse_sets(["sky"])
