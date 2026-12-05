"""Đếm Gaussian bị cull theo từng lý do để ghi log (kế hoạch long_drive_fullopt_vast.md).

File này chứa:
- ``CULL_REASONS``: các lý do cull theo thứ tự ưu tiên (opacity, ra ngoài box, quá lớn, quá lớn
  trên màn hình, FastGS).
- ``attribute_culls``: nhận mask của từng lý do, gán mỗi Gaussian bị cull cho đúng một lý do
  (lý do đứng trước thắng) rồi đếm.
- ``count_reasons``: đếm riêng từng lý do, không loại trùng (một Gaussian dính nhiều lý do thì
  tính ở mỗi lý do), để thấy lý do bị che khuất bởi thứ tự ưu tiên.
- ``format_cull_report``: dựng dòng log
  ``Cull [<lớp>]: N (opacity a, oob b, big c, screen d, fastgs e) | any: opacity a', ...``.

``VanillaGaussians.cull_gaussians`` và ``RigidNodes.cull_gaussians`` gọi file này ngay sau khi
tính các mask, để biết lớp ``RigidNodes`` mất Gaussian vì lý do nào (trên cảnh dài, mất 127.037
trên 150.520 Gaussian ở lần cull đầu). Chỉ đếm và ghi log, không đổi tập Gaussian bị cull.
"""

from collections.abc import Mapping
from typing import Optional

import torch

CULL_REASONS = ("opacity", "oob", "big", "screen", "fastgs")
"""Thứ tự ưu tiên khi một Gaussian dính nhiều lý do; ``oob`` là ra ngoài box của vật thể."""


def attribute_culls(reasons: Mapping[str, torch.Tensor]) -> dict[str, int]:
    """Đếm số Gaussian bị cull theo từng lý do, mỗi Gaussian chỉ tính một lần.

    Args:
        reasons: Mask bool theo lý do, khoá thuộc ``CULL_REASONS``; lý do không có coi là không
            có Gaussian nào. Các mask cùng độ dài.

    Returns:
        Số Gaussian của từng lý do trong ``CULL_REASONS`` (đủ mọi khoá, theo thứ tự ưu tiên).

    Raises:
        ValueError: Nếu có khoá không thuộc ``CULL_REASONS``.
    """
    unknown = set(reasons) - set(CULL_REASONS)
    if unknown:
        raise ValueError(f"lý do cull không biết: {sorted(unknown)}")
    counts = {name: 0 for name in CULL_REASONS}
    claimed = None
    for name in CULL_REASONS:
        mask = reasons.get(name)
        if mask is None:
            continue
        mask = mask.reshape(-1)
        if claimed is None:
            claimed = torch.zeros_like(mask)
        counts[name] = int((mask & ~claimed).sum())
        claimed = claimed | mask
    return counts


def count_reasons(reasons: Mapping[str, torch.Tensor]) -> dict[str, int]:
    """Đếm từng lý do riêng, không loại trùng giữa các lý do.

    Args:
        reasons: Như ``attribute_culls``.

    Returns:
        Số Gaussian dính từng lý do trong ``CULL_REASONS``; tổng có thể lớn hơn số bị cull.

    Raises:
        ValueError: Nếu có khoá không thuộc ``CULL_REASONS``.
    """
    unknown = set(reasons) - set(CULL_REASONS)
    if unknown:
        raise ValueError(f"lý do cull không biết: {sorted(unknown)}")
    return {
        name: int(reasons[name].sum()) if reasons.get(name) is not None else 0
        for name in CULL_REASONS
    }


def format_cull_report(
    counts: Mapping[str, int],
    any_counts: Optional[Mapping[str, int]] = None,
    class_prefix: str = "",
) -> str:
    """Dựng dòng log của một lần cull từ kết quả ``attribute_culls``.

    Args:
        counts: Số Gaussian theo lý do, mỗi Gaussian một lý do (``attribute_culls``).
        any_counts: Số Gaussian dính từng lý do kể cả khi trùng (``count_reasons``); ``None`` thì
            không in phần ``any``.
        class_prefix: Tên lớp Gaussian (``class_prefix`` của model), để biết dòng của lớp nào.

    Returns:
        Chuỗi dạng ``     Cull [RigidNodes#]: 134 (opacity 3, oob 120, big 0, screen 4,
        fastgs 7) | any: opacity 9, oob 130, big 0, screen 4, fastgs 7``.
    """
    detail = ", ".join(f"{name} {counts[name]}" for name in CULL_REASONS)
    tag = f" [{class_prefix}]" if class_prefix else ""
    line = f"     Cull{tag}: {sum(counts.values())} ({detail})"
    if any_counts is not None:
        line += " | any: " + ", ".join(f"{name} {any_counts[name]}" for name in CULL_REASONS)
    return line
