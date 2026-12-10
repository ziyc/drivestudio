"""Kiểm tra ``drive2sim/scripts/novel_metrics.py`` trên ảnh tổng hợp.

- Mặt đất trống / mỏng tính trên pixel mặt đất; alpha < 0,9 tính trên cả ảnh.
- Độ sắc mặt đất: ảnh có vân cao hơn ảnh phẳng; không có mặt đất thì ``nan``.
- PSNR giữa render và ảnh đã Fixer, và |Δ| trên mặt đất.
- Gộp theo chỗ nối: khung trong ±``window`` khung quanh chỗ nối tách khỏi phần còn lại.
"""

import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from drive2sim.scripts import novel_metrics  # noqa: E402


def _frame() -> dict:
    height, width = 20, 20
    ground = np.zeros((height, width), bool)
    ground[10:, :] = True
    alpha = np.ones((height, width), np.float32)
    alpha[10:15, :] = 0.0  # nửa trên của mặt đất: trống
    alpha[15:18, :] = 0.7  # tiếp theo: mỏng
    rng = np.random.default_rng(0)
    render = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    return {"render": render, "alpha": alpha, "ground": ground}


def test_ground_hole_thin_and_alpha_fractions() -> None:
    frame = _frame()
    row = novel_metrics.frame_metrics(frame["render"], frame["alpha"], None, frame["ground"])
    assert row["ground_hole_pct"] == pytest.approx(50.0)  # 5 / 10 hàng mặt đất
    assert row["ground_thin_pct"] == pytest.approx(80.0)  # alpha < 0,9: 5 trống + 3 mỏng
    assert row["alpha_lt_0_9_pct"] == pytest.approx(100 * 8 / 20)
    assert "psnr_render_fixed" not in row


def test_sharpness_higher_for_texture_and_nan_without_ground() -> None:
    ground = np.ones((16, 16), bool)
    flat = np.full((16, 16, 3), 0.5, np.float32)
    textured = np.tile(np.array([0.0, 1.0], np.float32), (16, 8))[..., None].repeat(3, -1)
    assert novel_metrics.ground_sharpness(flat, ground) == 0.0
    assert novel_metrics.ground_sharpness(textured, ground) > 0.5
    assert math.isnan(novel_metrics.ground_sharpness(flat, np.zeros((16, 16), bool)))


def test_fixer_delta_and_psnr() -> None:
    frame = _frame()
    fixed = frame["render"].copy()
    row_same = novel_metrics.frame_metrics(frame["render"], frame["alpha"], fixed, frame["ground"])
    assert row_same["delta_ground"] == 0.0 and math.isinf(row_same["psnr_render_fixed"])
    fixed[10:, :] = np.clip(fixed[10:, :].astype(int) + 10, 0, 255).astype(np.uint8)
    row = novel_metrics.frame_metrics(frame["render"], frame["alpha"], fixed, frame["ground"])
    assert 0 < row["delta_ground"] <= 10 / 255 + 1e-6
    assert 20 < row["psnr_render_fixed"] < 40


def test_seam_window_splits_frames_near_and_far() -> None:
    rows = [{"ground_hole_pct": 90.0 if 20 <= i <= 28 else 10.0} for i in range(60)]
    result = novel_metrics.aggregate(rows, seams=[24], window=4)
    mean_all = np.mean([row["ground_hole_pct"] for row in rows])
    assert result["all"]["ground_hole_pct"] == pytest.approx(mean_all)
    assert result["near_seams"]["frames"] == 8  # 20..27
    assert result["near_seams"]["ground_hole_pct"] == pytest.approx(90.0)
    # 52 khung xa chỗ nối: 51 khung 10 % và khung 28 (90 %)
    assert result["far_from_seams"]["ground_hole_pct"] == pytest.approx((51 * 10 + 90) / 52)
    assert "near_seams" not in novel_metrics.aggregate(rows, seams=[], window=4)


def test_measure_dir_reads_the_fixer_frames_layout(tmp_path: Path) -> None:
    imageio = pytest.importorskip("imageio.v2")
    frame = _frame()
    for sub in ("render", "alpha", "fixed", "ground"):
        (tmp_path / sub).mkdir()
    for index in range(3):
        name = f"{index:06d}.png"
        imageio.imwrite(tmp_path / "render" / name, frame["render"])
        imageio.imwrite(tmp_path / "fixed" / name, frame["render"])
        imageio.imwrite(tmp_path / "alpha" / name, (frame["alpha"] * 255).astype(np.uint8))
        imageio.imwrite(tmp_path / "ground" / name, frame["ground"].astype(np.uint8) * 255)
    result = novel_metrics.measure_dir(tmp_path)
    assert result["frames"] == 3 and result["ground_mask"] == "ground/"
    assert result["all"]["ground_hole_pct"] == pytest.approx(50.0, abs=1.0)
