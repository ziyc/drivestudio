"""Kiểm tra ``drive2sim.sim.coverage``: K pinhole, mặt nạ mặt đường, số đo vùng trống."""

import math

import pytest

np = pytest.importorskip("numpy")

from drive2sim.sim import coverage  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])


def _looking_forward(height: float) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 0] = [0.0, -1.0, 0.0]
    pose[:3, 1] = [0.0, 0.0, -1.0]
    pose[:3, 2] = [1.0, 0.0, 0.0]
    pose[:3, 3] = [0.0, 0.0, height]
    return pose


def test_pinhole_K_from_fx_or_horizontal_fov() -> None:
    K = coverage.pinhole_K({"fx": 10, "fy": 11, "cx": 5, "cy": 6}, 20, 12)
    assert K[0, 0] == 10 and K[1, 1] == 11 and K[0, 2] == 5 and K[1, 2] == 6
    K = coverage.pinhole_K({"fov_deg": 90.0}, 200, 100)
    assert K[0, 0] == pytest.approx(100.0) and K[1, 1] == pytest.approx(100.0)
    assert K[0, 2] == 100 and K[1, 2] == 50
    assert coverage.pinhole_K({}, 10, 10) is None


def test_ground_mask_is_below_the_horizon_and_within_range() -> None:
    width, height = 80, 60
    K = np.array([[40.0, 0, 40], [0, 40.0, 30], [0, 0, 1]])
    mask = coverage.ground_mask(_looking_forward(2.0), K, width, height, 0.0, UP)
    assert not mask[:30].any()  # trên đường chân trời: không cắt mặt đường
    assert mask[-1].all()  # hàng đáy: mặt đường gần camera
    # Hàng ngay dưới chân trời cắt mặt đường xa hơn 40 m nên bị loại.
    far_row = 30
    distance = 2.0 / ((far_row + 0.5 - 30) / 40.0)
    assert distance > coverage.GROUND_RANGE_M and not mask[far_row].any()
    # Camera dưới mặt đường (độ cao sai): không có pixel mặt đất.
    assert not coverage.ground_mask(_looking_forward(-1.0), K, width, height, 0.0, UP).any()


def test_frame_coverage_and_summary() -> None:
    alpha = np.ones((4, 4), dtype=np.float32)
    alpha[0] = 0.0  # hàng trống
    alpha[1] = 0.7  # hàng mỏng
    ground = np.zeros((4, 4), dtype=bool)
    ground[:2] = True
    row = coverage.frame_coverage(alpha, ground)
    assert row["image_hole_frac"] == pytest.approx(0.25)
    assert row["ground_hole_frac"] == pytest.approx(0.5)
    assert row["ground_thin_frac"] == pytest.approx(1.0)
    assert set(coverage.frame_coverage(alpha, None)) == {"image_hole_frac"}

    summary = coverage.summarize(
        [row, coverage.frame_coverage(np.ones((4, 4)), ground)], True, False
    )
    assert summary.frames == 2
    assert summary.ground_hole_frac == pytest.approx(0.25)
    assert summary.ground_range_m == coverage.GROUND_RANGE_M
    no_ground = coverage.summarize([coverage.frame_coverage(alpha, None)], False, True)
    assert no_ground.ground_hole_frac is None and no_ground.ground_range_m is None
    assert no_ground.assumed_road_height is True
    assert math.isclose(no_ground.image_hole_frac, 0.25)
