"""Kiểm tra ``drive2sim/sim/renderer.py``: ``nearest_frame``, ``scene_timeline``, ``mid_pose``."""

import math
from pathlib import Path

import pytest

from drive2sim.sim.renderer import (
    SYNTHETIC_STEP_US,
    RendererUnavailableError,
    mid_pose,
    nearest_frame,
    require_l2,
    scene_timeline,
)


def test_nearest_frame_middle_and_clamping() -> None:
    timeline = [100, 200, 350, 500]
    # Khớp chính xác
    assert nearest_frame(timeline, 100) == 0
    assert nearest_frame(timeline, 350) == 2
    # Ngoài hai đầu
    assert nearest_frame(timeline, 0) == 0
    assert nearest_frame(timeline, 999) == 3
    # Giữa hai khung: nghiêng về khung gần hơn; đúng giữa chọn khung trước
    assert nearest_frame(timeline, 140) == 0
    assert nearest_frame(timeline, 150) == 0
    assert nearest_frame(timeline, 160) == 1
    assert nearest_frame(timeline, 276) == 2

    with pytest.raises(ValueError):
        nearest_frame([], 100)


def test_scene_timeline_real_missing_and_sliced(tmp_path: Path) -> None:
    # Không có file -> mốc giả 10 Hz nội bộ
    stamps, synthetic = scene_timeline(tmp_path, start=0, num_frames=4)
    assert synthetic is True
    assert stamps == [0, SYNTHETIC_STEP_US, 2 * SYNTHETIC_STEP_US, 3 * SYNTHETIC_STEP_US]

    # Có file -> đọc đúng và cắt đoạn
    (tmp_path / "timestamps.txt").write_text("1000\n2000\n3000\n4000\n5000\n")
    stamps, synthetic = scene_timeline(tmp_path, start=1, num_frames=3)
    assert synthetic is False
    assert stamps == [2000, 3000, 4000]

    # Không đủ khung -> báo lỗi
    with pytest.raises(ValueError, match="không đủ"):
        scene_timeline(tmp_path, start=3, num_frames=4)


def test_require_l2_blocks_l1_and_allows_l2(tmp_path: Path) -> None:
    base = """schema_version: d2s-approach/0.3
approach_id: {aid}
name: Test
version: 0.1.0
codebase: drivestudio
level: {level}
requires:
  camera_models: [opencv_pinhole]
  cuboids: none
  split_strategies: [every_nth_frame]
options: {{}}
stages:
  - {{stage: eval.standard}}
"""
    (tmp_path / "a_l1.yaml").write_text(base.format(aid="a_l1", level="L1"))
    (tmp_path / "a_l2.yaml").write_text(base.format(aid="a_l2", level="L2"))

    with pytest.raises(RendererUnavailableError, match="mới đạt L1"):
        require_l2("a_l1", approaches_dir=tmp_path)
    require_l2("a_l2", approaches_dir=tmp_path)


def test_mid_pose_interpolates_translation_and_rotation() -> None:
    np = pytest.importorskip("numpy")
    a = np.eye(4, dtype=np.float64)
    b = np.eye(4, dtype=np.float64)
    # Quay 90 độ quanh trục y và dịch (2, 4, 6)
    b[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    b[:3, 3] = [2.0, 4.0, 6.0]
    m = mid_pose(a, b)
    assert np.allclose(m[:3, 3], [1.0, 2.0, 3.0], atol=1e-12)
    c45 = math.cos(math.radians(45.0))
    s45 = math.sin(math.radians(45.0))
    expected_r = np.array([[c45, 0.0, s45], [0.0, 1.0, 0.0], [-s45, 0.0, c45]])
    assert np.allclose(m[:3, :3], expected_r, atol=1e-12)
