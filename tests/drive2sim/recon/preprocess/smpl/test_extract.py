"""Kiểm tra phần drive2sim sửa trong ``drive2sim/recon/preprocess/smpl/extract.py``.

- Ngưỡng người nhỏ của PHALP giữ được người đi bộ cỡ đo được trên Waymo và KITTI-360 (với ngưỡng
  mặc định 50x100 của PHALP, ``prep.smpl`` ra ``smpl.pkl`` rỗng trên cả hai cảnh).
- File kết quả PHALP đọc theo chỉ số camera, không theo thứ tự trong danh sách camera.

Cần gói ``phalp`` và ``hmr2`` (môi trường GPU, ``make test-gpu``); ở ``.venv`` nhẹ thì bỏ qua.
"""

import os

import pytest

pytest.importorskip("torch")
pytest.importorskip("phalp")
pytest.importorskip("hmr2")

from hydra.core.global_hydra import GlobalHydra  # noqa: E402

from drive2sim.recon.preprocess.smpl import extract  # noqa: E402

# Kích thước (rộng, cao) pixel trung vị của detection người ViTDet trên hai cảnh đã lỗi.
MEASURED_PEDESTRIANS = [(24, 67), (40, 96), (35, 75), (32, 69)]


def _passes_phalp_size_filter(width: float, height: float, small_w: int, small_h: int) -> bool:
    # Cùng điều kiện với PHALP.get_human_features (phalp/trackers/PHALP.py).
    return not (width < small_w or height < small_h)


def test_phalp_config_keeps_measured_pedestrians() -> None:
    GlobalHydra.instance().clear()
    cfg = extract.initialize_config()
    GlobalHydra.instance().clear()
    # Ngưỡng mặc định của PHALP loại mọi người đi bộ đo được: đây là lỗi smpl.pkl rỗng.
    assert not any(
        _passes_phalp_size_filter(w, h, cfg.phalp.small_w, cfg.phalp.small_h)
        for w, h in MEASURED_PEDESTRIANS
    )
    assert all(
        _passes_phalp_size_filter(w, h, extract.PHALP_SMALL_W, extract.PHALP_SMALL_H)
        for w, h in MEASURED_PEDESTRIANS
    )


def test_results_file_uses_camera_id_not_list_position() -> None:
    path = extract.phalp_results_file("/out", 4)
    assert path == os.path.join("/out", "results", "demo_4.pkl")
