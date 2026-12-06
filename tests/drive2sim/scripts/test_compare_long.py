"""Kiểm tra ``drive2sim/scripts/compare_long.py`` trên ảnh tổng hợp.

- PSNR, SSIM có mặt nạ: ảnh giống nhau cho PSNR vô hạn và SSIM 1; lỗi ngoài mặt nạ không tính.
- Ba mức mặt nạ: cả ảnh, bỏ trời và thân xe, vùng box; thiếu mặt nạ thì mức đó là ``None``.
- Độ phủ (alpha > 0,9), nhóm theo ô 100 m, tập con theo đoạn khung.
"""

import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from drive2sim.scripts import compare_long  # noqa: E402


def _pair(shift: int = 0, shape: tuple = (24, 32)) -> tuple:
    rng = np.random.default_rng(1)
    gt = rng.integers(0, 255, (*shape, 3), dtype=np.uint8)
    render = gt.copy()
    if shift:
        render[:, :8] = np.clip(render[:, :8].astype(int) + shift, 0, 255)
    return render, gt


def test_identical_images_have_infinite_psnr_and_unit_ssim() -> None:
    render, gt = _pair()
    mask = np.ones(gt.shape[:2], bool)
    assert math.isinf(compare_long.psnr(render, gt, mask))
    assert compare_long.ssim(render, gt, mask) == pytest.approx(1.0)


def test_error_outside_the_mask_is_ignored() -> None:
    render, gt = _pair(shift=40)  # lỗi chỉ ở 8 cột đầu
    outside = np.ones(gt.shape[:2], bool)
    outside[:, :8] = False
    assert math.isinf(compare_long.psnr(render, gt, outside))
    assert compare_long.psnr(render, gt, np.ones(gt.shape[:2], bool)) < 40
    assert math.isnan(compare_long.psnr(render, gt, np.zeros(gt.shape[:2], bool)))


def test_levels_combine_sky_body_and_box_masks() -> None:
    shape = (4, 4)
    sky = np.zeros(shape, bool)
    sky[0] = True
    body = np.zeros(shape, bool)
    body[3] = True
    box = np.zeros(shape, bool)
    box[1:3, 1:3] = True
    levels = compare_long.level_masks(shape, sky=sky, body=body, box=box)
    assert levels["full"].all()
    assert levels["non_sky_body"].sum() == 8  # bỏ hàng 0 và hàng 3
    assert levels["box"].sum() == 4
    none = compare_long.level_masks(shape, sky=None, body=None, box=None)
    assert none["non_sky_body"] is None and none["box"] is None and none["full"].all()


def test_coverage_is_the_fraction_of_alpha_above_0_9() -> None:
    alpha = np.array([[1.0, 0.95], [0.5, 0.0]])
    assert compare_long.coverage(alpha) == pytest.approx(0.5)


def test_distance_bins_group_frames_by_travelled_metres() -> None:
    positions = {i: [float(i) * 10, 0.0, 0.0] for i in range(40)}  # 10 m mỗi khung
    bins = compare_long.distance_bins(positions, [0, 5, 9, 10, 25], bin_m=100)
    assert bins == {0: 0, 5: 0, 9: 0, 10: 1, 25: 2}


def test_subsets_filter_by_frame_range() -> None:
    rows = [{"frame": f, "psnr": float(f)} for f in (0, 100, 319, 320, 463)]
    got = compare_long.subset_rows(rows, {"0-319": (0, 319), "0-463": (0, 463)})
    assert [r["frame"] for r in got["0-319"]] == [0, 100, 319]
    assert len(got["0-463"]) == 5
    assert compare_long.mean_metric(got["0-319"], "psnr") == pytest.approx(419 / 3)


def test_lpips_is_none_when_the_package_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def refuse(name: str, *args: object, **kwargs: object) -> object:
        if name == "lpips":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    render, gt = _pair()
    assert compare_long.lpips_score(render, gt) is None


def test_evaluate_model_reads_render_alpha_and_gt_dirs(tmp_path: Path) -> None:
    # Đủ lớn cho AlexNet của LPIPS khi gói lpips có mặt (ảnh 24x32 làm lớp pooling báo lỗi).
    render, gt = _pair(shift=30, shape=(96, 128))
    big_gt = cv2.resize(gt, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    for sub in ("model/render", "model/alpha", "gt"):
        (tmp_path / sub).mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "gt" / "008_0.png"), big_gt)
    cv2.imwrite(str(tmp_path / "model/render" / "008_0.png"), render)
    cv2.imwrite(
        str(tmp_path / "model/alpha" / "008_0.png"), np.full(render.shape[:2], 255, np.uint8)
    )
    rows = compare_long.evaluate_model(
        tmp_path / "model", tmp_path / "gt", [(8, "008_0", "image_00"), (16, "016_0", "image_00")]
    )
    assert len(rows) == 1  # khung 16 không có ảnh render
    assert rows[0]["coverage"] == 1.0
    assert rows[0]["psnr_full"] < 60 and rows[0]["psnr_non_sky_body"] is None
    summary = compare_long.summarize(
        rows, {8: [0, 0, 0], 16: [5, 0, 0]}, {"0-9": (0, 9)}, ["image_01"]
    )
    assert summary["subsets"]["0-9"]["images"] == 1 and summary["r2"]["images"] == 0
