"""Kiểm tra lệch calibration có kiểm soát (``recon/data/calib_perturb.py``, ARCHITECTURE mục 2.17).

- phép lệch đúng góc, đúng độ dời, cố định theo seed và camera, khác nhau giữa các camera;
- chỉ camera được chọn bị lệch, mọi khung như nhau (``c2w · Δ``), cả pose đầu khung nếu có;
- không đặt tham số thì không đổi gì; camera không nạp, giá trị âm thì lỗi.
"""

import math
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from drive2sim.recon.data.calib_perturb import apply_calib_perturb, perturbation  # noqa: E402


def angle_deg(delta: np.ndarray) -> float:
    cos = (np.trace(delta[:3, :3]) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def test_perturbation_magnitude_and_determinism() -> None:
    delta = perturbation(2.0, 0.05, seed=3, camera_index=1)
    assert angle_deg(delta) == pytest.approx(2.0, abs=1e-9)
    assert np.linalg.norm(delta[:3, 3]) == pytest.approx(0.05, abs=1e-12)
    assert np.allclose(delta[:3, :3] @ delta[:3, :3].T, np.eye(3))
    assert np.array_equal(delta, perturbation(2.0, 0.05, seed=3, camera_index=1))
    assert not np.allclose(delta, perturbation(2.0, 0.05, seed=3, camera_index=2))
    assert not np.allclose(delta, perturbation(2.0, 0.05, seed=4, camera_index=1))
    assert np.allclose(perturbation(0.0, 0.0, seed=0, camera_index=0), np.eye(4))


def pixel_source(start: bool = False) -> SimpleNamespace:
    poses = torch.eye(4).repeat(5, 1, 1)
    poses[:, 0, 3] = torch.arange(5, dtype=torch.float32)  # xe đi tới 1 m mỗi khung
    cameras = {}
    for index in (0, 2):
        data = SimpleNamespace(cam_to_worlds=poses.clone())
        if start:
            data.cam_to_worlds_start = poses.clone()
        cameras[index] = data
    return SimpleNamespace(camera_data=cameras)


def test_only_chosen_cameras_change_by_a_fixed_delta() -> None:
    source = pixel_source(start=True)
    before = source.camera_data[2].cam_to_worlds.clone()
    applied = apply_calib_perturb(
        source, {"calib_rot_deg": 1.0, "calib_trans_m": 0.1, "calib_cameras": [2], "calib_seed": 7}
    )
    assert [a["camera"] for a in applied] == [2]
    delta = torch.tensor(perturbation(1.0, 0.1, 7, 2), dtype=torch.float32)
    assert torch.allclose(source.camera_data[2].cam_to_worlds, before @ delta, atol=1e-6)
    assert torch.allclose(source.camera_data[2].cam_to_worlds_start, before @ delta, atol=1e-6)
    assert torch.equal(source.camera_data[0].cam_to_worlds, before)  # camera 0 không bị chọn
    # mọi khung cùng một phép lệch: hiệu giữa hai khung liền nhau giữ nguyên
    moved = source.camera_data[2].cam_to_worlds[:, :3, 3]
    assert torch.allclose(
        moved[1:] - moved[:-1], before[1:, :3, 3] - before[:-1, :3, 3], atol=1e-6
    )


def test_all_cameras_by_default_and_noop_without_params() -> None:
    source = pixel_source()
    assert apply_calib_perturb(source, {}) == []
    assert apply_calib_perturb(source, {"calib_rot_deg": 0, "calib_trans_m": 0}) == []
    assert torch.equal(
        source.camera_data[0].cam_to_worlds, pixel_source().camera_data[0].cam_to_worlds
    )
    applied = apply_calib_perturb(source, {"calib_rot_deg": 0.5})
    assert sorted(a["camera"] for a in applied) == [0, 2]


def test_bad_values_are_rejected() -> None:
    with pytest.raises(ValueError, match="không nạp"):
        apply_calib_perturb(pixel_source(), {"calib_rot_deg": 1.0, "calib_cameras": [5]})
    with pytest.raises(ValueError, match=">= 0"):
        apply_calib_perturb(pixel_source(), {"calib_trans_m": -0.1})
