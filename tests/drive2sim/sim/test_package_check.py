"""Đo khớp ảnh gói với renderer gốc: PSNR, chọn khung, pose camera, gộp theo camera."""

import json
import math
from pathlib import Path
from typing import Optional

import pytest

np = pytest.importorskip("numpy")

from drive2sim.sim import package_check  # noqa: E402
from drive2sim.sim.package_check import (  # noqa: E402
    camera_pose,
    compare,
    format_report,
    pick_frames,
    psnr_u8,
    summarize,
)


def translate(x: float, y: float, z: float) -> list[list[float]]:
    """Ma trận 4×4 tịnh tiến."""
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m.tolist()


class FakeScene:
    """Cảnh giả cùng giao diện ``RendererScene``/``PackageScene``: ghi lại các lần vẽ."""

    def __init__(self, noise: Optional[dict[str, float]] = None) -> None:
        self.cameras = {
            "front": {
                "resolution": [8, 6],
                "K": [[10, 0, 4], [0, 10, 3], [0, 0, 1]],
                "radial": [0, 0, 0, 0],
                "model": "pinhole",
                "T_sensor_rig": translate(1.0, 0.0, 1.5),
            },
            "left": {
                "resolution": [4, 4],
                "K": [[5, 0, 2], [0, 5, 2], [0, 0, 1]],
                "radial": [0, 0, 0, 0],
                "model": "pinhole",
                "T_sensor_rig": translate(0.0, 0.5, 1.5),
            },
        }
        self.trajectories = {
            "rig_trajectories": [
                {
                    "T_rig_worlds": [translate(float(i), 0.0, 0.0) for i in range(5)],
                    "T_rig_world_timestamps_us": [1000 * i for i in range(5)],
                }
            ]
        }
        self.noise = noise or {}
        self.calls: list[tuple] = []

    def intrinsics(self, camera: dict, width: int, height: int) -> tuple:
        """K, hệ số méo, mô hình của camera giả."""
        return np.array(camera["K"], dtype=np.float32), np.zeros(4), camera["model"]

    def render(
        self,
        world_from_camera: "np.ndarray",
        k: "np.ndarray",
        radial: "np.ndarray",
        model: str,
        width: int,
        height: int,
        timestamp_us: Optional[int] = None,
        camera_id: Optional[str] = None,
    ) -> "np.ndarray":
        """Ảnh xám đều; camera có ``noise`` lệch một điểm ảnh."""
        self.calls.append((camera_id, timestamp_us, world_from_camera[:3, 3].tolist()))
        image = np.full((height, width, 3), 100, dtype=np.uint8)
        offset = self.noise.get(camera_id or "", 0.0)
        if offset:
            image[0, 0, 0] = 100 + int(offset)
        return image


def test_psnr_matches_formula_and_identical_is_inf() -> None:
    a = np.zeros((2, 2, 3), dtype=np.uint8)
    assert psnr_u8(a, a) == math.inf
    b = a.copy()
    b[0, 0, 0] = 10  # MSE = 100 / 12
    assert psnr_u8(a, b) == pytest.approx(10 * math.log10(255**2 / (100 / 12)))


def test_psnr_rejects_different_shapes() -> None:
    with pytest.raises(ValueError, match="kích thước"):
        psnr_u8(np.zeros((2, 2, 3), np.uint8), np.zeros((2, 3, 3), np.uint8))


def test_pick_frames_spreads_and_keeps_ends() -> None:
    assert pick_frames(120, 3) == [0, 60, 119]
    assert pick_frames(4, 10) == [0, 1, 2, 3]
    assert pick_frames(5, 1) == [0]
    with pytest.raises(ValueError):
        pick_frames(0, 3)
    with pytest.raises(ValueError):
        pick_frames(5, 0)


def test_camera_pose_puts_sensor_on_rig_at_frame() -> None:
    scene = FakeScene()
    pose, stamp = camera_pose(scene, "front", 3)
    assert stamp == 3000
    assert pose[:3, 3].tolist() == pytest.approx([4.0, 0.0, 1.5])


def test_compare_renders_same_pose_time_and_camera_on_both_scenes() -> None:
    reference, package = FakeScene(), FakeScene(noise={"left": 50})
    rows = compare(reference, package, [0, 4])
    assert len(rows) == 4
    assert reference.calls == package.calls
    assert ("front", 4000, pytest.approx([5.0, 0.0, 1.5])) in reference.calls
    by_camera = {(r["camera"], r["frame"]): r["psnr_db"] for r in rows}
    assert by_camera[("front", 0)] == math.inf
    assert by_camera[("left", 0)] < 40


def test_compare_rejects_unknown_camera() -> None:
    with pytest.raises(ValueError, match="rear"):
        compare(FakeScene(), FakeScene(), [0], ["front", "rear"])


def test_summarize_fails_camera_whose_worst_frame_is_below_threshold() -> None:
    rows = [
        {"camera": "front", "frame": 0, "psnr_db": 45.0, "reference_ms": 20, "package_ms": 5},
        {"camera": "front", "frame": 9, "psnr_db": 36.0, "reference_ms": 20, "package_ms": 5},
        {"camera": "left", "frame": 0, "psnr_db": math.inf, "reference_ms": 30, "package_ms": 6},
    ]
    report = summarize(rows, 37.0)
    assert report["passed"] is False
    assert report["min_psnr_db"] == 36.0
    assert report["cameras"]["front"]["passed"] is False
    assert report["cameras"]["front"]["mean_psnr_db"] == pytest.approx(40.5)
    assert report["cameras"]["left"]["passed"] is True
    assert report["frames"] == [0, 9]
    text = format_report(report)
    assert "KHÔNG ĐẠT" in text and "DƯỚI NGƯỠNG" in text


def test_summarize_passes_when_every_camera_clears_threshold() -> None:
    rows = compare(FakeScene(), FakeScene(), [0, 2, 4])
    report = summarize(rows, 37.0)
    assert report["passed"] is True
    assert format_report(report).splitlines()[-1].startswith("ĐẠT")


def test_report_json_has_no_infinite_numbers() -> None:
    report = summarize(compare(FakeScene(), FakeScene(), [0]), 37.0)
    text = json.dumps(package_check._json_safe(report), allow_nan=False)
    assert json.loads(text)["min_psnr_db"] == "inf"


def test_main_exit_code_follows_verdict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from drive2sim.sim import carla_drivestudio, carla_package
    from drive2sim.sim import package_scene as package_scene_module

    noisy = {"value": {}}

    def fake_usdz(package: Path, out: Path, scene_id: str, **kwargs: object) -> dict:
        out.write_bytes(b"")
        return {}

    monkeypatch.setattr(carla_package, "write_package_usdz", fake_usdz)
    monkeypatch.setattr(
        package_scene_module, "PackageScene", lambda usdz, pkg, device: FakeScene(noisy["value"])
    )
    monkeypatch.setattr(carla_drivestudio, "load_run", lambda run, workdir: object())
    monkeypatch.setattr(carla_drivestudio, "RendererScene", lambda usdz, renderer: FakeScene())
    args = ["--run", str(tmp_path / "run"), "--workdir", str(tmp_path), "--frames", "2"]
    out = tmp_path / "report.json"
    assert package_check.main([*args, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["passed"] is True
    noisy["value"] = {"front": 120}
    assert package_check.main(args) == 1
