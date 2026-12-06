"""Kiểm tra nhánh Hybrid "Instant NuRec + NuRec": lệnh NuRec, đọc metrics, gom clip, tìm run."""

import os
from pathlib import Path

import pytest

from drive2sim.external.nurec import full
from drive2sim.stages.eval.nurec_full import make_summary, read_metrics
from drive2sim.stages.train.nurec_full import find_run_dir, link_clip


def _after(command: list[str], marker: str) -> list[str]:
    return command[command.index(marker) + 1 :]


def test_train_command_seeds_background_from_instant_nurec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(full.NUREC_FULL_DIR_ENV, str(tmp_path / "nurec"))
    manifest, ply = tmp_path / "data" / "clip.json", tmp_path / "init" / "scene_nurec.ply"
    command = full.train_command(
        manifest, tmp_path / "out", ["cam_a", "cam_b"], ["lidar_velodyne"], ply, 2, ["cam_a"]
    )
    assert command[:2] == ["env", f"NUREC_SRC={tmp_path / 'nurec'}"]
    mounts = command[2].removeprefix("NUREC_MOUNTS=").split(":")
    assert {str(manifest.parent), str(tmp_path / "out"), str(ply.parent)} <= set(mounts)
    args = _after(command, "--")
    assert f"--config-name={full.TRAIN_CONFIG}" in args
    assert "dataset.camera_ids=[cam_a,cam_b]" in args  # không dấu cách, như tài liệu NVIDIA
    assert f"+model.layers.background.initialization.path={ply}" in args
    assert "trainer.max_epochs=2" in args and "dataset.val_camera_ids=[cam_a]" in args


def test_render_and_aux_commands_use_documented_flags(tmp_path: Path) -> None:
    render = full.render_command(tmp_path / "a" / "last.usdz", tmp_path / "r", ["c1"], 2, 0.5)
    assert _after(render, "--")[0] == "render"
    assert "--replicate-training-views" in render and "--export-video" in render
    assert render[render.index("--camera-id") + 1] == "c1"
    aux = full.aux_command(tmp_path / "d" / "clip.json", tmp_path / "d", ["c1", "c2"])
    assert "ncore-aux-data" in aux and "--camera-id=c2" in aux


def test_read_metrics_flattens_nested_yaml() -> None:
    text = "test:\n  psnr: 24.5\n  ssim: 0.8\nrender_time_ms: 12\nname: run\n"
    assert read_metrics(text) == {"test/psnr": 24.5, "test/ssim": 0.8, "render_time_ms": 12.0}
    assert read_metrics("test/psnr: 21.0\n") == {"test/psnr": 21.0}


def test_summary_only_when_all_three_metrics_exist() -> None:
    assert make_summary({"test/psnr": 24.0}, "every8", {}) is None  # không bịa SSIM, LPIPS
    summary = make_summary(
        {"test/psnr": 24.0, "test/ssim": 0.8, "test/lpips": 0.3}, "every8", {"train_time_s": 9.0}
    )
    assert summary is not None and summary.protocol.version == "nurec-val"
    assert summary.overall.psnr == 24.0 and summary.train_time_s == 9.0


def test_link_clip_and_find_run_dir(tmp_path: Path) -> None:
    clip = tmp_path / "clip"
    clip.mkdir()
    for name in ("seq.json", "seq.zarr.itar", "other.txt"):
        (clip / name).write_text("x")
    manifest = link_clip(clip, tmp_path / "data", "seq.json")
    assert manifest.is_symlink() and (tmp_path / "data" / "seq.zarr.itar").is_symlink()
    assert not (tmp_path / "data" / "other.txt").exists()
    outputs = tmp_path / "outputs"
    assert find_run_dir(outputs) is None
    for name, mtime in (("old", 1), ("new", 2)):
        usdz = outputs / name / "artifacts" / "last.usdz"
        usdz.parent.mkdir(parents=True)
        usdz.write_text("x")
        os.utime(outputs / name, (mtime, mtime))
    assert find_run_dir(outputs) == outputs / "new"
