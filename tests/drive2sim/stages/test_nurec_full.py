"""Kiểm tra nhánh Hybrid "Instant NuRec + NuRec": lệnh NuRec, đọc metrics, gom clip, tìm run."""

import os
import subprocess
import sys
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


def test_read_metrics_unwraps_release_26_10_aggregates() -> None:
    # Dạng metrics.yaml thật của NuRec release/26.10 (run 3ed6, KITTI-360 0002, 08/12/2026).
    text = (
        "aggregated_metrics:\n"
        "  test/psnr:\n    aggregation_method: mean\n    value: 16.5\n"
        "  test/psnr_max:\n    aggregation_method: max\n    value: 23.9\n"
        "  test/ssim:\n    aggregation_method: mean\n    value: 0.63\n"
        "  test/lpips:\n    aggregation_method: mean\n    value: 0.57\n"
        "schema_version: 5\n"
    )
    metrics = read_metrics(text)
    assert metrics["test/psnr"] == 16.5 and metrics["test/psnr_max"] == 23.9
    summary = make_summary(metrics, "every8", {})
    assert summary is not None and summary.overall.lpips == 0.57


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


def test_holdout_matches_every_nth_split() -> None:
    # Clip 100 khung, split every_nth_frame:8 lấy khung 3, 11, 19, ...
    assert full.holdout(range(3, 100, 8), 100) == (3, 8)
    with pytest.raises(full.HoldoutError, match="cách đều"):
        full.holdout([3, 11, 20], 100)
    with pytest.raises(full.HoldoutError, match="cách đều"):
        full.holdout(range(3, 60, 8), 100)  # thiếu khung test ở cuối clip
    with pytest.raises(full.HoldoutError, match="ít nhất 2"):
        full.holdout([5], 100)


def test_train_command_keeps_test_frames_out_of_training(tmp_path: Path) -> None:
    extra = [*full.holdout_overrides(3, 8), *full.metric_overrides()]
    command = full.train_command(
        tmp_path / "c.json", tmp_path / "o", ["c1"], [], tmp_path / "p.ply", 1, extra=extra
    )
    sampler = "++dataset.samplers.batch_sampler"
    for key in (
        f"{sampler}.camera_frame_sampler.name=holdout",
        f"{sampler}.camera_sensor_sampler.name=uniform",  # coverage đòi cả hai nửa là coverage
        f"{sampler}.camera_frame_sampler.exclude_frames_start=3",
        f"{sampler}.camera_frame_sampler.exclude_every_n_frames=8",
        "++dataset.val_camera_frame_start=3",
        "++dataset.val_camera_frame_step=8",
        "++system.test.metrics.lpips.enabled=true",
    ):
        assert key in command, key
    assert "++system.test.metrics.ssim.enabled=true" in full.val_command(tmp_path, tmp_path / "v")


def test_export_stage_for_nurec_full_runs() -> None:
    from drive2sim.engine.run import export_stage_for

    full_run = ["prep.ncore", "train.nurec", "train.nurec_full", "eval.nurec_full"]
    assert export_stage_for("render.nurec_video", full_run) == "render.nurec_full_video"
    for stage_id in ("export.ply_world", "export.preview", "render.carla"):
        with pytest.raises(ValueError, match="USDZ"):
            export_stage_for(stage_id, full_run)
    instant = ["prep.ncore", "train.nurec", "train.nurec_refine", "export.nurec_ply"]
    assert export_stage_for("export.ply_world", instant) == "export.nurec_ply"
    assert export_stage_for("render.nurec_video", instant) == "render.nurec_video"
    assert export_stage_for("export.ply_world", ["train.drivestudio"]) == "export.ply_world"


def test_refine_carries_sky_file_forward(tmp_path: Path) -> None:
    from drive2sim.stages.train.nurec_refine import copy_sky

    raw = tmp_path / "train.nurec" / "nurec" / "run1"
    raw.mkdir(parents=True)
    (raw / "seq.part00.sky.npz").write_bytes(b"sky")
    out = tmp_path / "train.nurec_refine"
    out.mkdir()
    assert copy_sky(tmp_path / "train.nurec", out) == [out / "seq.part00.sky.npz"]
    assert (out / "seq.part00.sky.npz").read_bytes() == b"sky"


@pytest.mark.parametrize(
    "stages",
    [["train.nurec", "train.nurec_refine"], ["train.nurec", "train.nurec_full"]],
)
def test_nurec_runs_have_no_gpu_frame_server(tmp_path: Path, stages: list[str]) -> None:
    from drive2sim.engine.render_check import gpu_render_supported

    for stage in stages:
        (tmp_path / "d2s" / "stages" / stage).mkdir(parents=True)
    assert not gpu_render_supported(tmp_path)
    (tmp_path / "d2s" / "stages" / "train.drivestudio").mkdir()
    assert gpu_render_supported(tmp_path)


def test_docker_problem_explains_missing_docker_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(full.shutil, "which", lambda name: "/usr/bin/docker")
    denied = subprocess.CompletedProcess(
        [], 1, "", "permission denied while trying to connect to the docker API"
    )
    monkeypatch.setattr(full.subprocess, "run", lambda *args, **kwargs: denied)
    assert "nhóm docker" in full.docker_problem()
    ok = subprocess.CompletedProcess([], 0, "29.3.0\n", "")
    monkeypatch.setattr(full.subprocess, "run", lambda *args, **kwargs: ok)
    assert full.docker_problem() is None


def test_install_full_nurec_refused_without_docker_or_apptainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drive2sim.engine import env_install

    monkeypatch.setattr(env_install.sys, "platform", "linux")
    monkeypatch.setattr(full, "docker_problem", lambda: "chưa thuộc nhóm docker")
    monkeypatch.setattr(full, "apptainer_problem", lambda: "nhân Linux tắt user namespace")
    flow = env_install.InstallFlow(tmp_path, gpus=lambda: [("RTX", 49140, "580")])
    with pytest.raises(ValueError, match="nhóm docker.*user namespace"):
        flow.preflight("nurec_full")


@pytest.fixture
def lidar_export_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Dựng clip KITTI-360 giả; không gọi Docker hay huấn luyện thật."""
    import json
    from types import SimpleNamespace

    from drive2sim.stages.train import nurec_full

    clip = tmp_path / "clip"
    model = tmp_path / "instant"
    out = tmp_path / "output"
    for directory in (clip, model, out):
        directory.mkdir()
    (clip / "clip.json").write_text(
        json.dumps(
            {
                "clip": "seq.json",
                "frame_ids": list(range(16)),
                "scene_frame_ids": list(range(16)),
                "scene_frames": [0, 15],
                "sensors": {"image_00": "camera_front"},
                "lidar": True,
            }
        )
    )
    (clip / "seq.json").write_text("{}")
    (model / "scene_nurec.ply").write_bytes(b"PLY init")
    ctx = SimpleNamespace(
        output_dir=out,
        scene=SimpleNamespace(
            manifest=SimpleNamespace(source=SimpleNamespace(dataset="kitti360"))
        ),
        split=SimpleNamespace(
            cameras=["image_00"], test_only_cameras=[], test=[(0, "image_00"), (8, "image_00")]
        ),
        progress=lambda *args: None,
        should_stop=lambda: False,
    )
    commands = []

    def fake_run(command: list[str], *args: object, **kwargs: object) -> None:
        commands.append(command)
        if "mode=train" in command:
            artifact = out / "outputs" / "run" / "artifacts" / "last.usdz"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(b"fake output")

    monkeypatch.setattr(full, "environment_problems", lambda: [])
    monkeypatch.setattr(nurec_full, "run_logged", fake_run)
    monkeypatch.setattr(full, "container_runtime", lambda: "apptainer")
    return ctx, {"clip": clip, "model": model}, commands


def test_kitti_returns_only_fails_before_aux_and_training(lidar_export_case: tuple) -> None:
    from drive2sim.stages.train.nurec_full import NurecFullParams, TrainNurecFullStage

    ctx, inputs, commands = lidar_export_case
    with pytest.raises(RuntimeError, match="export_lidar_firing_patterns=false"):
        TrainNurecFullStage().run(ctx, inputs, NurecFullParams())
    assert commands == []


def test_camera_export_keeps_lidar_training_and_records_capability(
    lidar_export_case: tuple,
) -> None:
    import json

    from drive2sim.stages.train.nurec_full import NurecFullParams, TrainNurecFullStage

    ctx, inputs, commands = lidar_export_case
    TrainNurecFullStage().run(ctx, inputs, NurecFullParams(export_lidar_firing_patterns=False))
    training = next(command for command in commands if "mode=train" in command)
    assert "dataset.lidar_ids=[lidar_velodyne]" in training
    assert "++checkpoint.artifact.firing_patterns.enabled=false" in training
    stats = json.loads((ctx.output_dir / "train_stats.json").read_text())
    assert stats["export_lidar_firing_patterns"] is False
    assert stats["lidars"] == ["lidar_velodyne"]


def test_no_lidar_training_does_not_require_firing_pattern(lidar_export_case: tuple) -> None:
    from drive2sim.stages.train.nurec_full import NurecFullParams, TrainNurecFullStage

    ctx, inputs, commands = lidar_export_case
    TrainNurecFullStage().run(ctx, inputs, NurecFullParams(use_lidar=False))
    training = next(command for command in commands if "mode=train" in command)
    assert "dataset.lidar_ids=[]" in training
    assert "++checkpoint.artifact.firing_patterns.enabled=false" not in training


def test_install_full_nurec_falls_back_to_apptainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drive2sim.engine import env_install

    monkeypatch.setenv(full.NUREC_FULL_DIR_ENV, str(tmp_path / "nurec"))
    monkeypatch.setattr(env_install.sys, "platform", "linux")
    monkeypatch.setattr(full, "docker_problem", lambda: "chưa thuộc nhóm docker")
    monkeypatch.setattr(full, "apptainer_problem", lambda: None)
    flow = env_install.InstallFlow(tmp_path, gpus=lambda: [("RTX", 49140, "580")])
    free = {"bytes": 100 * 1024**3}
    usage = env_install.shutil.disk_usage

    def fake_usage(path: object) -> object:
        return usage(path)._replace(free=free["bytes"])

    monkeypatch.setattr(env_install.shutil, "disk_usage", fake_usage)
    assert flow.preflight("nurec_full").name == "install_nurec_full.sh"
    free["bytes"] = 10 * 1024**3
    with pytest.raises(ValueError, match="40 GB"):
        flow.preflight("nurec_full")


def _fake_apptainer_install(root: Path) -> Path:
    """Dựng bản cài giả: mã nguồn NuRec, apptainer không cần root, nurec_dev.sif."""
    (root / "nurec" / "deps" / "docker").mkdir(parents=True)
    binary = root / "nurec-apptainer" / "apptainer" / "bin" / "apptainer"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    (root / "nurec-apptainer" / full.SIF_NAME).write_text("sif")
    return binary


def test_container_runtime_prefers_docker_then_apptainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(full.NUREC_FULL_DIR_ENV, str(tmp_path / "nurec"))
    monkeypatch.setattr(full.shutil, "which", lambda name: None)
    monkeypatch.setattr(full, "docker_problem", lambda: "chưa thuộc nhóm docker")
    assert full.container_runtime() is None
    problems = full.environment_problems()
    assert any("nhóm docker" in p for p in problems)
    assert any(full.SIF_NAME in p and "Apptainer" in p for p in problems)
    binary = _fake_apptainer_install(tmp_path)
    assert full.apptainer_dir() == tmp_path / "nurec-apptainer"
    assert full.apptainer_binary() == binary
    assert full.container_runtime() == "apptainer"
    assert full.environment_problems() == []
    monkeypatch.setattr(full, "docker_problem", lambda: None)
    monkeypatch.setattr(full, "_docker_image_exists", lambda: True)
    assert full.container_runtime() == "docker"


def test_dev_command_passes_runtime_and_clip_link_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(full.NUREC_FULL_DIR_ENV, str(tmp_path / "nurec"))
    monkeypatch.setattr(full, "container_runtime", lambda: "apptainer")
    cache = tmp_path / "cache" / "prep.ncore"
    cache.mkdir(parents=True)
    (cache / "seq.json").write_text("x")
    (cache / "seq.zarr.itar").write_text("x")
    manifest = link_clip(cache, tmp_path / "stage" / "data", "seq.json")
    command = full.aux_command(manifest, manifest.parent, ["c1"])
    env = dict(item.split("=", 1) for item in command[1 : command.index("bash")])
    assert env["NUREC_RUNTIME"] == "apptainer"
    assert env["NUREC_SIF"] == str(tmp_path / "nurec-apptainer" / full.SIF_NAME)
    assert env["NUREC_NVENC"] == str(tmp_path / "nurec-apptainer" / full.NVENC_DIR)
    # Liên kết trong data/ trỏ vào cache: container phải thấy cả thư mục cache.
    assert str(cache.resolve()) in env["NUREC_MOUNTS"].split(":")


def test_model_free_lidar_uses_unstructured_preset(tmp_path: Path) -> None:
    extra = full.model_free_lidar_overrides((-24.8, 2.0))
    assert extra == [
        "++dataset.lidar_unstructured_fov_vert_deg=[-24.8,2.0]",
        "++checkpoint.artifact.firing_patterns.enabled=false",
    ]
    command = full.train_command(
        tmp_path / "c.json",
        tmp_path / "o",
        ["c1"],
        ["lidar_velodyne"],
        tmp_path / "p.ply",
        1,
        extra=extra,
        config=full.TRAIN_CONFIG_MODEL_FREE_LIDAR,
    )
    assert f"--config-name={full.TRAIN_CONFIG_MODEL_FREE_LIDAR}" in command
    assert extra[0] in command and extra[1] in command


@pytest.mark.skipif(sys.platform == "win32", reason="cần bash của Linux")
def test_nurec_dev_script_runs_apptainer_with_writable_ccache(tmp_path: Path) -> None:
    fake = tmp_path / "apptainer"
    fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$(dirname "$0")/args.txt"\n')
    fake.chmod(0o755)
    nvenc = tmp_path / "nvenc"
    nvenc.mkdir()
    base = tmp_path / "bazel"
    env = {
        **os.environ,
        "NUREC_SRC": str(tmp_path / "src"),
        "NUREC_MOUNTS": str(tmp_path / "data"),
        "NUREC_RUNTIME": "apptainer",
        "NUREC_SIF": str(tmp_path / "nurec_dev.sif"),
        "NUREC_APPTAINER": str(fake),
        "NUREC_NVENC": str(nvenc),
        "NUREC_OUTPUT_BASE": str(base),
    }
    env.pop("CCACHE_DIR", None)
    subprocess.run(
        ["bash", str(full.DEV_SCRIPT), "bazelisk", "build", "//:run"], env=env, check=True
    )
    args = (tmp_path / "args.txt").read_text().splitlines()
    assert args[:2] == ["exec", "--nv"]
    assert str(tmp_path / "data") in args and str(nvenc) in args
    assert (tmp_path / "data").is_dir()  # Apptainer không gắn được thư mục chưa có
    assert args[args.index("bazelisk") + 3] == "--max_idle_secs=10"
    assert args[-2:] == ["build", "//:run"]
    rc = (base / "nurec.bazelrc").read_text()
    assert f'--sandbox_writable_path="{base / "ccache"}"' in rc
