"""Kiểm tra vòng Fixer của ``train.nurec_refine`` và cách gọi ``drive2sim.external.fixer``."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from drive2sim.engine.approaches import load_approach
from drive2sim.external import fixer
from drive2sim.stages.train import nurec_refine


def test_fixer_is_off_by_default_and_exposed_in_the_approach() -> None:
    assert nurec_refine.RefineParams().fixer is False
    approach = load_approach("nurec")
    assert approach.options["fixer"].default is False
    refine = next(s for s in approach.stages if s.stage == "train.nurec_refine")
    assert refine.params["fixer"] == "${options.fixer}"


def test_missing_install_says_how_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("D2S_FIXER_HOME", str(tmp_path / "fixer"))
    with pytest.raises(RuntimeError, match="envs/install_fixer.sh"):
        fixer.fixer_command(tmp_path / "in", tmp_path / "out")


def test_fixer_command_uses_the_venv_and_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "fixer"
    (home / "venv" / "bin").mkdir(parents=True)
    (home / "venv" / "bin" / "python").write_text("")
    weights = home / "src" / "models" / "pretrained" / "pretrained_fixer.pkl"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"x")
    monkeypatch.setenv("D2S_FIXER_HOME", str(home))
    command = fixer.fixer_command(tmp_path / "in", tmp_path / "out", timestep=200)
    assert command[0] == str(home / "venv" / "bin" / "python")
    assert command[2] == str(fixer.RUNNER)
    assert command[command.index("--home") + 1] == str(home)
    assert command[command.index("--timestep") + 1] == "200"


def test_fixer_refine_command_is_single_gpu_with_extra_views(tmp_path: Path) -> None:
    params = nurec_refine.RefineParams(gpus=0, fixer=True, fixer_iters=500, fixer_weight=0.3)
    command = nurec_refine.refine_command(
        params, tmp_path / "a.ply", tmp_path / "v.npz", tmp_path / "o", tmp_path / "x.npz"
    )
    assert command[command.index("--gpus") + 1] == "1"
    assert command[command.index("--iters") + 1] == "500"
    assert command[command.index("--extra-views") + 1] == str(tmp_path / "x.npz")
    assert command[command.index("--extra-weight") + 1] == "0.3"
    base = nurec_refine.refine_command(params, tmp_path / "a.ply", tmp_path / "v.npz", tmp_path)
    assert "--extra-views" not in base and base[base.index("--gpus") + 1] == "0"


def test_fixer_round_renders_fixes_packs_and_refines_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, model, out = tmp_path / "clip", tmp_path / "model", tmp_path / "out"
    for directory in (source, model, out):
        directory.mkdir()
    (model / "scene_nurec.ply").write_bytes(b"ply")
    (source / "clip.json").write_text(
        json.dumps(
            {
                "clip": "sequence.json",
                "frame_ids": [10, 11],
                "scene_frame_ids": [10, 11],
                "scene_frames": [0, 1],
                "sensors": {"image_00": "front"},
            }
        )
    )
    steps: list[str] = []
    refine_runs = iter([1.0, 2.0])

    def fake_run(command: list[str], *args: object, **kwargs: object) -> None:
        text = " ".join(command)
        if "ncore_eval_export.py" in text:
            steps.append("export")
        elif "ncore_pseudo_views.py" in text and " render " in text:
            steps.append("render")
            render = Path(command[command.index("--out-dir") + 1])
            render.mkdir(parents=True)
            (render / "pseudo.json").write_text(
                json.dumps({"views": 4, "frames": [0], "shifts_m": [-1.5, 1.5]})
            )
        elif "FIXER" in text:
            steps.append("fix")
        elif " pack " in text:
            steps.append("pack")
            Path(command[command.index("--out") + 1]).write_bytes(b"npz")
        elif "ncore_refine.py" in text:
            steps.append("refine+extra" if "--extra-views" in command else "refine")
            seconds = next(refine_runs)
            (out / "refine.json").write_text(
                json.dumps({"refine_time_s": seconds, "gaussians_after": 10, "peak_vram_mb": 100})
            )

    monkeypatch.setattr(nurec_refine, "run_logged", fake_run)
    monkeypatch.setattr(fixer, "fixer_command", lambda a, b: ["FIXER", str(a), str(b)])
    split = SimpleNamespace(
        cameras=["image_00"], test_only_cameras=[], train=[(0, "image_00")], test=[(1, "image_00")]
    )
    ctx = SimpleNamespace(
        output_dir=out,
        split=split,
        scene=SimpleNamespace(
            manifest=SimpleNamespace(cameras=[SimpleNamespace(camera_id="image_00")])
        ),
        progress=lambda *args: None,
        report_peak_vram=lambda *args: None,
        should_stop=lambda: False,
    )
    nurec_refine.TrainNurecRefineStage().run(
        ctx, {"clip": source, "model": model}, nurec_refine.RefineParams(iters=1, fixer=True)
    )
    assert steps == ["export", "refine", "render", "fix", "pack", "refine+extra"]
    refine = json.loads((out / "refine.json").read_text())
    assert refine["fixer"]["views"] == 4 and refine["fixer"]["refine"]["refine_time_s"] == 2.0
    assert refine["refine_time_s"] >= 1.0  # lần tối ưu đầu cộng thời gian vòng Fixer
    assert (out / "fixer.json").is_file()
    assert not (out / "fixer_views" / "pseudo_views.npz").exists()
    assert not (out / "refine_base.json").exists()


def test_fixer_command_with_dtype_uses_the_loop_without_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "fixer"
    (home / "venv" / "bin").mkdir(parents=True)
    (home / "venv" / "bin" / "python").write_text("")
    weights = home / "src" / "models" / "pretrained" / "pretrained_fixer.pkl"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"x")
    monkeypatch.setenv("D2S_FIXER_HOME", str(home))
    command = fixer.fixer_command(tmp_path / "in", tmp_path / "out", dtype="auto")
    assert command[command.index("--dtype") + 1] == "auto"
    assert "--batch_size" not in command
