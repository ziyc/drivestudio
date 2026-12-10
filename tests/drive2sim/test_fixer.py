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
            (out / "scene_nurec.ply").write_text(f"refine {seconds}")  # như ncore_refine.py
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
    # PLY trước vòng Fixer (lần tối ưu đầu) được giữ để eval.ncore chấm trước/sau
    assert (out / "scene_nurec.before_fixer.ply").read_text() == "refine 1.0"
    assert (out / "scene_nurec.ply").read_text() == "refine 2.0"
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


def test_nurec_fixer_needs_refine_iters() -> None:
    # vòng Fixer chạy sau bước tối ưu tiếp: Instant NuRec thuần (refine_iters 0) không bật được
    from drive2sim.engine.resolve import _constraint_reasons

    approach = load_approach("nurec")
    blocked = _constraint_reasons(approach, {"refine_iters": 0, "fixer": True})
    assert blocked and "Tối ưu tiếp" in str(blocked[0])
    assert not _constraint_reasons(approach, {"refine_iters": 30000, "fixer": True})
    assert not _constraint_reasons(approach, {"refine_iters": 0, "fixer": False})


def test_fixer_compare_reports_before_after_and_delta() -> None:
    from drive2sim.stages.eval.ncore import fixer_compare

    before = {
        "overall": {"psnr": 20.0, "ssim": 0.6, "lpips": 0.5},
        "per_camera": {"image_00": {"psnr": 21.0, "ssim": 0.7, "lpips": 0.4}},
        "shifted": {"psnr": 19.0, "ssim": 0.6, "lpips": 0.5, "num_images": 3},
    }
    after = {
        "overall": {"psnr": 20.5, "ssim": 0.62, "lpips": 0.45},
        "per_camera": {"image_00": {"psnr": 21.2, "ssim": 0.71, "lpips": 0.38}},
        "shifted": {"psnr": 19.8, "ssim": 0.63, "lpips": 0.44, "num_images": 3},
    }
    out = fixer_compare(before, after)
    assert out["before"]["overall"]["psnr"] == 20.0
    assert out["after"]["shifted"] == {"psnr": 19.8, "ssim": 0.63, "lpips": 0.44}
    assert out["delta"]["overall"]["psnr"] == pytest.approx(0.5)
    assert out["delta"]["per_camera"]["image_00"]["lpips"] == pytest.approx(-0.02)
    assert out["delta"]["shifted"]["ssim"] == pytest.approx(0.03)
    # run không có camera chỉ để chấm: không có hàng shifted
    no_shift = fixer_compare({**before, "shifted": None}, {**after, "shifted": None})
    assert no_shift["after"]["shifted"] is None and no_shift["delta"]["shifted"] is None


def test_run_detail_reads_fixer_compare(tmp_path: Path) -> None:
    from drive2sim.studio.api.routes.runs import _fixer_compare

    assert _fixer_compare(tmp_path) is None
    path = tmp_path / "d2s" / "stages" / "eval.ncore" / "fixer_compare.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"before": {}, "after": {}, "delta": {}}))
    assert _fixer_compare(tmp_path) == {"before": {}, "after": {}, "delta": {}}
    path.write_text("{hỏng")
    assert _fixer_compare(tmp_path) is None
