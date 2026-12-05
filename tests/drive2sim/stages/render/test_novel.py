"""Kiểm tra stage ``render.novel`` (không cần GPU) và render thử 5 khung trên GPU thật.

Kiểm tra:
- Chạy hai lần với hai ``render_id`` qua ``reset_stage`` + ``execute_run`` (thay ``run_logged``
  bằng hàm giả ghi file): cả hai thư mục con ``<render_id>/`` còn nguyên.
- Lần chạy lỗi thì thư mục ``<render_id>/`` dở bị xoá, không ảnh hưởng lần chạy trước đó.
- ``run_downloads`` liệt kê đủ các file ``*/novel.mp4`` của stage ``render.novel``.
- Test GPU (bỏ qua nếu thiếu PyTorch/CUDA hoặc checkpoint ``f8a6``): gọi ``render_novel_video``
  render 5 khung của ``f8a6`` ra ``novel.mp4``, ``trajectory.json``, ``novel.json``.
"""

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

from drive2sim.core import files
from drive2sim.core.schema import Approach, Manifest, NovelRender, RunRecord, Split, Trajectory
from drive2sim.engine.artifacts import run_downloads
from drive2sim.engine.registry import REGISTRY, load_builtin_stages
from drive2sim.engine.run import (
    D2S_DIR,
    RUN_FILE,
    create_run,
    execute_run,
    plan_cache_keys,
    reset_stage,
)
from drive2sim.engine.stage import StageCancelledError
from drive2sim.engine.workdir import Workdir
from drive2sim.stages.render import novel as novel_mod
from drive2sim.stages.render.novel import (
    META_FILE,
    TRAJECTORY_FILE,
    VIDEO_FILE,
    NovelParams,
    RenderNovelStage,
)
from tests.drive2sim.samples import MANIFEST, SPLIT

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RUN = "runs/nuscenes_scene-0061/omnire/20261114-123210-omnire-f8a6"


def _make_trained_run(tmp_path: Path) -> tuple[Workdir, Path]:
    """Tạo một workdir + run giả đã có stage ``train.drivestudio`` hoàn tất."""
    from drive2sim.engine.approaches import load_approach
    from drive2sim.engine.resolve import resolve

    load_builtin_stages()
    workdir = Workdir(tmp_path)
    scene_id = MANIFEST["scene_id"]
    split_id = SPLIT["split_id"]
    scene_dir = workdir.scene_dir(scene_id)
    scene_dir.mkdir(parents=True)
    files.dump(Manifest.model_validate(MANIFEST), scene_dir / "manifest.yaml")
    files.dump(Split.model_validate(SPLIT), workdir.split_path(scene_id, split_id))

    scene = workdir.load_scene(scene_id)
    split = workdir.load_split(scene_id, split_id)
    plan = resolve(load_approach("omnire"), scene.manifest, split, registry=REGISTRY)
    cache_keys = plan_cache_keys(plan, scene, split, REGISTRY)
    run_dir = create_run(plan, workdir, scene, split)
    record = files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)
    for stage, key in zip(record.stages, cache_keys):
        stage.status = "succeeded"
        stage_cls = REGISTRY.get(stage.stage_id)
        if stage_cls.cacheable and key is not None:
            stage.cache_key = key
            stage_dir = workdir.cache_dir / key
            stage_dir.mkdir(parents=True, exist_ok=True)
            (stage_dir / "artifact.json").write_text("{}\n", encoding="utf-8")
        else:
            stage_dir = run_dir / D2S_DIR / "stages" / stage.stage_id
            stage_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / "done").write_text("ok\n", encoding="utf-8")
    record.status = "succeeded"
    files.dump(record, run_dir / D2S_DIR / RUN_FILE)
    return workdir, run_dir


def _fake_write_render(out_dir: Path, render_id: str, name: str) -> None:
    """Ghi 3 file kết quả hợp lệ giống ``render_video.py``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / VIDEO_FILE).write_bytes(b"fake-mp4-bytes")
    traj = Trajectory.model_validate(
        {
            "schema_version": "d2s-trajectory/0.1",
            "frame": "drivestudio_world",
            "camera": {
                "source_camera_id": "CAM_FRONT",
                "model": "opencv_pinhole",
                "width": 800,
                "height": 450,
            },
            "fps": 10.0,
            "poses": [
                {
                    "frame": 0,
                    "T_camera_world": {
                        "translation": [0.0, 0.0, 0.0],
                        "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                    },
                }
            ],
        }
    )
    files.dump(traj, out_dir / TRAJECTORY_FILE)
    meta = NovelRender(
        render_id=render_id,
        name=name,
        created_utc=datetime.now(timezone.utc),
        params={"render_id": render_id, "name": name},
        num_frames=1,
        width=800,
        height=450,
        model="opencv_pinhole",
        camera="CAM_FRONT",
        render_ms_mean=50.0,
        peak_vram_mb=512,
        synthetic_timeline=False,
        warnings=[],
    )
    files.dump(meta, out_dir / META_FILE)


def test_render_novel_keeps_multiple_renders_and_lists_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir, run_dir = _make_trained_run(tmp_path)

    def fake_run_logged(command: list[str], log_path: Path, **kwargs: object) -> None:
        out_dir = Path(command[command.index("--out") + 1])
        assert log_path == out_dir / "log.txt"
        log_path.write_text("render ok\n", encoding="utf-8")
        params_path = Path(command[command.index("--params") + 1])
        params = json.loads(params_path.read_text(encoding="utf-8"))
        _fake_write_render(out_dir, params["render_id"], params["name"])

    monkeypatch.setattr(novel_mod, "run_logged", fake_run_logged)
    assert RenderNovelStage.keep_outputs is True

    first_id = "20261128-100000-aaaa"
    second_id = "20261128-100500-bbbb"
    reset_stage(
        run_dir,
        "render.novel",
        REGISTRY,
        params=NovelParams(render_id=first_id, name="dời 2m", shift_right_m=2.0).model_dump(),
    )
    rec1 = execute_run(run_dir, workdir, REGISTRY)
    assert rec1.status == "succeeded"

    reset_stage(
        run_dir,
        "render.novel",
        REGISTRY,
        params=NovelParams(render_id=second_id, name="dời 5m", shift_right_m=5.0).model_dump(),
    )
    rec2 = execute_run(run_dir, workdir, REGISTRY)
    assert rec2.status == "succeeded"

    stage_dir = run_dir / D2S_DIR / "stages" / "render.novel"
    assert (stage_dir / first_id / VIDEO_FILE).is_file()
    assert (stage_dir / first_id / "log.txt").is_file()
    assert (stage_dir / second_id / VIDEO_FILE).is_file()
    assert (stage_dir / second_id / "log.txt").is_file()

    downloads = run_downloads(workdir, rec2, run_dir)
    novel_videos = [item for item in downloads if item["stage_id"] == "render.novel"]
    assert sorted(item["name"] for item in novel_videos) == [
        f"{first_id}/novel.mp4",
        f"{second_id}/novel.mp4",
    ]


def test_render_novel_cleans_up_partial_dir_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir, run_dir = _make_trained_run(tmp_path)

    calls = 0

    def flaky_run_logged(command: list[str], log_path: Path, **kwargs: object) -> None:
        nonlocal calls
        calls += 1
        out_dir = Path(command[command.index("--out") + 1])
        assert log_path == out_dir / "log.txt"
        params = json.loads(Path(command[command.index("--params") + 1]).read_text())
        if calls == 1:
            log_path.write_text("ok\n", encoding="utf-8")
            _fake_write_render(out_dir, params["render_id"], params["name"])
            return
        log_path.write_text("RuntimeError: cuda oom\n", encoding="utf-8")
        (out_dir / f"{VIDEO_FILE}.part").write_bytes(b"partial")
        raise RuntimeError("cuda oom")

    monkeypatch.setattr(novel_mod, "run_logged", flaky_run_logged)
    good_id = "20261128-100000-1111"
    bad_id = "20261128-100100-2222"

    reset_stage(
        run_dir, "render.novel", REGISTRY, params=NovelParams(render_id=good_id).model_dump()
    )
    assert execute_run(run_dir, workdir, REGISTRY).status == "succeeded"

    reset_stage(
        run_dir, "render.novel", REGISTRY, params=NovelParams(render_id=bad_id).model_dump()
    )
    finished = execute_run(run_dir, workdir, REGISTRY)
    assert finished.status == "succeeded"
    novel_stage = next(s for s in finished.stages if s.stage_id == "render.novel")
    assert novel_stage.status == "failed"

    stage_dir = run_dir / D2S_DIR / "stages" / "render.novel"
    assert (stage_dir / good_id / VIDEO_FILE).is_file()
    assert (stage_dir / good_id / "log.txt").is_file()
    assert not (stage_dir / bad_id).exists()
    failed_log = stage_dir / f"failed-{bad_id}.log"
    assert failed_log.is_file()
    assert "cuda oom" in failed_log.read_text(encoding="utf-8")


def test_render_novel_video_five_frames_on_gpu(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("cần GPU CUDA")
    raw = os.environ.get("D2S_L2_TEST_RUN", DEFAULT_RUN)
    run_dir = Path(raw) if Path(raw).is_absolute() else REPO_ROOT / raw
    if not (run_dir / D2S_DIR / "stages" / "train.drivestudio" / "checkpoint_final.pth").is_file():
        pytest.skip(f"không có checkpoint tại {run_dir}")

    from drive2sim.paths import APPROACHES_DIR
    from drive2sim.sim.render_video import render_novel_video

    # Tạo bản sao approaches với omnire ở L2 để test hoạt động cả trước bước 9.
    approaches_copy = tmp_path / "approaches"
    shutil.copytree(APPROACHES_DIR, approaches_copy)
    omnire_path = approaches_copy / "omnire.yaml"
    approach = files.load(omnire_path, Approach)
    approach.level = "L2"
    files.dump(approach, omnire_path)

    out_dir = tmp_path / "20261128-120000-abcd"
    params = NovelParams(
        render_id="20261128-120000-abcd",
        name="test 5 frames",
        shift_right_m=1.0,
        frames=(0, 4),
        fps=10.0,
    )
    meta = render_novel_video(
        run_dir=run_dir,
        workdir=Workdir(REPO_ROOT),
        params=params,
        out_dir=out_dir,
        approaches_dir=approaches_copy,
    )
    assert meta.num_frames == 5
    assert meta.synthetic_timeline is False
    assert (out_dir / VIDEO_FILE).stat().st_size > 0
    traj = files.load(out_dir / TRAJECTORY_FILE, Trajectory)
    assert len(traj.poses) == 5
    assert traj.poses[0].timestamp_us is not None
    loaded_meta = files.load(out_dir / META_FILE, NovelRender)
    assert loaded_meta.render_id == params.render_id


def test_chase_preset_rejects_offsets_and_trajectory_file() -> None:
    assert NovelParams(preset="chase").preset == "chase"
    with pytest.raises(ValueError, match="trajectory_file"):
        NovelParams(preset="chase", trajectory_file="t.json")
    with pytest.raises(ValueError, match="shift_right_m"):
        NovelParams(preset="chase", shift_right_m=1.0)


def test_chase_rig_options_need_the_chase_preset() -> None:
    params = NovelParams(
        preset="chase", chase_distance_m=12.0, chase_elevation_deg=24.0, chase_shift_right_m=1.5
    )
    assert (params.chase_distance_m, params.chase_elevation_deg) == (12.0, 24.0)
    assert NovelParams(preset="chase").chase_distance_m is None
    assert NovelParams().keep_frames is False
    for option in (
        {"chase_distance_m": 12.0},
        {"chase_elevation_deg": 24.0},
        {"chase_shift_right_m": 1.5},
    ):
        with pytest.raises(ValueError, match="preset chase"):
            NovelParams(**option)


def test_fixer_is_off_by_default_and_builds_two_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = NovelParams()
    assert params.fixer is False and params.fixer_mode == "full" and params.fixer_dtype == "auto"
    home = tmp_path / "fixer"
    (home / "venv" / "bin").mkdir(parents=True)
    (home / "venv" / "bin" / "python").write_text("")
    weights = home / "src" / "models" / "pretrained" / "pretrained_fixer.pkl"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"x")
    monkeypatch.setenv("D2S_FIXER_HOME", str(home))
    params = NovelParams(fixer=True, fixer_mode="holes", fixer_dtype="fp32")
    patch, finish = novel_mod.build_fixer_commands(params, tmp_path / "r")
    assert patch[patch.index("--dtype") + 1] == "fp32"
    assert patch[patch.index("--input") + 1] == str(
        tmp_path / "r" / novel_mod.FIXER_DIR / "render"
    )
    assert finish[finish.index("-m") + 1] == "drive2sim.sim.novel_fixer"
    assert finish[finish.index("--mode") + 1] == "holes"


def test_fixer_without_install_is_a_params_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir, run_dir = _make_trained_run(tmp_path)
    record = files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)
    monkeypatch.setenv("D2S_FIXER_HOME", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="install_fixer"):
        novel_mod.validate_novel_params(run_dir, record, workdir, NovelParams(fixer=True))


@pytest.mark.parametrize("failure", [RuntimeError, StageCancelledError])
@pytest.mark.parametrize("failure_phase", ["postprocess", "after_primary"])
def test_postprocess_failure_preserves_primary_and_retry_does_not_render_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: type[Exception],
    failure_phase: str,
) -> None:
    workdir, run_dir = _make_trained_run(tmp_path)
    render_id = "20261204-100000-abcd"
    params = NovelParams(render_id=render_id, fixer=True)
    render_dir = run_dir / D2S_DIR / "stages/render.novel" / render_id
    renders = 0
    should_fail = True

    def run_process(command: list[str], log_path: Path, **kwargs: object) -> None:
        nonlocal renders
        log_path.write_text("process log\n")
        if command == ["postprocess"]:
            if should_fail:
                raise failure("injected postprocess failure")
            (render_dir / novel_mod.FIXER_VIDEO_FILE).write_bytes(b"derived-video")
            return
        renders += 1
        _fake_write_render(render_dir, render_id, "")
        meta = files.load(render_dir / META_FILE, NovelRender)
        meta.params = params.model_dump(mode="json")
        files.dump(meta, render_dir / META_FILE)
        if should_fail and failure_phase == "after_primary":
            raise failure("injected postprocess failure")

    monkeypatch.setattr(novel_mod, "run_logged", run_process)
    monkeypatch.setattr(novel_mod, "build_fixer_commands", lambda *args: [["postprocess"]])
    reset_stage(run_dir, "render.novel", REGISTRY, params=params.model_dump())
    first = execute_run(run_dir, workdir, REGISTRY)
    stage = next(s for s in first.stages if s.stage_id == "render.novel")
    assert stage.status == ("cancelled" if failure is StageCancelledError else "failed")
    assert first.status == "succeeded"
    assert (render_dir / VIDEO_FILE).read_bytes() == b"fake-mp4-bytes"
    assert novel_mod.list_renders(run_dir)[0].postprocess_error == "injected postprocess failure"
    assert any(
        item["name"] == f"{render_id}/novel.mp4" for item in run_downloads(workdir, first, run_dir)
    )

    should_fail = False
    reset_stage(run_dir, "render.novel", REGISTRY, params=params.model_dump())
    retried = execute_run(run_dir, workdir, REGISTRY)
    assert next(s for s in retried.stages if s.stage_id == "render.novel").status == "succeeded"
    assert renders == 1
    assert files.load(render_dir / META_FILE, NovelRender).postprocess_error is None
    assert (render_dir / VIDEO_FILE).read_bytes() == b"fake-mp4-bytes"


def test_completed_render_rejects_reusing_identity_for_different_request(tmp_path: Path) -> None:
    render_id = "20261204-100000-abcd"
    _fake_write_render(tmp_path, render_id, "")
    meta = files.load(tmp_path / META_FILE, NovelRender)
    meta.params = NovelParams(render_id=render_id).model_dump(mode="json")
    files.dump(meta, tmp_path / META_FILE)
    with pytest.raises(ValueError, match="tham số khác"):
        novel_mod.completed_render(tmp_path, NovelParams(render_id=render_id, shift_right_m=2))
    assert (tmp_path / VIDEO_FILE).read_bytes() == b"fake-mp4-bytes"
