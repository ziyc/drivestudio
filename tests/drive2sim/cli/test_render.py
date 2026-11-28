"""Kiểm tra nhóm lệnh CLI ``d2s render`` (``novel``, ``list``, ``delete``)."""

import json
import os
import socket
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pytest

from drive2sim.cli import render as cli_render
from drive2sim.cli.main import main
from drive2sim.core import files
from drive2sim.core.schema import Manifest, NovelRender, RunRecord, Split, Trajectory
from drive2sim.engine.approaches import load_approach
from drive2sim.engine.registry import REGISTRY, load_builtin_stages
from drive2sim.engine.run import (
    D2S_DIR,
    PID_FILE,
    RUN_FILE,
    create_run,
    plan_cache_keys,
)
from drive2sim.engine.workdir import Workdir
from drive2sim.stages.render import novel as novel_mod
from drive2sim.stages.render.novel import META_FILE, TRAJECTORY_FILE, VIDEO_FILE
from drive2sim.stages.train.drivestudio import FINAL_CHECKPOINT
from tests.drive2sim.samples import MANIFEST, SPLIT


def _setup_run(tmp_path: Path, executor: str = "kaggle") -> tuple[Workdir, Path, str]:
    """Tạo một workdir + run đã có ``checkpoint_final.pth`` (mặc định executor kaggle đã pull)."""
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
    plan = __import__("drive2sim.engine.resolve", fromlist=["resolve"]).resolve(
        load_approach("omnire"), scene.manifest, split, registry=REGISTRY
    )
    cache_keys = plan_cache_keys(plan, scene, split, REGISTRY)
    run_dir = create_run(plan, workdir, scene, split, executor=executor)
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
            if stage.stage_id.startswith("train."):
                (stage_dir / FINAL_CHECKPOINT).write_bytes(b"ckpt")
                (stage_dir / "cameras.json").write_text(
                    json.dumps(
                        {
                            "cameras": [
                                {
                                    "name": cam,
                                    "c2w": [[[1, 0, 0, 0]] * 4 for _ in range(5)],
                                }
                                for cam in split.cameras
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
        (stage_dir / "done").write_text("ok\n", encoding="utf-8")
    record.status = "succeeded"
    files.dump(record, run_dir / D2S_DIR / RUN_FILE)
    return workdir, run_dir, record.run_id


def _fake_worker(synthetic: bool = False) -> tuple[Callable[..., None], list[dict]]:
    """Tạo hàm ``run_logged`` giả ghi ra đủ ``novel.mp4``, ``trajectory.json``, ``novel.json``."""
    recorded_params: list[dict] = []

    def run_logged_fake(command: list[str], log_path: Path, **kwargs: object) -> None:
        out_dir = Path(command[command.index("--out") + 1])
        params = json.loads(Path(command[command.index("--params") + 1]).read_text())
        recorded_params.append(params)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / VIDEO_FILE).write_bytes(b"mp4")
        files.dump(
            Trajectory.model_validate(
                {
                    "schema_version": "d2s-trajectory/0.1",
                    "frame": "drivestudio_world",
                    "camera": {"source_camera_id": "CAM_FRONT", "model": "opencv_pinhole"},
                    "fps": params["fps"],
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
            ),
            out_dir / TRAJECTORY_FILE,
        )
        files.dump(
            NovelRender(
                render_id=params["render_id"],
                name=params["name"],
                created_utc=datetime.now(timezone.utc),
                params=params,
                num_frames=5,
                width=params.get("width") or 800,
                height=params.get("height") or 450,
                model=params.get("model") or "opencv_pinhole",
                camera=params.get("camera") or "CAM_FRONT",
                render_ms_mean=100.0,
                peak_vram_mb=900,
                synthetic_timeline=synthetic,
                warnings=[],
            ),
            out_dir / META_FILE,
        )

    return run_logged_fake, recorded_params


def test_render_novel_blocked_when_approach_below_l2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir, _, run_id = _setup_run(tmp_path)
    # Bảo đảm require_l2 báo lỗi ngay cả sau bước 9 khi omnire lên L2.
    from drive2sim.sim.renderer import RendererUnavailableError

    def deny(approach_id: str, approaches_dir: object = None) -> None:
        raise RendererUnavailableError("approach mới đạt L1")

    monkeypatch.setattr(novel_mod, "require_l2", deny)
    code = main(["render", "novel", run_id, "--workdir", str(workdir.root), "--json"])
    assert code == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["code"] == "level_too_low"


def test_render_novel_list_delete_and_full_params(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir, run_dir, run_id = _setup_run(tmp_path / "work", executor="kaggle")
    monkeypatch.setattr(novel_mod, "require_l2", lambda *a, **kw: None)
    monkeypatch.setattr(cli_render, "require_local_environment", lambda *a, **kw: None)
    worker, calls = _fake_worker(synthetic=True)
    monkeypatch.setattr(novel_mod, "run_logged", worker)

    # Lần 1: dời 2 m, đổi kích thước và đoạn khung.
    code1 = main(
        [
            "render",
            "novel",
            run_id,
            "--workdir",
            str(workdir.root),
            "--name",
            "dời 2m",
            "--shift-right",
            "2",
            "--size",
            "640x360",
            "--frames",
            "0,4",
        ]
    )
    assert code1 == 0
    out1 = capsys.readouterr()
    first_id = out1.out.strip()
    assert "timestamps.txt" in out1.err

    # Lần 2: không truyền --shift-right hay --size -> không được thừa hưởng giá trị lần 1.
    ext_traj = tmp_path / "outside_traj.json"
    ext_traj.write_text('{"schema_version": "d2s-trajectory/0.1"}\n', encoding="utf-8")
    code2 = main(
        [
            "render",
            "novel",
            run_id,
            "--workdir",
            str(workdir.root),
            "--trajectory",
            str(ext_traj),
        ]
    )
    assert code2 == 0
    second_id = capsys.readouterr().out.strip()
    assert first_id != second_id
    assert calls[0]["shift_right_m"] == 2.0 and calls[0]["width"] == 640
    assert calls[1]["shift_right_m"] == 0.0 and calls[1]["width"] is None
    assert calls[1]["trajectory_file"] == (
        f"{workdir.relative(run_dir)}/d2s/inputs/{second_id}.trajectory.json"
    )

    # d2s render list --json liệt kê cả hai lần render.
    assert main(["render", "list", run_id, "--workdir", str(workdir.root), "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {item["render_id"] for item in listed} == {first_id, second_id}

    # Run đang chạy -> delete thoát mã 1.
    (run_dir / D2S_DIR / PID_FILE).write_text(
        f"{os.getpid()} {socket.gethostname()}\n", encoding="utf-8"
    )
    assert (
        main(["render", "delete", run_id, first_id, "--workdir", str(workdir.root), "--yes"]) == 1
    )
    capsys.readouterr()
    (run_dir / D2S_DIR / PID_FILE).unlink()

    # Xoá lần 1 -> còn lại lần 2.
    assert (
        main(["render", "delete", run_id, first_id, "--workdir", str(workdir.root), "--yes"]) == 0
    )
    capsys.readouterr()
    assert main(["render", "list", run_id, "--workdir", str(workdir.root), "--json"]) == 0
    remaining = json.loads(capsys.readouterr().out)
    assert [item["render_id"] for item in remaining] == [second_id]


def test_render_novel_rejects_bad_size_and_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir, _, run_id = _setup_run(tmp_path)
    monkeypatch.setattr(novel_mod, "require_l2", lambda *a, **kw: None)
    monkeypatch.setattr(cli_render, "require_local_environment", lambda *a, **kw: None)
    assert main(["render", "novel", run_id, "--workdir", str(workdir.root), "--size", "abc"]) == 2
    assert (
        main(["render", "novel", run_id, "--workdir", str(workdir.root), "--frames", "5,2"]) == 2
    )
    assert (
        main(["render", "novel", run_id, "--workdir", str(workdir.root), "--frames", "0,99"]) == 2
    )


def test_render_novel_failure_exits_1_but_keeps_run_succeeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir, run_dir, run_id = _setup_run(tmp_path)
    monkeypatch.setattr(novel_mod, "require_l2", lambda *a, **kw: None)
    monkeypatch.setattr(cli_render, "require_local_environment", lambda *a, **kw: None)

    def fail_worker(command: list[str], log_path: Path, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(novel_mod, "run_logged", fail_worker)
    code = main(["render", "novel", run_id, "--workdir", str(workdir.root)])
    assert code == 1
    record = files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)
    assert record.status == "succeeded"
    novel_stage = next(s for s in record.stages if s.stage_id == "render.novel")
    assert novel_stage.status == "failed"
