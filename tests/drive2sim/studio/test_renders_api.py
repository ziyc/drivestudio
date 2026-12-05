"""Kiểm tra route API Studio ``/api/runs/{run_id}/renders`` bằng ``TestClient``."""

import json
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from drive2sim.core import files
from drive2sim.core.schema import Manifest, NovelRender, RunRecord, Split, Trajectory
from drive2sim.engine.approaches import load_approach
from drive2sim.engine.registry import REGISTRY, load_builtin_stages
from drive2sim.engine.resolve import resolve
from drive2sim.engine.run import D2S_DIR, PID_FILE, RUN_FILE, create_run, plan_cache_keys
from drive2sim.engine.workdir import Workdir
from drive2sim.sim.renderer import RendererUnavailableError
from drive2sim.stages.render import novel as novel_mod
from drive2sim.stages.render.novel import META_FILE, TRAJECTORY_FILE, VIDEO_FILE
from drive2sim.stages.train.drivestudio import FINAL_CHECKPOINT
from drive2sim.studio.api.app import create_app
from drive2sim.studio.api.routes import renders as renders_route
from tests.drive2sim.samples import MANIFEST, SPLIT


def _setup_client(tmp_path: Path) -> tuple[TestClient, Workdir, Path, str]:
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
    run_dir = create_run(plan, workdir, scene, split, executor="kaggle")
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

    app = create_app(workdir, registry=REGISTRY, frontend_dir=None)
    return TestClient(app, base_url="http://127.0.0.1:8000"), workdir, run_dir, record.run_id


def test_renders_api_level_too_low_conflict_create_list_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, run_dir, run_id = _setup_client(tmp_path)

    # 1. Approach dưới L2 -> 422 level_too_low
    def deny(approach_id: str, approaches_dir: object = None) -> None:
        raise RendererUnavailableError("approach mới đạt L1")

    monkeypatch.setattr(novel_mod, "require_l2", deny)
    res_low = client.post(f"/api/runs/{run_id}/renders", json={"name": "test", "params": {}})
    assert res_low.status_code == 422
    assert res_low.json()["error"]["code"] == "level_too_low"

    # Cho qua L2 và môi trường local, thay worker bằng hàm giả ghi file.
    monkeypatch.setattr(novel_mod, "require_l2", lambda *a, **kw: None)
    monkeypatch.setattr(renders_route, "require_local_environment", lambda *a, **kw: None)

    def fake_run_logged(command: list[str], log_path: Path, **kwargs: object) -> None:
        out_dir = Path(command[command.index("--out") + 1])
        params = json.loads(Path(command[command.index("--params") + 1]).read_text())
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / VIDEO_FILE).write_bytes(b"fake-video")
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
                num_frames=3,
                width=800,
                height=450,
                model="opencv_pinhole",
                camera="CAM_FRONT",
                render_ms_mean=90.0,
                peak_vram_mb=800,
                synthetic_timeline=False,
                warnings=[],
            ),
            out_dir / META_FILE,
        )

    monkeypatch.setattr(novel_mod, "run_logged", fake_run_logged)

    # 2. Run đang chạy -> 409 conflict
    pid_file = run_dir / D2S_DIR / PID_FILE
    pid_file.write_text(f"{os.getpid()} {socket.gethostname()}\n", encoding="utf-8")
    res_busy = client.post(f"/api/runs/{run_id}/renders", json={"name": "x", "params": {}})
    assert res_busy.status_code == 409
    pid_file.unlink()

    # 3. POST -> 202 kèm render_id, chờ hàng đợi chạy xong rồi GET -> thấy video_url.
    with client:
        res_ok = client.post(
            f"/api/runs/{run_id}/renders",
            json={"name": "dời 2m", "params": {"shift_right_m": 2.0, "fps": 10}},
        )
        assert res_ok.status_code == 202
        render_id = res_ok.json()["render_id"]

        deadline = time.monotonic() + 10.0
        items = []
        while time.monotonic() < deadline:
            res_list = client.get(f"/api/runs/{run_id}/renders")
            assert res_list.status_code == 200
            items = res_list.json()["items"]
            if items:
                break
            time.sleep(0.05)
        assert len(items) == 1
        assert items[0]["render_id"] == render_id
        assert items[0]["name"] == "dời 2m"
        assert items[0]["video_url"].endswith(f"/{render_id}/novel.mp4")

        trajectory_url = items[0]["trajectory_url"]
        assert trajectory_url.endswith(f"/{render_id}/trajectory.json")
        saved_trajectory = client.get(trajectory_url)
        assert saved_trajectory.status_code == 200
        assert saved_trajectory.json()["poses"][0]["frame"] == 0
        assert saved_trajectory.json()["camera"]["source_camera_id"] == "CAM_FRONT"

        # File video phục vụ qua /files/
        res_file = client.get(items[0]["video_url"])
        assert res_file.status_code == 200
        assert res_file.content == b"fake-video"

        # 4. DELETE xoá lần render; xoá lại lần nữa -> 404.
        res_del = client.delete(f"/api/runs/{run_id}/renders/{render_id}")
        assert res_del.status_code == 200
        assert client.get(f"/api/runs/{run_id}/renders").json()["items"] == []
        res_del2 = client.delete(f"/api/runs/{run_id}/renders/{render_id}")
        assert res_del2.status_code == 404


def test_renders_api_rejects_invalid_params_before_modifying_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, run_dir, run_id = _setup_client(tmp_path)
    monkeypatch.setattr(novel_mod, "require_l2", lambda *a, **kw: None)
    monkeypatch.setattr(renders_route, "require_local_environment", lambda *a, **kw: None)

    run_json = run_dir / D2S_DIR / RUN_FILE
    before = run_json.read_text(encoding="utf-8")

    # frames ngoài phạm vi 0..4 -> 400 và không đụng run.json.
    res_frames = client.post(
        f"/api/runs/{run_id}/renders", json={"name": "bad", "params": {"frames": [0, 99]}}
    )
    assert res_frames.status_code == 400
    assert run_json.read_text(encoding="utf-8") == before

    # camera không thuộc split -> 400 và không đụng run.json.
    res_cam = client.post(
        f"/api/runs/{run_id}/renders", json={"name": "bad", "params": {"camera": "NO_SUCH_CAM"}}
    )
    assert res_cam.status_code == 400
    assert run_json.read_text(encoding="utf-8") == before

    # trajectory_file thoát ra ngoài workdir -> 400 và không đụng run.json.
    res_traj = client.post(
        f"/api/runs/{run_id}/renders",
        json={"name": "bad", "params": {"trajectory_file": "../outside.json"}},
    )
    assert res_traj.status_code == 400
    assert run_json.read_text(encoding="utf-8") == before
