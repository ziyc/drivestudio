"""Kiểm tra API của Studio (CONTRACTS mục 11) bằng ``fastapi.testclient``.

File này dựng một thư mục làm việc tạm có cảnh mẫu (manifest, ảnh giả, báo cáo kiểm tra), một
approach giả ``toy`` dùng ba stage giả (``init.toy`` có cache và cần LiDAR, ``train.toy`` ghi một
video, ``eval.standard`` ghi ``summary.json``), rồi kiểm tra:
- route cảnh và split: liệt kê, xem, ảnh theo khung, tạo split, các lỗi 400, 404, 409; cảnh
  ingest bằng converter cũ có ``converter_outdated`` và cảnh báo ``converter.outdated``;
- route approach: xem, ``check`` (stage dùng lại cache, lựa chọn bị khoá), lỗi 422 khi bị khoá,
  400 khi sai lựa chọn hoặc có trường lạ;
- route run: tạo run chạy nền (``202``), chờ xong, xem ``run.json`` kèm ``summary``, liệt kê,
  log, video, chạy tiếp, sự kiện SSE;
- bảng so sánh JSON và CSV;
- ``/files/`` phục vụ file trong thư mục làm việc và chặn đường dẫn ra ngoài;
- ``EventBroker`` gửi lại sự kiện bị lỡ theo ``Last-Event-ID`` và gửi dòng giữ kết nối.
"""

import asyncio
import copy
import json
import struct
import subprocess
import threading
from pathlib import Path
from typing import Optional

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from drive2sim import paths
from drive2sim.core import files
from drive2sim.core.schema import SCHEMA_VERSIONS, Manifest, RunRecord, Summary
from drive2sim.engine.registry import StageRegistry
from drive2sim.engine.run import D2S_DIR, RUN_FILE
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.engine.workdir import Workdir
from drive2sim.kaggle import client as kaggle_client
from drive2sim.studio.api.app import create_app, is_local_request
from drive2sim.studio.api.events import EventBroker, stream_events
from tests.drive2sim.samples import MANIFEST

SCENE = MANIFEST["scene_id"]
TOY = """
schema_version: d2s-approach/0.1
approach_id: toy
name: Toy
version: 0.1.0
codebase: drivestudio
track: pinhole
level: L1
requires: {camera_models: [opencv_pinhole], cuboids: optional, split_strategies: [every_nth_frame]}
options:
  init: {choices: [init.toy, init.plain], default: auto}
stages:
  - {stage: "${options.init}"}
  - {stage: train.toy}
  - {stage: eval.standard}
"""


def write_jpeg(path: Path, width: int = 64, height: int = 32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sof0 = b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, height, width, 3) + b"\x01\x11\0" * 3
    path.write_bytes(b"\xff\xd8" + sof0 + b"\xff\xd9")


def _points(self: Stage, ctx: StageContext, inputs: dict, params: BaseModel) -> dict:
    out = ctx.output_dir / "points.npz"
    out.write_text("p")
    return {"points": out}


def _train(self: Stage, ctx: StageContext, inputs: dict, params: BaseModel) -> dict:
    ctx.progress(0.5, "nửa đường")
    (ctx.output_dir / "videos").mkdir()
    (ctx.output_dir / "videos" / "test_set.mp4").write_bytes(b"mp4")
    (ctx.output_dir / "log.txt").write_text("train log\n")
    return {"model": ctx.output_dir}


def _eval(self: Stage, ctx: StageContext, inputs: dict, params: BaseModel) -> dict:
    summary = Summary.model_validate(
        {
            "schema_version": SCHEMA_VERSIONS["summary"],
            "protocol": {
                "version": "0.1",
                "image_dtype": "uint8",
                "resolution": "native",
                "lpips": {"net": "alex", "package": "torchmetrics", "package_version": "0.10.3"},
            },
            "split_id": ctx.split.split_id,
            "overall": {"psnr": 27.5, "ssim": 0.85, "lpips": 0.2},
        }
    )
    files.dump(summary, ctx.output_dir / "summary.json")
    return {"report": ctx.output_dir}


def make_registry() -> StageRegistry:
    registry = StageRegistry()
    stages = [
        (
            "init.toy",
            "InitToyStage",
            {
                "cacheable": True,
                "uses_lidar": True,
                "inputs": {"s": "scene"},
                "outputs": {"points": "points_init"},
                "run": _points,
            },
        ),
        (
            "init.plain",
            "InitPlainStage",
            {
                "cacheable": True,
                "inputs": {"s": "scene"},
                "outputs": {"points": "points_init"},
                "run": _points,
            },
        ),
        (
            "train.toy",
            "TrainToyStage",
            {
                "inputs": {"p": "points_init", "split": "split"},
                "outputs": {"model": "model"},
                "run": _train,
            },
        ),
        (
            "eval.standard",
            "EvalStandardStage",
            {
                "inputs": {"m": "model", "split": "split"},
                "outputs": {"report": "eval_report"},
                "run": _eval,
            },
        ),
    ]
    for stage_id, name, attrs in stages:
        registry.register(stage_id)(type(name, (Stage,), {"version": "0.1.0", **attrs}))
    return registry


def no_kaggle_cli(command: list[str]) -> subprocess.CompletedProcess:
    """Thay lệnh kaggle thật: mọi lệnh đều báo chưa đăng nhập."""
    return subprocess.CompletedProcess(command, 1, "", "401 Unauthorized")


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    workdir = Workdir(tmp_path / "work")
    scene_dir = workdir.scene_dir(SCENE)
    manifest_data = copy.deepcopy(MANIFEST)
    manifest_data["source"]["output_version"] = 2
    files.dump(Manifest.model_validate(manifest_data), scene_dir / "manifest.yaml")
    for t in range(10):
        write_jpeg(scene_dir / "images" / f"{t:03d}_0.jpg")
    (scene_dir / "reports").mkdir()
    (scene_dir / "reports" / "validation.json").write_text(
        json.dumps({"summary": {"errors": 0, "warnings": 0}, "checks": []})
    )
    approaches = tmp_path / "approaches"
    approaches.mkdir()
    (approaches / "toy.yaml").write_text(TOY)
    monkeypatch.setattr(paths, "APPROACHES_DIR", approaches)
    # Không bao giờ gọi Kaggle thật trong test, kể cả khi máy có khoá API.
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "no-kaggle"))
    monkeypatch.setattr(kaggle_client, "_run_cli", no_kaggle_cli)
    app = create_app(workdir, registry=make_registry(), frontend_dir=None)
    with TestClient(app, base_url="http://127.0.0.1") as test_client:
        yield test_client


def create_split(client: TestClient) -> str:
    response = client.post(
        f"/api/scenes/{SCENE}/splits",
        json={"strategy": "every_nth_frame:4", "cameras": ["CAM_FRONT"]},
    )
    assert response.status_code == 201, response.text
    return response.json()["split_id"]


def test_scenes_and_splits(client: TestClient) -> None:
    assert client.get("/api/scenes").json()["total"] == 1
    scene = client.get(f"/api/scenes/{SCENE}").json()
    assert scene["manifest"]["scene_id"] == SCENE
    assert scene["validation"]["summary"]["errors"] == 0
    assert scene["kaggle"] is None
    assert scene["converter_outdated"] is None
    frame = client.get(f"/api/scenes/{SCENE}/frames/3").json()
    assert frame["images"][0] == {
        "camera_id": "CAM_FRONT",
        "url": f"/files/data/{SCENE}/images/003_0.jpg",
    }
    assert frame["images"][1]["url"] is None  # camera thứ hai không có ảnh
    assert client.get(frame["images"][0]["url"]).status_code == 200

    split_id = create_split(client)
    # Cảnh mẫu có cả pinhole lẫn mắt cá: tên ghi loại ống kính của camera đã chọn.
    assert split_id == "every4_pinhole1"
    assert client.get(f"/api/scenes/{SCENE}").json()["split_cameras"] == {split_id: ["CAM_FRONT"]}
    # chưa có sơ đồ camera; file có thì trả nguyên nội dung
    assert client.get(f"/api/scenes/{SCENE}/rig").json() == {"rig": None}
    assert client.get(f"/api/scenes/{SCENE}/splits").json()["total"] == 1
    assert client.get(f"/api/scenes/{SCENE}/splits/{split_id}").json()["strategy"]

    again = client.post(
        f"/api/scenes/{SCENE}/splits",
        json={"strategy": "every_nth_frame:4", "cameras": ["CAM_FRONT"]},
    )
    assert again.status_code == 409 and again.json()["error"]["code"] == "conflict"
    bad = client.post(
        f"/api/scenes/{SCENE}/splits", json={"strategy": "every_nth_frame:4", "cameras": ["CAM_X"]}
    )
    assert bad.status_code == 400 and "CAM_X" in bad.json()["error"]["message"]
    extra = client.post(f"/api/scenes/{SCENE}/splits", json={"strategy": "x", "bogus": 1})
    assert extra.status_code == 400
    missing = client.get("/api/scenes/nuscenes_scene-9999")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"


def test_scene_ingested_on_kaggle(client: TestClient, tmp_path: Path) -> None:
    kernels = [{"username": "u", "kernel": "u/d2s-ingest-x", "source": "u/d2s-raw-x"}]
    scene_file = tmp_path / "work" / "data" / SCENE / "kaggle_scene.json"
    scene_file.write_text(json.dumps({"kernels": kernels}))
    assert client.get(f"/api/scenes/{SCENE}").json()["kaggle"] == kernels


def test_scene_ingested_with_outdated_converter(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "work" / "data" / SCENE / "manifest.yaml"
    data = files.load(path, Manifest).model_dump(mode="json")
    data["source"].update(
        {"converter": "kitti360", "converter_version": "0.1.0+e567e29", "output_version": None}
    )
    files.dump(Manifest.model_validate(data), path)
    assert client.get(f"/api/scenes/{SCENE}").json()["converter_outdated"] == {
        "output_version": 1,
        "current_output_version": 3,
    }
    checks = client.post(f"/api/scenes/{SCENE}/validate").json()["checks"]
    assert "converter.outdated" in [check["check_id"] for check in checks]


def test_colab_setup_route(client: TestClient) -> None:
    # conftest chặn lệnh colab thật: báo chưa cài, không gọi mạng
    status = client.get("/api/colab/setup/status").json()
    assert status["ready"] is False and status["cli"]["installed"] is False
    assert set(status) == {"ready", "cli", "account", "gpu", "smpl", "code"}


def test_kaggle_setup_routes(client: TestClient, tmp_path: Path) -> None:
    # conftest chặn lệnh kaggle thật: trạng thái báo chưa cài, không gọi mạng
    status = client.get("/api/kaggle/setup/status").json()
    assert status["ready"] is False and status["cli"]["installed"] is False
    bad = client.post("/api/kaggle/setup/token", json={"token": "abc"})
    assert bad.status_code == 400
    first = client.post("/api/kaggle/setup/token", json={"token": "KGAT_abcdef123456"})
    assert first.status_code == 200 and "KGAT" not in first.text
    again = client.post("/api/kaggle/setup/token", json={"token": "KGAT_abcdef123456"})
    assert again.status_code == 409 and again.json()["error"]["code"] == "conflict"


def test_studio_info(client: TestClient) -> None:
    info = client.get("/api/studio").json()
    assert info["demo"] is False and info["workdir"]


def test_approach_check(client: TestClient) -> None:
    split_id = create_split(client)
    assert client.get("/api/approaches").json()["items"][0]["approach_id"] == "toy"
    body = {"scene_id": SCENE, "split_id": split_id}
    check = client.post("/api/approaches/toy/check", json=body).json()
    assert check["options"] == {"init": "init.toy"}
    assert [s["stage_id"] for s in check["stages"]] == ["init.toy", "train.toy", "eval.standard"]
    assert check["blocked_choices"] == {}
    bad = client.post("/api/approaches/toy/check", json={**body, "options": {"init": "x"}})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_request"
    assert check["quick"] is False
    # toy không có stage nhận num_iters nên không chạy thử nhanh được; API chuyển cờ tới resolve
    quick = client.post("/api/approaches/toy/check", json={**body, "quick": True})
    assert quick.status_code == 400 and "chạy thử nhanh" in quick.json()["error"]["message"]


def test_approach_blocked(client: TestClient, tmp_path: Path) -> None:
    split_id = create_split(client)
    manifest = dict(MANIFEST, lidars=[], available={"lidar": False, "cuboids": "gt"})
    files.dump(
        Manifest.model_validate(manifest), tmp_path / "work" / "data" / SCENE / "manifest.yaml"
    )
    body = {"scene_id": SCENE, "split_id": split_id}
    check = client.post("/api/approaches/toy/check", json=body).json()
    assert check["options"] == {"init": "init.plain"}
    assert check["blocked_choices"]["init"][0]["choice"] == "init.toy"
    blocked = client.post(
        "/api/approaches/toy/check", json={**body, "options": {"init": "init.toy"}}
    )
    assert blocked.status_code == 422
    assert "LiDAR" in blocked.json()["error"]["details"]["reasons"][0]["message"]


def test_run_lifecycle(client: TestClient) -> None:
    split_id = create_split(client)
    created = client.post(
        "/api/runs", json={"approach_id": "toy", "scene_id": SCENE, "split_id": split_id}
    )
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    assert created.json()["status"] == "pending"
    client.app.state.studio.queue.wait_idle()

    run = client.get(f"/api/runs/{run_id}").json()
    assert run["status"] == "succeeded", [s.get("error") for s in run["stages"]]
    assert run["summary"]["overall"]["psnr"] == 27.5
    # env.json ghi máy đã chạy run (ghi lúc bắt đầu chạy, không phải lúc tạo run)
    assert len(run["env"]["machines"]) == 1
    assert run["env"]["machines"][0]["cpu_cores"] > 0
    # approach toy không có stage train.drivestudio nên không có lịch densify
    assert run["densify"] is None
    assert client.get("/api/runs", params={"scene_id": SCENE}).json()["total"] == 1
    assert client.get("/api/runs", params={"status": "failed"}).json()["total"] == 0
    log = client.get(f"/api/runs/{run_id}/log").json()
    assert log["stages"]["train.toy"] == "train log\n"
    assert client.get(f"/api/runs/{run_id}/splats").json() == {
        "preview": None,
        "ply": None,
        "cameras": None,
        "chunk_group": None,
        "gpu": True,
    }
    preview_dir = (
        Path(client.app.state.studio.workdir.find_run(run_id)) / "d2s/stages/export.preview"
    )
    (preview_dir / "actors").mkdir(parents=True)
    for name in ("background.ply", "actors/rigid_0000.ply", "actor_poses.json", "done"):
        (preview_dir / name).write_text("x")
    (preview_dir / "preview.json").write_text(
        json.dumps(
            {
                "schema_version": "d2s-preview/0.1",
                "source_run": "x",
                "sh_degree": 3,
                "rigid_actors": ["rigid_0000"],
            }
        )
    )
    splats = client.get(f"/api/runs/{run_id}/splats").json()["preview"]
    assert splats["background_url"].endswith("export.preview/background.ply")
    assert client.get(splats["actor_urls"]["rigid_0000"]).status_code == 200
    assert splats["human_urls"] == {} and splats["sky_url"] is None  # gói 0.1 cũ vẫn mở được
    # Gói 0.2: SPZ, người (skin, xương), trời.
    (preview_dir / "humans").mkdir()
    for name in (
        "background.spz",
        "humans/smpl_0001.spz",
        "humans/smpl_0001.skin",
        "human_bones.bin",
        "human_poses.json",
        "sky_cube.jpg",
    ):
        (preview_dir / name).write_text("x")
    (preview_dir / "preview.json").write_text(
        json.dumps(
            {
                "schema_version": "d2s-preview/0.2",
                "source_run": "x",
                "sh_degree": 3,
                "splat_format": "spz",
                "antialiased": False,
                "humans": ["smpl_0001"],
                "sky": "sky_cube.jpg",
            }
        )
    )
    splats = client.get(f"/api/runs/{run_id}/splats").json()["preview"]
    assert splats["background_url"].endswith("export.preview/background.spz")
    assert splats["human_urls"]["smpl_0001"]["skin"].endswith("humans/smpl_0001.skin")
    assert splats["human_bones_url"].endswith("human_bones.bin")
    assert splats["sky_url"].endswith("sky_cube.jpg") and splats["antialiased"] is False
    videos = client.get(f"/api/runs/{run_id}/videos").json()["items"]
    assert videos[0]["stage_id"] == "train.toy" and videos[0]["name"] == "videos/test_set.mp4"
    assert client.get(videos[0]["url"]).content == b"mp4"
    # 3 byte, chưa có hộp moov: coi như đang ghi; bản xem trước trả 409, đường dẫn lạ trả 404
    assert videos[0]["ready"] is False
    preview = client.get(videos[0]["preview_url"])
    assert preview.status_code == 409 and preview.json()["error"]["code"] == "conflict"
    query = "stage_id=train.toy&name=../../d2s/run.json"
    bad = client.get(f"/api/runs/{run_id}/videos/preview?{query}")
    assert bad.status_code == 404
    # test_set.mp4 không theo dạng <bộ>_<bước>_<kênh>: không thành bộ của trình phát so sánh
    assert client.get(f"/api/runs/{run_id}/video_sets").json() == {"items": [], "total": 0}

    with client.stream("GET", f"/api/runs/{run_id}/events") as stream:
        text = "".join(stream.iter_text())
    assert "event: status" in text and "event: done" in text

    artifacts = client.get(f"/api/runs/{run_id}/artifacts").json()
    assert [s["stage_id"] for s in artifacts["stages"]][0] == "init.toy"
    assert client.get(f"/api/runs/{run_id}/curve").json()["series"] == {}
    outside = client.post("/api/reveal", json={"path": "../"})
    assert outside.status_code == 409
    headless = client.post("/api/pick-folder", json={})
    assert headless.status_code == 409 and "giao diện" in headless.json()["error"]["message"]
    report = client.get("/api/report", params={"scene_id": SCENE}).json()["items"]
    assert report[0]["run_id"] == run_id and report[0]["psnr"] == 27.5
    csv_text = client.get("/api/report", params={"format": "csv"}).text
    assert csv_text.splitlines()[0].startswith("run_id,") and "init=init.toy" in csv_text

    resumed = client.post(f"/api/runs/{run_id}/resume")
    assert resumed.status_code == 202
    client.app.state.studio.queue.wait_idle()
    assert client.get("/api/runs/20260101-000000-toy-ffff").status_code == 404
    kaggle = client.post(
        "/api/runs",
        json={"approach_id": "toy", "scene_id": SCENE, "split_id": split_id, "executor": "kaggle"},
    )
    assert kaggle.status_code == 202 and kaggle.json()["executor"] == "kaggle"
    client.app.state.studio.jobs.wait_idle()
    push_job = client.get("/api/jobs").json()["items"][0]
    assert push_job["kind"] == "kaggle_push" and push_job["status"] == "failed"
    status = client.get(f"/api/kaggle/{kaggle.json()['run_id']}")
    assert status.status_code == 502 and status.json()["error"]["code"] == "kaggle_failed"
    colab = client.post(
        "/api/runs",
        json={"approach_id": "toy", "scene_id": SCENE, "split_id": split_id, "executor": "colab"},
    )
    assert colab.status_code == 202 and colab.json()["executor"] == "colab"
    client.app.state.studio.jobs.wait_idle()
    colab_job = next(
        j for j in client.get("/api/jobs").json()["items"] if j["kind"] == "colab_push"
    )
    assert colab_job["status"] == "failed"  # conftest chặn lệnh colab thật
    status = client.get(f"/api/colab/{colab.json()['run_id']}")
    assert status.status_code == 502 and status.json()["error"]["code"] == "colab_failed"
    bad = client.post(f"/api/colab/{colab.json()['run_id']}/push", json={"gpu": "K80"})
    assert bad.status_code == 400


def test_files_block_traversal(client: TestClient) -> None:
    assert client.get("/files/../../etc/passwd").status_code == 404
    assert client.get("/files/data/nope.jpg").status_code == 404


def test_broker_replays_missed_events_and_keepalive() -> None:
    async def scenario() -> list[str]:
        broker = EventBroker()
        thread = threading.Thread(
            target=lambda: [
                broker.publish({"event": "progress", "run_id": "r", "n": i}) for i in range(3)
            ]
        )
        thread.start()
        thread.join()
        chunks: list[str] = []
        stream = stream_events(broker, "r", [], last_event_id=1, keepalive_s=0.05)
        chunks.append(await stream.__anext__())  # sự kiện 2
        chunks.append(await stream.__anext__())  # sự kiện 3
        chunks.append(await stream.__anext__())  # giữ kết nối
        broker.publish({"event": "done", "run_id": "r", "status": "succeeded"})
        chunks.append(await stream.__anext__())
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()
        return chunks

    chunks = asyncio.run(scenario())
    assert chunks[0].startswith("event: progress\nid: 2")
    assert chunks[1].startswith("event: progress\nid: 3")
    assert chunks[2] == ": keepalive\n\n"
    assert chunks[3].startswith("event: done\nid: 4")


def test_frontend_served_at_root(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>drive2sim Studio</title>")
    app = create_app(Workdir(tmp_path / "work"), registry=make_registry(), frontend_dir=dist)
    with TestClient(app, base_url="http://127.0.0.1") as test_client:
        root = test_client.get("/")
        assert "drive2sim Studio" in root.text and root.headers["cache-control"] == "no-cache"
        assert test_client.get("/api/scenes").json() == {"items": [], "total": 0}


def test_built_frontend_is_committed() -> None:
    # Người dùng chạy Studio không cần Node.js: bản build phải có sẵn (ARCHITECTURE mục 2.11).
    from drive2sim.studio.api.app import FRONTEND_DIST

    assert (FRONTEND_DIST / "index.html").is_file()


def test_housekeeping_routes(client: TestClient) -> None:
    split_id = create_split(client)
    run_id = client.post(
        "/api/runs", json={"approach_id": "toy", "scene_id": SCENE, "split_id": split_id}
    ).json()["run_id"]
    client.app.state.studio.queue.wait_idle()

    cache = client.get("/api/cache").json()
    assert cache["total"] == 1 and cache["items"][0]["used_by"] == [run_id]
    assert client.post("/api/cache/gc", json={"dry_run": True}).json()["removed"] == []
    validated = client.post(f"/api/scenes/{SCENE}/validate").json()
    assert "summary" in validated and validated["checks"]

    export = client.post(f"/api/runs/{run_id}/export", json={"kind": "preview"})
    assert export.status_code == 400 and "export.preview" in export.json()["error"]["message"]
    cancelled = client.post(f"/api/runs/{run_id}/cancel")
    assert cancelled.status_code == 202 and cancelled.json()["status"] == "succeeded"

    in_use = client.delete(f"/api/scenes/{SCENE}/splits/{split_id}")
    assert in_use.status_code == 409 and in_use.json()["error"]["code"] == "conflict"
    assert client.delete(f"/api/runs/{run_id}").json()["removed"][0].endswith(run_id)
    assert client.get(f"/api/runs/{run_id}").status_code == 404
    gc = client.post("/api/cache/gc", json={}).json()
    assert len(gc["removed"]) == 1 and client.get("/api/cache").json()["total"] == 0
    assert client.delete(f"/api/scenes/{SCENE}/splits/{split_id}").status_code == 200
    assert f"data/{SCENE}" in client.delete(f"/api/scenes/{SCENE}").json()["removed"]
    assert client.get("/api/scenes").json()["total"] == 0


def test_source_inspect_and_ingest_job(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drive2sim.ingest import drivestudio
    from tests.drive2sim.ingest.test_ingest import fake_preprocess, make_raw_nuscenes

    monkeypatch.setattr(drivestudio, "run_logged", fake_preprocess([]))
    raw = make_raw_nuscenes(tmp_path / "raw")
    report = client.post("/api/sources/inspect", json={"path": str(raw)}).json()
    assert report["dataset"] == "nuscenes" and report["ingest_supported"]
    missing = client.post("/api/sources/inspect", json={"path": str(tmp_path / "nope")})
    assert missing.status_code == 404
    assert client.post("/api/sources/inspect", json={"path": ""}).status_code == 400

    ambiguous = client.post("/api/sources/ingest", json={"path": str(raw)})
    assert (
        ambiguous.status_code == 400 and "chọn một chuỗi" in ambiguous.json()["error"]["message"]
    )
    job = client.post("/api/sources/ingest", json={"path": str(raw), "sequence": "scene-0103"})
    assert job.status_code == 202 and job.json()["status"] in ("queued", "running")
    client.app.state.studio.jobs.wait_idle()
    done = client.get(f"/api/jobs/{job.json()['job_id']}").json()
    assert done["status"] == "succeeded" and done["result"] == "nuscenes_scene-0103"
    again = client.post("/api/sources/ingest", json={"path": str(raw), "sequence": "scene-0103"})
    assert again.status_code == 409 and "đã có" in again.json()["error"]["message"]
    assert client.get("/api/jobs").json()["total"] == 1
    renamed = client.post(
        "/api/sources/ingest",
        json={"path": str(raw), "sequence": "scene-0103", "scene_id": "nuscenes_retry"},
    )
    assert renamed.status_code == 202
    client.app.state.studio.jobs.wait_idle()
    assert client.get(f"/api/jobs/{renamed.json()['job_id']}").json()["status"] == "succeeded"
    assert client.get("/api/jobs/nope").status_code == 404


def test_foreign_host_and_origin_rejected(client: TestClient) -> None:
    assert client.get("/api/studio", headers={"host": "evil.example"}).status_code == 403
    response = client.post(
        f"/api/runs/{'20260101-000000-toy-ffff'}/cancel",
        headers={"origin": "https://evil.example"},
    )
    assert response.status_code == 403 and response.json()["error"]["code"] == "forbidden"


@pytest.mark.parametrize(
    ("host", "origin", "method", "allowed"),
    [
        ("127.0.0.1:8000", None, "GET", True),
        ("localhost:5173", "http://localhost:5173", "POST", True),
        ("evil.example:8000", None, "GET", False),  # DNS rebinding
        ("127.0.0.1:8000", "https://evil.example", "POST", False),  # POST chéo trang
        ("127.0.0.1:8000", "https://evil.example", "GET", True),  # đọc chéo trang: CORS chặn
        ("127.0.0.1:8000", "null", "DELETE", False),
    ],
)
def test_local_request_rule(host: str, origin: Optional[str], method: str, allowed: bool) -> None:
    assert is_local_request(host, origin, method) is allowed


def test_extra_host_allowed_only_when_given() -> None:
    tailnet = frozenset({"127.0.0.1", "localhost", "[::1]", "100.94.163.83"})
    assert not is_local_request("100.94.163.83:8765", None, "GET")
    assert is_local_request("100.94.163.83:8765", "http://100.94.163.83:8765", "POST", tailnet)
    assert not is_local_request("100.94.163.83:8765", "https://evil.example", "POST", tailnet)
    assert not is_local_request("evil.example", None, "GET", tailnet)


def test_run_held_by_another_job_is_not_queued_twice(client: TestClient) -> None:
    """Run đang xếp hàng hoặc đang tải về (giữ chỗ trong hàng đợi): chạy tiếp, xuất lại → 409."""
    split_id = create_split(client)
    run_id = client.post(
        "/api/runs", json={"approach_id": "toy", "scene_id": SCENE, "split_id": split_id}
    ).json()["run_id"]
    queue = client.app.state.studio.queue
    queue.wait_idle()
    run_dir = client.app.state.studio.workdir.find_run(run_id)
    assert queue.claim(run_dir)  # ví dụ việc tải Kaggle về đang giữ run
    try:
        assert client.post(f"/api/runs/{run_id}/resume").status_code == 409
        export = client.post(f"/api/runs/{run_id}/export", json={"kind": "ply"})
        assert export.status_code in (400, 409)  # toy registry không có stage export
    finally:
        queue.release(run_dir)
    assert client.post(f"/api/runs/{run_id}/resume").status_code == 202
    queue.wait_idle()
    assert not queue.is_busy(run_dir)  # chạy xong thì trả chỗ


def test_stop_gpu_process_only_of_given_kind(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rời một chế độ chỉ tắt tiến trình GPU đúng loại, không lỡ tắt tiến trình của chế độ kế."""
    from drive2sim.studio.api import gpu_viewer

    stopped: list[bool] = []
    monkeypatch.setattr(
        gpu_viewer.GpuViewers, "status", lambda self: {"kind": "frames", "state": "running"}
    )
    monkeypatch.setattr(gpu_viewer.GpuViewers, "stop", lambda self: stopped.append(True))
    client.delete("/api/gpu-viewer", params={"kind": "viewer"})
    assert stopped == []
    client.delete("/api/gpu-viewer", params={"kind": "frames"})
    client.delete("/api/gpu-viewer")
    assert stopped == [True, True]


def test_frame_lidar_falls_back_to_loader_overlays(client: TestClient, tmp_path: Path) -> None:
    """LiDAR từng khung: dataset cách nhanh chưa đọc được thì dùng ảnh chồng do loader tạo sẵn."""
    scene_dir = tmp_path / "work" / "data" / SCENE
    overlays = scene_dir / "reports" / "lidar_overlay"
    overlays.mkdir(parents=True)
    (overlays / "003_CAM_FRONT.jpg").write_bytes(b"jpeg")
    (scene_dir / "reports" / "lidar_check.json").write_text(
        json.dumps(
            {
                "frames": [3],
                "cameras": [],
                "overlays": [{"frame": 3, "camera_id": "CAM_FRONT", "file": "003_CAM_FRONT.jpg"}],
            }
        )
    )
    ok = client.get(f"/api/scenes/{SCENE}/frames/3/lidar?camera=CAM_FRONT")
    assert ok.status_code == 200 and ok.content == b"jpeg"
    assert ok.headers["x-d2s-source"] == "loader"
    missing = client.get(f"/api/scenes/{SCENE}/frames/4/lidar?camera=CAM_FRONT")
    assert missing.status_code == 400 and "khung 3" in missing.text


@pytest.mark.parametrize("module", ["cv2", "numpy", "PIL"])
def test_ego_mask_reports_missing_image_dependencies(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    from drive2sim.studio.api import ego_mask_tool

    def missing(*args: object, **kwargs: object) -> dict:
        raise ModuleNotFoundError(f"missing {module}", name=module)

    monkeypatch.setattr(ego_mask_tool, "status", missing)
    response = client.get(f"/api/scenes/{SCENE}/egomask")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "env_missing"
    assert "drive2sim[ingest]" in response.json()["error"]["message"]


def test_ego_mask_erase_route_validates_stroke_and_returns_coverage(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drive2sim.studio.api import ego_mask_tool

    calls = []

    def erase(
        root: Path,
        manifest: Manifest,
        camera: str,
        points: list,
        radius: int,
        source: str = "saved",
    ) -> float:
        calls.append((camera, points, radius))
        return 0.125

    monkeypatch.setattr(ego_mask_tool, "erase", erase)
    camera = MANIFEST["cameras"][0]["camera_id"]
    url = f"/api/scenes/{SCENE}/egomask/{camera}/erase"
    result = client.post(url, json={"points": [[10, 20], [30, 20]], "radius": 12})
    assert result.status_code == 200 and result.json()["coverage"] == 0.125
    assert calls == [(camera, [(10.0, 20.0), (30.0, 20.0)], 12)]
    assert client.post(url, json={"points": [], "radius": 12}).status_code == 400
    assert client.post(url, json={"points": [[10, 20]], "radius": 0}).status_code == 400


def test_ingest_rejects_active_name_and_can_retry_after_failure(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drive2sim.studio.api.routes import sources
    from tests.drive2sim.ingest.test_ingest import make_raw_nuscenes

    raw = make_raw_nuscenes(tmp_path / "raw")
    gate = threading.Event()
    calls = []

    def run_ingest(raw_dir: Path, workdir: Workdir, target: object, **kwargs: object) -> Path:
        calls.append(kwargs["scene_id"])
        assert gate.wait(10)
        if len(calls) == 1:
            raise RuntimeError("lỗi converter giả")
        directory = workdir.scene_dir(str(kwargs["scene_id"]))
        directory.mkdir(parents=True)
        return directory

    monkeypatch.setattr(sources, "run_ingest", run_ingest)
    monkeypatch.setattr(sources, "scene_reports", lambda directory: None)
    body = {"path": str(raw), "sequence": "scene-0103", "scene_id": "nuscenes_retry"}
    try:
        first = client.post("/api/sources/ingest", json=body)
        assert first.status_code == 202
        second = client.post("/api/sources/ingest", json=body)
        assert second.status_code == 409
        assert client.get("/api/jobs").json()["total"] == 1
    finally:
        gate.set()
    client.app.state.studio.jobs.wait_idle()
    assert client.get(f"/api/jobs/{first.json()['job_id']}").json()["status"] == "failed"
    retry = client.post("/api/sources/ingest", json=body)
    assert retry.status_code == 202
    client.app.state.studio.jobs.wait_idle()
    assert client.get(f"/api/jobs/{retry.json()['job_id']}").json()["status"] == "succeeded"
    assert calls == ["nuscenes_retry", "nuscenes_retry"]


def test_ingest_checks_explicit_scene_name_before_creating_job(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drive2sim.studio.api.routes import sources
    from tests.drive2sim.ingest.test_ingest import make_raw_nuscenes

    raw = make_raw_nuscenes(tmp_path / "raw")

    def must_not_run(*args: object, **kwargs: object) -> None:
        pytest.fail("converter không được chạy khi tên đã có hoặc sai")

    monkeypatch.setattr(sources, "run_ingest", must_not_run)
    body = {"path": str(raw), "sequence": "scene-0103", "scene_id": SCENE}
    assert client.post("/api/sources/ingest", json=body).status_code == 409
    body["scene_id"] = "../bad"
    assert client.post("/api/sources/ingest", json=body).status_code == 400
    assert client.get("/api/jobs").json()["total"] == 0


def test_drive_routes_without_session(client: TestClient) -> None:
    """Lái thử: chưa có phiên thì lệnh lái, ảnh báo 409; run không phải NuRec không lái được."""
    assert client.get("/api/drive").json()["state"] == "idle"
    assert client.post("/api/drive/control", json={"throttle": 0.5}).status_code == 409
    assert client.get("/api/drive/frame/gaussian").status_code == 409
    assert client.post("/api/drive/control", json={"throttle": 2}).status_code == 400
    split_id = create_split(client)
    created = client.post(
        "/api/runs", json={"approach_id": "toy", "scene_id": SCENE, "split_id": split_id}
    )
    run_id = created.json()["run_id"]
    client.app.state.studio.queue.wait_idle()
    refused = client.post(f"/api/runs/{run_id}/drive", json={})
    assert refused.status_code == 409 and "NuRec" in refused.json()["error"]["message"]
    assert client.get("/api/drive").json()["state"] == "idle"
    assert client.delete("/api/drive").json()["state"] == "idle"


def test_draft_discard_rejects_stale_revision(client: TestClient) -> None:
    from drive2sim.studio.api import ego_mask_tool

    camera = MANIFEST["cameras"][0]["camera_id"]
    root = client.app.state.studio.workdir.scene_dir(SCENE)
    draft = root / ego_mask_tool.TOOL_DIR / f"draft_{camera}.png"
    draft.parent.mkdir(parents=True)
    draft.write_bytes(b"first revision")
    revision = ego_mask_tool.revision(root, camera)
    draft.write_bytes(b"edited in another tab")
    url = f"/api/scenes/{SCENE}/egomask/{camera}/draft"
    result = client.delete(url, params={"revision": revision})
    assert result.status_code == 409 and draft.exists()
    result = client.delete(url, params={"revision": ego_mask_tool.revision(root, camera)})
    assert result.status_code == 200 and not draft.exists()
    assert result.json()["revision"] == ego_mask_tool.revision(root, camera)


def test_ingest_passes_calib_and_cameras_to_the_converter(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Studio nhận các tuỳ chọn của scene ingest: calib để riêng, chọn camera (PHENIKAA)."""
    from drive2sim.studio.api.routes import sources
    from tests.drive2sim.ingest.test_phenikaa_inspect import make_tree

    raw = make_tree(tmp_path / "raw", calib=False)
    calib = make_tree(tmp_path / "elsewhere") / "calib"
    report = client.post("/api/sources/inspect", json={"path": str(raw)}).json()
    assert report["dataset"] == "phenikaa" and report["suggested_args"][0] == "--calib"
    assert any("--calib" in error for error in report["errors"])
    fixed = client.post("/api/sources/inspect", json={"path": str(raw), "calib": str(calib)})
    assert fixed.json()["errors"] == []

    seen: dict = {}

    def fake_ingest(raw_dir: Path, workdir: object, target: object, **kwargs: object) -> Path:
        seen.update(kwargs)
        scene = tmp_path / "scene"
        scene.mkdir(exist_ok=True)
        return scene

    monkeypatch.setattr(sources, "run_ingest", fake_ingest)
    monkeypatch.setattr(sources, "scene_reports", lambda directory: None)
    job = client.post(
        "/api/sources/ingest",
        json={"path": str(raw), "calib": str(calib), "cameras": ["CAM_P_F"]},
    )
    assert job.status_code == 202
    client.app.state.studio.jobs.wait_idle()
    assert seen["phenikaa_options"].calib_dir == calib
    assert seen["phenikaa_options"].cameras == ("CAM_P_F",)
    bad = client.post("/api/sources/ingest", json={"path": str(raw), "num_frames": 0})
    assert bad.status_code == 400


def test_ingest_passes_kitti360_frame_range_and_cameras(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drive2sim.studio.api.routes import sources
    from tests.drive2sim.ingest.test_kitti360 import make_raw

    raw = make_raw(tmp_path / "raw")
    seen: dict = {}

    def fake_ingest(raw_dir: Path, workdir: object, target: object, **kwargs: object) -> Path:
        seen.update(kwargs)
        scene = tmp_path / "scene"
        scene.mkdir()
        return scene

    monkeypatch.setattr(sources, "run_ingest", fake_ingest)
    monkeypatch.setattr(sources, "scene_reports", lambda directory: None)
    response = client.post(
        "/api/sources/ingest",
        json={"path": str(raw), "cameras": ["image_00"], "start_frame": 8, "num_frames": 3},
    )
    assert response.status_code == 202
    client.app.state.studio.jobs.wait_idle()
    options = seen["kitti360_options"]
    assert options.cameras == ("image_00",)
    assert options.start_frame == 8 and options.num_frames == 3


def test_disabled_approach_is_hidden_and_its_api_refuses(client: TestClient) -> None:
    """Approach bị tắt (như XSIM): ẩn khỏi danh sách, các API của nó trả 400.

    API chi tiết, kiểm tra, môi trường, tạo run và cài môi trường riêng đều từ chối; approach
    khác vẫn dùng được.
    """
    off = (
        TOY.replace("approach_id: toy", "approach_id: toyoff")
        .replace("codebase: drivestudio", "codebase: external:xsim")
        .replace("level: L1", "level: L1\ndisabled: tạm dừng để thử")
    )
    (paths.APPROACHES_DIR / "toyoff.yaml").write_text(off)
    split_id = create_split(client)
    ids = [a["approach_id"] for a in client.get("/api/approaches").json()["items"]]
    assert ids == ["toy"]
    body = {"scene_id": SCENE, "split_id": split_id}
    for response in (
        client.get("/api/approaches/toyoff"),
        client.get("/api/approaches/toyoff/environment"),
        client.post("/api/approaches/toyoff/check", json=body),
        client.post("/api/runs", json={"approach_id": "toyoff", **body}),
        client.post("/api/environment/install", json={"env": "xsim"}),
    ):
        assert response.status_code == 400, response.text
        assert "tắt" in response.json()["error"]["message"]
    assert client.post("/api/approaches/toy/check", json=body).status_code == 200
    assert client.get("/api/approaches/toy").status_code == 200
    # Run cũ của approach bị tắt: xem được, nhưng chạy tiếp, xuất lại bị từ chối mà không sửa run.
    run_id = "20261128-000000-toyoff-abcd"
    run_dir = client.app.state.studio.workdir.run_dir(SCENE, "toyoff", run_id)
    record = {
        "schema_version": "d2s-run/0.1",
        "run_id": run_id,
        "scene_id": SCENE,
        "split_id": split_id,
        "approach": {"approach_id": "toyoff", "version": "0.1.0", "options": {}},
        "level": "L1",
        "executor": "local",
        "status": "failed",
        "stages": [{"stage_id": "train.toy", "status": "failed", "params": {}}],
    }
    files.dump(RunRecord.model_validate(record), run_dir / D2S_DIR / RUN_FILE)
    before = (run_dir / D2S_DIR / RUN_FILE).read_text()
    assert client.get(f"/api/runs/{run_id}").status_code == 200
    for response in (
        client.post(f"/api/runs/{run_id}/resume"),
        client.post(f"/api/runs/{run_id}/export", json={"kind": "ply"}),
    ):
        assert response.status_code == 400 and "tắt" in response.json()["error"]["message"]
    assert (run_dir / D2S_DIR / RUN_FILE).read_text() == before


def test_remote_status_does_not_override_light_pulled_failed_run(client: TestClient) -> None:
    """Run Kaggle tải bản nhẹ (--light) báo failed của lần đẩy mới nhất phải giữ nguyên failed."""
    from drive2sim.kaggle.executor import STATE_FILE, KaggleState

    split_id = create_split(client)
    workdir = client.app.state.studio.workdir
    # Trường hợp 1: stage started_utc >= pushed_utc → kết quả failed thuộc chính lần đẩy hiện tại.
    light_id = "20261130-162330-toy-061c"
    light_dir = workdir.run_dir(SCENE, "toy", light_id)
    light_rec = RunRecord.model_validate(
        {
            "schema_version": "d2s-run/0.4",
            "run_id": light_id,
            "scene_id": SCENE,
            "split_id": split_id,
            "approach": {"approach_id": "toy", "version": "0.1.0", "options": {}},
            "level": "L1",
            "executor": "kaggle",
            "status": "failed",
            "stages": [
                {
                    "stage_id": "train.toy",
                    "status": "failed",
                    "started_utc": "2026-12-01T07:46:54.228740Z",
                    "params": {},
                }
            ],
        }
    )
    files.dump(light_rec, light_dir / D2S_DIR / RUN_FILE)
    state_light = KaggleState(
        username="u",
        kernel="u/k-1",
        attempt=1,
        dataset="u/d",
        commit="abc",
        pushed_utc="2026-12-01T07:29:10+00:00",
        pulled_utc=None,
        remote_status="complete",
        checked_utc="2026-12-01T16:00:00+00:00",
    )
    (light_dir / D2S_DIR / STATE_FILE).write_text(
        json.dumps(state_light.to_dict()), encoding="utf-8"
    )

    # Trường hợp 2: failed của lần cũ, sau đó đẩy lại (pushed_utc > started_utc) và chưa tải về.
    repushed_id = "20261130-162331-toy-061d"
    repushed_dir = workdir.run_dir(SCENE, "toy", repushed_id)
    repushed_rec = light_rec.model_copy(update={"run_id": repushed_id})
    files.dump(repushed_rec, repushed_dir / D2S_DIR / RUN_FILE)
    state_repushed = KaggleState(
        username="u",
        kernel="u/k-2",
        attempt=2,
        dataset="u/d",
        commit="abc",
        pushed_utc="2026-12-01T09:00:00+00:00",
        pulled_utc=None,
        remote_status="complete",
        checked_utc="2026-12-01T16:00:00+00:00",
    )
    (repushed_dir / D2S_DIR / STATE_FILE).write_text(
        json.dumps(state_repushed.to_dict()), encoding="utf-8"
    )

    by_id = {item["run_id"]: item for item in client.get("/api/runs").json()["items"]}
    assert by_id[light_id]["remote"] is None
    assert by_id[repushed_id]["remote"]["status"] == "complete"


def test_runs_include_assets_reports_local_viewer_and_drive_files(client: TestClient) -> None:
    """?include_assets=1 trả cờ nhẹ cho Xem 3D và Mô phỏng mà không làm đổi /api/runs mặc định."""
    split_id = create_split(client)
    workdir = client.app.state.studio.workdir
    run_id = "20261130-170000-toy-aa11"
    run_dir = workdir.run_dir(SCENE, "toy", run_id)
    record = RunRecord.model_validate(
        {
            "schema_version": "d2s-run/0.4",
            "run_id": run_id,
            "scene_id": SCENE,
            "split_id": split_id,
            "approach": {"approach_id": "toy", "version": "0.1.0", "options": {}},
            "level": "L2",
            "executor": "local",
            "status": "succeeded",
            "stages": [{"stage_id": "train.drivestudio", "status": "succeeded", "params": {}}],
        }
    )
    files.dump(record, run_dir / D2S_DIR / RUN_FILE)
    stages = run_dir / D2S_DIR / "stages"
    (stages / "export.ply_world").mkdir(parents=True)
    (stages / "export.ply_world" / "scene.ply").write_bytes(b"ply\n")
    (stages / "train.drivestudio").mkdir(parents=True)
    (stages / "train.drivestudio" / "checkpoint_final.pth").write_bytes(b"ckpt")

    default_item = client.get("/api/runs").json()["items"][0]
    assert "assets" not in default_item
    with_assets = client.get("/api/runs", params={"include_assets": "1"}).json()["items"][0]
    assert with_assets["assets"] == {
        "preview": False,
        "ply": True,
        "video": False,
        "checkpoint": True,
        "drivable": True,
        "sky": False,
    }
    # Bầu trời của NuRec nằm ngoài PLY: có *.sky.npz trong train.nurec thì cờ sky bật.
    (stages / "train.nurec" / "raw").mkdir(parents=True)
    (stages / "train.nurec" / "raw" / "part00.sky.npz").write_bytes(b"npz")
    with_sky = client.get("/api/runs", params={"include_assets": "1"}).json()["items"][0]
    assert with_sky["assets"]["sky"] is True


def test_nurec_run_is_drivable_with_its_ply(client: TestClient) -> None:
    """Run Instant NuRec lái thử được khi có PLY đúng tên stage ``train.nurec`` ghi ra.

    Trước đây Studio tìm ``merged.ply`` trong khi stage ghi ``scene_nurec.ply`` (``MERGED_PLY``),
    nên mọi run Instant NuRec, Hybrid đều báo không chạy được trong CARLA.
    """
    from drive2sim.stages.train.nurec import MERGED_PLY

    split_id = create_split(client)
    workdir = client.app.state.studio.workdir
    run_id = "20261208-040513-nurec-496b"
    run_dir = workdir.run_dir(SCENE, "nurec", run_id)
    record = RunRecord.model_validate(
        {
            "schema_version": "d2s-run/0.4",
            "run_id": run_id,
            "scene_id": SCENE,
            "split_id": split_id,
            "approach": {"approach_id": "nurec", "version": "0.1.0", "options": {}},
            "level": "L1",
            "executor": "local",
            "status": "succeeded",
            "stages": [{"stage_id": "train.nurec", "status": "succeeded", "params": {}}],
        }
    )
    files.dump(record, run_dir / D2S_DIR / RUN_FILE)

    def drivable() -> bool:
        items = client.get("/api/runs", params={"include_assets": "1"}).json()["items"]
        return next(i for i in items if i["run_id"] == run_id)["assets"]["drivable"]

    assert drivable() is False
    stage_dir = run_dir / D2S_DIR / "stages" / "train.nurec"
    stage_dir.mkdir(parents=True)
    (stage_dir / MERGED_PLY).write_bytes(b"ply")
    assert drivable() is True
    assert client.get(f"/api/runs/{run_id}").json()["drivable"] is True


def test_l1_run_with_03_package_is_drivable(client: TestClient) -> None:
    """Run L1 (như PVG) không có Renderer nhưng có gói xem trước 0.3 thì lái thử được qua gói."""
    split_id = create_split(client)
    workdir = client.app.state.studio.workdir
    run_id = "20261204-090000-toy-bb22"
    run_dir = workdir.run_dir(SCENE, "toy", run_id)
    record = RunRecord.model_validate(
        {
            "schema_version": "d2s-run/0.4",
            "run_id": run_id,
            "scene_id": SCENE,
            "split_id": split_id,
            "approach": {"approach_id": "toy", "version": "0.1.0", "options": {}},
            "level": "L1",
            "executor": "local",
            "status": "succeeded",
            "stages": [{"stage_id": "export.preview", "status": "succeeded", "params": {}}],
        }
    )
    files.dump(record, run_dir / D2S_DIR / RUN_FILE)

    def drivable() -> bool:
        items = client.get("/api/runs", params={"include_assets": "1"}).json()["items"]
        return next(i for i in items if i["run_id"] == run_id)["assets"]["drivable"]

    assert drivable() is False
    package = run_dir / D2S_DIR / "stages" / "export.preview"
    from tests.drive2sim.sim.package_samples import write_package

    write_package(package)
    assert drivable() is True
    assert client.get(f"/api/runs/{run_id}").json()["drivable"] is True


def test_sources_browse_include_files_and_inspect_role_overrides(
    client: TestClient, tmp_path: Path
) -> None:
    """API browse hỗ trợ include_files và inspect hỗ trợ role_overrides cập nhật checklist."""
    import struct
    import zlib

    def _png(width: int = 32, height: int = 24) -> bytes:
        def chunk(kind: bytes, data: bytes) -> bytes:
            body = kind + data
            return (
                struct.pack(">I", len(data))
                + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
            )

        row = bytes([0]) + b"\x10\x20\x30" * width
        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(row * height))
            + chunk(b"IEND", b"")
        )

    raw = tmp_path / "custom_raw"
    (raw / "cam0").mkdir(parents=True)
    for f in range(2):
        (raw / "cam0" / f"{f:03d}.png").write_bytes(_png())
    (raw / "calib.json").write_text(
        json.dumps(
            {
                "cam0": {
                    "model": "opencv_pinhole",
                    "fx": 20.0,
                    "fy": 20.0,
                    "cx": 16.0,
                    "cy": 12.0,
                    "convention": "opencv",
                    "camera_to_ego": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                }
            }
        ),
        encoding="utf-8",
    )
    (raw / "poses.txt").write_text(
        "1 0 0 0 0 1 0 0 0 0 1 0\n1 0 0 1 0 1 0 0 0 0 1 0\n",
        encoding="utf-8",
    )
    ext_boxes = tmp_path / "gt_boxes.json"
    ext_boxes.write_text(
        json.dumps(
            [
                {
                    "frame": 0,
                    "track_id": "car_1",
                    "class_name": "Car",
                    "center": [0.0, 0.0, 10.0],
                    "size": [4.5, 2.0, 1.5],
                    "yaw": 0.0,
                }
            ]
        ),
        encoding="utf-8",
    )

    browse_dirs = client.get("/api/sources/browse", params={"path": str(tmp_path)}).json()
    assert browse_dirs["files"] == []
    browse_all = client.get(
        "/api/sources/browse", params={"path": str(tmp_path), "include_files": "true"}
    ).json()
    assert any(item["name"] == "gt_boxes.json" for item in browse_all["files"])

    res_base = client.post("/api/sources/inspect", json={"path": str(raw)})
    assert res_base.status_code == 200
    probe_base = res_base.json()["probe"]
    assert len(probe_base["checklist"]) == 12
    inst_base = next(c for c in probe_base["checklist"] if c["role"] == "instances")
    assert inst_base["status"] == "missing"
    assert "prep.autolabel" in (inst_base["auto_hint"] or "")

    res_ov = client.post(
        "/api/sources/inspect",
        json={"path": str(raw), "role_overrides": {"instances": str(ext_boxes)}},
    )
    assert res_ov.status_code == 200
    body_ov = res_ov.json()
    assert body_ov["has_cuboids"] is True
    inst_ov = next(c for c in body_ov["probe"]["checklist"] if c["role"] == "instances")
    assert inst_ov["status"] == "ok"
    assert inst_ov["overridden"] is True


def test_sources_inspect_rejects_unknown_override_role(client: TestClient, tmp_path: Path) -> None:
    """Vai trò ngoài bảng kiểm bị từ chối rõ ràng thay vì âm thầm bỏ qua."""
    response = client.post(
        "/api/sources/inspect",
        json={"path": str(tmp_path), "role_overrides": {"bogus_role": str(tmp_path)}},
    )
    assert response.status_code == 400
    assert "bogus_role" in response.json()["error"]["message"]


def test_chunk_group_preview_create_and_list(client: TestClient) -> None:
    """Chia split thành chunk: xem trước không ghi gì, tạo thì có split và run cho mỗi chunk."""
    split_id = create_split(client)
    body = {"scene_id": SCENE, "split_id": split_id, "length": 8, "overlap": 4}
    preview = client.post("/api/chunk-groups/preview", json=body)
    assert preview.status_code == 200, preview.text
    chunks = preview.json()["chunks"]
    assert [c["frame_range"] for c in chunks] == [[0, 7], [4, 9]]
    assert [c["owned"] for c in chunks] == [[0, 5], [6, 9]]
    assert len(client.get(f"/api/scenes/{SCENE}/splits").json()["items"]) == 1
    bad = client.post("/api/chunk-groups/preview", json={**body, "overlap": 8})
    assert bad.status_code == 422

    created = client.post("/api/chunk-groups", json={"approach_id": "toy", **body})
    assert created.status_code == 202, created.text
    group = created.json()
    assert all(c["run_id"] for c in group["chunks"])
    client.app.state.studio.queue.wait_idle()
    splits = {s["split_id"]: s for s in client.get(f"/api/scenes/{SCENE}/splits").json()["items"]}
    assert splits[group["chunks"][1]["split_id"]]["frame_range"] == [4, 9]
    listed = client.get("/api/chunk-groups", params={"scene_id": SCENE}).json()
    assert listed["total"] == 1
    assert [c["status"] for c in listed["items"][0]["chunks"]] == ["succeeded", "succeeded"]
    one = client.get(f"/api/chunk-groups/{group['group_id']}")
    assert one.status_code == 200
    # Tạo lần hai cùng tham số: dùng lại split, nhóm mới không ghi đè nhóm cũ.
    again = client.post("/api/chunk-groups", json={"approach_id": "toy", **body})
    assert again.status_code == 202 and again.json()["group_id"] != group["group_id"]
    client.app.state.studio.queue.wait_idle()
