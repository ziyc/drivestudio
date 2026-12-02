"""Kiểm tra ``drive2sim/studio/api/gpu_viewer.py`` trên dữ liệu mẫu, không cần GPU.

Viewer thật cần PyTorch và GPU, nên test thay trình thông dịch bằng một chương trình giả: nó
đọc ``--port`` rồi nghe ở cổng đó, giống viewer đã nạp xong. Test kiểm tra:
- dựng lại cảnh ảo và config trỏ vào thư mục viewer, kèm mask và SMPL từ cache;
- cảnh thiếu pose, calib (cảnh ingest trên Kaggle chưa tải file nhỏ) thì báo lệnh cần chạy;
- từ chối khi máy chưa đủ điều kiện hoặc run chưa có checkpoint;
- bật, báo ``running`` kèm địa chỉ trên 127.0.0.1, rồi tắt.
"""

import sys
import time
from pathlib import Path

import pytest
import yaml

from drive2sim.core import files
from drive2sim.core.schema import RunRecord
from drive2sim.engine.workdir import KAGGLE_SCENE_FILE, Workdir
from drive2sim.scripts import make_demo
from drive2sim.studio.api import gpu_viewer

RUN_ID = "20261112-081000-omnire-a1b2"
FAKE_VIEWER = """\
import socket, sys, time
port = int(sys.argv[sys.argv.index("--port") + 1])
host = sys.argv[sys.argv.index("--host") + 1]
server = socket.socket()
server.bind((host, port))
server.listen()
time.sleep(60)
"""


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> Workdir:
    """Thư mục mẫu có checkpoint và config giả trong stage train của ``RUN_ID``."""
    root = tmp_path_factory.mktemp("gpu") / "demo"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(make_demo, "write_video", lambda path, seconds=3: False)
        assert make_demo.main([str(root)]) == 0
    work = Workdir(root)
    run_dir = work.find_run(RUN_ID)
    # Cache mẫu chỉ có payload giả; thêm thư mục mask và SMPL như stage prep thật ghi ra.
    for stage in files.load(run_dir / "d2s" / "run.json", RunRecord).stages:
        name = {"prep.masks_segformer": "sky_masks", "prep.smpl": "humanpose"}.get(stage.stage_id)
        if name and stage.cache_key:
            (work.cache_dir / stage.cache_key / name).mkdir()
    # Cảnh mẫu không có pose, calib (dữ liệu giả); viewer cần chúng.
    scene_dir = work.scene_dir(files.load(run_dir / "d2s" / "run.json", RunRecord).scene_id)
    for name in ("intrinsics", "extrinsics", "lidar_pose"):
        (scene_dir / name).mkdir(exist_ok=True)
    train = run_dir / "d2s" / "stages" / "train.drivestudio"
    (train / "checkpoint_final.pth").write_bytes(b"x")
    config = {"data": {"data_root": "/kaggle/working/view", "scene_idx": 0}, "trainer": {}}
    (train / "config.yaml").write_text(yaml.safe_dump(config))
    return work


def ready(run_dir: Path) -> dict:
    """Thay ``render_readiness``: máy đủ điều kiện."""
    return {"ready": True, "checks": []}


def test_prepare_rebuilds_view_and_config(demo: Workdir) -> None:
    checkpoint, config, out = gpu_viewer.prepare(demo, demo.find_run(RUN_ID))
    assert checkpoint.name == "checkpoint_final.pth"
    data = yaml.safe_load(config.read_text())["data"]
    assert data["data_root"] == str(out / "scene_view") and data["scene_idx"] == 0
    view = out / "scene_view" / "000"
    assert (view / "images").is_dir()
    assert (view / "sky_masks").is_symlink() and (view / "humanpose").is_symlink()


def test_prepare_explains_missing_pose_of_kaggle_scene(demo: Workdir) -> None:
    run_dir = demo.find_run(RUN_ID)
    scene_id = files.load(run_dir / "d2s" / "run.json", RunRecord).scene_id
    scene_dir = demo.scene_dir(scene_id)
    (scene_dir / "lidar_pose").rename(scene_dir / "lidar_pose.bak")
    try:
        with pytest.raises(gpu_viewer.GpuViewerError, match="ego_pose/ hoặc lidar_pose/"):
            gpu_viewer.prepare(demo, run_dir)
        (scene_dir / KAGGLE_SCENE_FILE).write_text('{"kernels": []}')
        with pytest.raises(gpu_viewer.GpuViewerError, match=f"d2s kaggle scene-files {scene_id}"):
            gpu_viewer.prepare(demo, run_dir)
    finally:
        (scene_dir / "lidar_pose.bak").rename(scene_dir / "lidar_pose")
        (scene_dir / KAGGLE_SCENE_FILE).unlink(missing_ok=True)


def test_start_refuses_when_not_ready(demo: Workdir, monkeypatch: pytest.MonkeyPatch) -> None:
    viewers = gpu_viewer.GpuViewers(demo)
    with pytest.raises(gpu_viewer.GpuViewerError, match="còn thiếu: pytorch"):
        monkeypatch.setattr(
            gpu_viewer,
            "render_readiness",
            lambda run_dir: {"ready": False, "checks": [{"id": "pytorch", "ok": False}]},
        )
        viewers.start(RUN_ID)
    monkeypatch.setattr(gpu_viewer, "render_readiness", ready)
    with pytest.raises(gpu_viewer.GpuViewerError, match="chưa có checkpoint"):
        viewers.start("20261112-143000-streetgs-e5f6")  # run lỗi giữa train
    assert viewers.status()["state"] == "stopped"


def test_start_status_stop(demo: Workdir, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "fake_viewer.py"
    script.write_text(FAKE_VIEWER)
    fake_python = tmp_path / "python"
    fake_python.write_text(f'#!/bin/sh\nexec {sys.executable} {script} "$@"\n')
    fake_python.chmod(0o755)
    monkeypatch.setattr(gpu_viewer, "render_readiness", ready)
    viewers = gpu_viewer.GpuViewers(demo, python=str(fake_python))
    viewers.start(RUN_ID)
    deadline = time.time() + 10
    while viewers.status()["state"] == "starting" and time.time() < deadline:
        time.sleep(0.1)
    status = viewers.status()
    assert status["state"] == "running" and status["run_id"] == RUN_ID
    assert status["url"].startswith("http://127.0.0.1:")
    viewers.stop()
    assert viewers.status()["state"] == "stopped"


def test_start_passes_smpl_model_path(
    demo: Workdir, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Viewer chạy ở thư mục khác repo vẫn thấy file SMPL (đường dẫn tuyệt đối qua biến)."""
    model = demo.root / "smpl_models" / "SMPL_NEUTRAL.pkl"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"x")
    monkeypatch.delenv("D2S_SMPL_MODEL", raising=False)
    monkeypatch.setattr(gpu_viewer, "render_readiness", ready)
    monkeypatch.setattr(gpu_viewer.machine, "freest_gpu", lambda: None)
    seen: dict = {}

    class FakePopen:
        pid = 999999999  # như Popen thật; không tiến trình nào có pid này

        def __init__(self, command: list, env: dict, **kwargs: object) -> None:
            seen.update(env)

        def poll(self) -> None:
            return None

    monkeypatch.setattr(gpu_viewer.subprocess, "Popen", FakePopen)
    gpu_viewer.GpuViewers(demo, python=sys.executable).start(RUN_ID)
    assert seen["D2S_SMPL_MODEL"] == str(model.resolve())


FAKE_FRAME_SERVER = """\
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
host = sys.argv[sys.argv.index("--host") + 1]
class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("X-Render-Ms", "42")
        self.end_headers()
        self.wfile.write(b"JPEG:" + body)
    def log_message(self, *args):
        pass
HTTPServer((host, port), Handler).serve_forever()
"""


def test_frame_server_renders_through_studio(
    demo: Workdir, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chế độ Kết hợp: bật frame server, vẽ qua Studio; bật lại cùng run thì giữ tiến trình."""
    script = tmp_path / "fake_frames.py"
    script.write_text(FAKE_FRAME_SERVER)
    fake_python = tmp_path / "python"
    fake_python.write_text(f'#!/bin/sh\nexec {sys.executable} {script} "$@"\n')
    fake_python.chmod(0o755)
    monkeypatch.setattr(gpu_viewer, "render_readiness", ready)
    viewers = gpu_viewer.GpuViewers(demo, python=str(fake_python))
    with pytest.raises(gpu_viewer.GpuViewerError, match="chưa chạy"):
        viewers.render_frame(RUN_ID, b"{}")
    first = viewers.start(RUN_ID, kind="frames")
    assert first["kind"] == "frames"
    deadline = time.time() + 10
    while viewers.status()["state"] != "running" and time.time() < deadline:
        time.sleep(0.1)
    image, elapsed = viewers.render_frame(RUN_ID, b'{"frame": 3}')
    assert image == b'JPEG:{"frame": 3}' and elapsed == "42"
    pid = viewers._process.pid
    viewers.start(RUN_ID, kind="frames")  # cùng run: không nạp lại
    assert viewers._process.pid == pid
    with pytest.raises(gpu_viewer.GpuViewerError):
        viewers.render_frame("20261112-000000-omnire-ffff", b"{}")
    viewers.stop()
    assert viewers.status()["state"] == "stopped"


def test_gpu_viewer_fixed_port_and_freest_gpu(
    demo: Workdir, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Viewer nhận cổng cố định và tự chọn GPU trống nhất khi chưa đặt CUDA_VISIBLE_DEVICES."""
    env_dump = tmp_path / "env.txt"
    script = tmp_path / "fake_viewer.py"
    script.write_text(
        f"""
import os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

args = sys.argv[1:]
host = args[args.index("--host") + 1]
port = int(args[args.index("--port") + 1])
Path({str(env_dump)!r}).write_text(
    f"{{host}}:{{port}}:{{os.environ.get('CUDA_VISIBLE_DEVICES', '')}}", encoding="utf-8"
)
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
HTTPServer((host, port), H).serve_forever()
"""
    )
    fake_python = tmp_path / "python"
    fake_python.write_text(f'#!/bin/sh\nexec {sys.executable} {script} "$@"\n')
    fake_python.chmod(0o755)
    fixed_port = gpu_viewer._free_port()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpu_viewer.machine, "freest_gpu", lambda: 1)
    monkeypatch.setattr(gpu_viewer, "render_readiness", ready)

    viewers = gpu_viewer.GpuViewers(
        demo, python=str(fake_python), host="127.0.0.1", viewer_port=fixed_port
    )
    try:
        viewers.start(RUN_ID, kind="viewer")
        deadline = time.time() + 10
        while viewers.status()["state"] != "running" and time.time() < deadline:
            time.sleep(0.1)
        status = viewers.status()
        assert status["state"] == "running"
        assert status["host"] == "127.0.0.1"
        assert status["port"] == fixed_port
        assert status["url"] == f"http://127.0.0.1:{fixed_port}/"
        assert env_dump.read_text(encoding="utf-8") == f"127.0.0.1:{fixed_port}:1"
    finally:
        viewers.stop()
