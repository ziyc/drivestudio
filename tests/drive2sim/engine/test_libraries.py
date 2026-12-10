"""Kiểm tra quét lại, import lỗi và xác nhận thư viện sau khi bộ cài kết thúc.

Các phép thử dùng worker và script nhỏ, không tải model hay cài package thật.
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from drive2sim.engine import libraries
from drive2sim.engine.env_install import InstallFlow
from drive2sim.engine.registry import StageRegistry
from drive2sim.engine.workdir import Workdir
from drive2sim.studio.api.app import create_app


@pytest.fixture(autouse=True)
def clear_probe_cache() -> None:
    libraries.clear_checks()
    yield
    libraries.clear_checks()


def test_import_probe_rejects_module_that_exists_but_cannot_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "broken_dependency.py").write_text("raise ImportError('missing CUDA extension')")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    result = libraries._import_status(sys.executable, ["broken_dependency"])
    assert result["status"] == "missing"
    assert "missing CUDA extension" in result["found"]


def test_explicit_rescan_discards_import_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert libraries._import_status(sys.executable, ["new_dependency"])["status"] == "missing"
    (tmp_path / "new_dependency.py").write_text("ready = True")
    assert libraries._import_status(sys.executable, ["new_dependency"])["status"] == "missing"
    libraries.clear_checks()
    assert libraries._import_status(sys.executable, ["new_dependency"])["status"] == "ok"


def test_model_config_without_weights_and_processor_is_not_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = pytest.importorskip("huggingface_hub")
    config = tmp_path / "config.json"
    config.write_text("{}")
    monkeypatch.setattr(
        hub,
        "try_to_load_from_cache",
        lambda repo, name: str(tmp_path / name) if (tmp_path / name).exists() else None,
    )
    assert not libraries._hf_cached("test/model")
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    assert not libraries._hf_cached("test/model")
    (tmp_path / "preprocessor_config.json").write_text("{}")
    assert libraries._hf_cached("test/model")


@pytest.mark.parametrize("ready_after_install", [False, True])
def test_queue_verifies_the_item_after_a_successful_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ready_after_install: bool
) -> None:
    calls = 0

    def status(item: dict) -> dict:
        nonlocal calls
        calls += 1
        return {
            "status": "ok" if ready_after_install and calls > 1 else "missing",
            "found": "checkpoint absent",
        }

    monkeypatch.setattr(libraries, "item_status", status)
    monkeypatch.setattr(
        libraries,
        "install_plan",
        lambda *args: ("command", [sys.executable, "-c", "pass"]),
    )
    monkeypatch.setattr(libraries, "remove_stray_packages", lambda: [])
    flow = InstallFlow(tmp_path)
    flow.start_all(["sdk-kitti"])
    result = flow.wait()["all"]
    assert result["state"] == ("succeeded" if ready_after_install else "failed")
    assert result["items"][0]["result"] == ("installed" if ready_after_install else "failed")
    if not ready_after_install:
        assert "checkpoint absent" in result["items"][0]["reason"]


def test_skipped_dependency_does_not_report_queue_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(libraries, "item_status", lambda item: {"status": "missing"})
    flow = InstallFlow(tmp_path)
    flow.start_all(["renderers"])
    result = flow.wait()["all"]
    assert result["state"] == "failed"
    assert result["items"][0]["result"] == "skipped"


def test_refresh_query_reaches_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requested = []

    def catalog(refresh: bool = False, workdir_root: object = None) -> dict:
        requested.append(refresh)
        return {"groups": [], "items": []}

    monkeypatch.setattr(libraries, "catalog", catalog)
    app = create_app(Workdir(tmp_path), registry=StageRegistry(), frontend_dir=None)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/api/libraries").status_code == 200
        assert client.get("/api/libraries?refresh=true").status_code == 200
    assert requested == [False, True]


def test_optional_features_are_visible_with_explicit_install_methods() -> None:
    for item_id in ("env-mcgs", "env-sam2", "slam", "autolabel", "autolabel-camera", "smpl-model"):
        assert item_id in libraries.BY_ID
    assert libraries.install_plan("env-mcgs") == ("env", "mcgs", 1)
    assert libraries.install_plan("env-sam2") == ("env", "sam2", 1)
    assert "env-mcgs" not in libraries.bulk_ids()
    assert "env-sam2" not in libraries.bulk_ids()


def test_direct_environment_install_checks_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "install.sh"
    script.write_text("#!/bin/bash\nexit 0\n")
    flow = InstallFlow(tmp_path / "logs")
    monkeypatch.setattr(flow, "preflight", lambda env: script)
    monkeypatch.setattr(libraries, "remove_stray_packages", lambda: [])
    monkeypatch.setattr(
        libraries, "item_status", lambda item: {"status": "missing", "found": "missing weight"}
    )
    flow.start("main")
    result = flow.wait()
    assert result["state"] == "failed"
    assert "missing weight" in result["log"]


def test_preflight_rejects_too_little_disk_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from drive2sim.engine import env_install

    script = tmp_path / "envs" / "install_main.sh"
    script.parent.mkdir()
    script.write_text("#!/bin/bash\nexit 0\n")
    monkeypatch.setattr(env_install.shutil, "disk_usage", lambda path: SimpleNamespace(free=1024))
    flow = InstallFlow(tmp_path / "logs", repo=tmp_path, python_version=(3, 10), gpus=lambda: [1])
    with pytest.raises(ValueError, match="2 GB"):
        flow.preflight("main")


def test_direct_command_does_not_keep_the_previous_queue_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(libraries, "item_status", lambda item: {"status": "ok"})
    monkeypatch.setattr(libraries, "remove_stray_packages", lambda: [])
    flow = InstallFlow(tmp_path)
    flow.start_all(["sdk-kitti"])
    assert flow.wait()["all"]["state"] == "succeeded"
    flow.start_command("test", [sys.executable, "-c", "pass"])
    assert flow.wait()["all"] is None
