"""Kiểm tra API run của Studio trên thư mục làm việc thật của máy lab (test ``server``).

Chỉ chạy khi ``D2S_SERVER_TESTS=1`` (``make test-server``), chỉ gửi request ``GET`` nên không ghi
gì vào thư mục làm việc. Bắt các lỗi mà dữ liệu giả trong ``test_api.py`` không thấy, ví dụ lỗi
đã gặp ngày 08/12/2026: Studio tìm ``merged.ply`` trong khi stage ghi ``scene_nurec.ply`` nên
không run Instant NuRec nào lái thử được.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from drive2sim.engine.workdir import Workdir
from drive2sim.stages.train.nurec import MERGED_PLY
from drive2sim.studio.api.app import create_app

pytestmark = pytest.mark.server


@pytest.fixture
def runs(server_workdir: Path) -> list[dict]:
    """Danh sách run kèm ``assets`` lấy qua ``GET /api/runs?include_assets=1``."""
    app = create_app(Workdir(server_workdir), frontend_dir=None)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.get("/api/runs", params={"include_assets": 1})
    assert response.status_code == 200, response.text
    return response.json()["items"]


def _stages_dir(workdir: Path, run: dict) -> Path:
    """Thư mục ``d2s/stages`` của một run trong thư mục làm việc."""
    run_dir = Workdir(workdir).run_dir(
        run["scene_id"], run["approach"]["approach_id"], run["run_id"]
    )
    return run_dir / "d2s" / "stages"


def test_lists_every_run_with_assets(runs: list[dict]) -> None:
    assert runs, "thư mục làm việc thật phải có ít nhất một run"
    for run in runs:
        assert set(run["assets"]) >= {"preview", "ply", "video", "checkpoint", "drivable"}


def test_instant_nurec_runs_with_ply_are_drivable(server_workdir: Path, runs: list[dict]) -> None:
    nurec_runs = [
        run
        for run in runs
        if run["status"] == "succeeded"
        and any(stage["stage_id"] == "train.nurec" for stage in run["stages"])
    ]
    if not nurec_runs:
        pytest.skip("chưa có run Instant NuRec nào chạy xong")
    for run in nurec_runs:
        stages = _stages_dir(server_workdir, run)
        has_ply = any(
            (stages / stage / MERGED_PLY).is_file()
            for stage in ("train.nurec", "train.nurec_refine")
        )
        assert run["assets"]["drivable"] == has_ply, run["run_id"]


def test_failed_runs_are_never_drivable(runs: list[dict]) -> None:
    for run in runs:
        if run["status"] != "succeeded":
            assert run["assets"]["drivable"] is False, run["run_id"]


def test_run_detail_has_summary_for_scored_runs(server_workdir: Path, runs: list[dict]) -> None:
    scored = [
        run
        for run in runs
        if run["status"] == "succeeded"
        and next(_stages_dir(server_workdir, run).glob("eval.*/summary.json"), None) is not None
    ]
    if not scored:
        pytest.skip("chưa có run nào có summary.json")
    app = create_app(Workdir(server_workdir), frontend_dir=None)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        for run in scored[:5]:
            response = client.get(f"/api/runs/{run['run_id']}")
            assert response.status_code == 200, response.text
            summary = response.json()["summary"]
            assert summary is not None, run["run_id"]
            assert summary["overall"]["psnr"] > 0
