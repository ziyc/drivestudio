"""Kiểm tra việc SLAM nền của Studio và nối pose kết quả vào probe trước ingest."""

from collections.abc import Callable
from pathlib import Path
from typing import Optional

import pytest
from fastapi.testclient import TestClient

from drive2sim.engine.workdir import Workdir
from drive2sim.slam import SlamParams
from drive2sim.studio.api.app import create_app
from tests.drive2sim.slam.test_slam import pose, source


def test_source_slam_api_runs_background_and_returns_pose_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = source(tmp_path)

    def run(
        raw_dir: Path,
        out_dir: Path,
        camera: Optional[str],
        params: SlamParams,
        role_overrides: Optional[dict],
        progress: Optional[Callable],
    ) -> dict:
        assert raw_dir == raw
        assert params.camera_height == 1.7
        assert params.scale == "camera_height"
        assert out_dir.parent.name == "uploads"
        out_dir.mkdir(parents=True)
        path = out_dir / "poses.txt"
        path.write_text(
            "\n".join(" ".join(str(v) for row in pose(i)[:3] for v in row) for i in range(4))
        )
        return {"poses_file": str(path)}

    monkeypatch.setattr("drive2sim.slam.runner.run_slam", run)
    app = create_app(Workdir(tmp_path / "work"), frontend_dir=None)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/api/sources/slam", json={"path": str(raw), "camera_height": 1.7})
        assert response.status_code == 202
        app.state.studio.jobs.wait_idle()
        job = client.get("/api/jobs/" + response.json()["job_id"]).json()
        assert job["status"] == "succeeded", job
        inspected = client.post(
            "/api/sources/inspect",
            json={
                "path": str(raw),
                "role_overrides": {"ego_pose": job["result"]},
            },
        ).json()
        checklist = inspected["probe"]["checklist"]
        assert next(row for row in checklist if row["role"] == "ego_pose")["status"] == "ok"
        assert (
            client.post("/api/sources/slam", json={"path": str(raw / "missing")}).status_code
            == 404
        )
        assert (
            client.post(
                "/api/sources/slam", json={"path": str(raw), "camera_height": 0}
            ).status_code
            == 400
        )
