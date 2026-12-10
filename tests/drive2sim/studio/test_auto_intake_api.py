"""Kiểm tra Studio API cho Auto-Intake (``/api/sources/inspect``, ``ingest``) và ``readiness``."""

import json
import struct
import time
import zlib
from pathlib import Path

from fastapi.testclient import TestClient

from drive2sim.engine.workdir import Workdir
from drive2sim.ingest.readers.geometry import identity_se3
from drive2sim.studio.api.app import create_app


def _png(width: int = 64, height: int = 48) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    row = bytes([0]) + b"\x40\x60\x80" * width
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def _wait_job(client: TestClient, job_id: str) -> dict:
    """Chờ ingest kết thúc, kể cả lần đầu nạp thư viện trong môi trường GPU.

    Args:
        client: Client của API đang kiểm tra.
        job_id: Định danh job ingest đã được API nhận.

    Returns:
        Trạng thái cuối của job, gồm cả lỗi để nơi gọi kiểm tra.

    Raises:
        AssertionError: Nếu job chưa kết thúc trong 30 giây.
    """
    deadline = time.monotonic() + 30
    # Nạp thư viện lần đầu đã đo mất hơn 5 giây; giới hạn cũ 4 giây báo lỗi giả.
    while time.monotonic() < deadline:
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] in ("succeeded", "failed", "cancelled"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish in time: {data}")


def test_studio_auto_intake_inspect_ingest_and_scene_readiness(tmp_path: Path) -> None:
    raw = tmp_path / "studio_custom_seq"
    (raw / "cam_l").mkdir(parents=True)
    (raw / "cam_r").mkdir(parents=True)
    for cam in ("cam_l", "cam_r"):
        for i in range(3):
            (raw / cam / f"{i:03d}.png").write_bytes(_png(64, 48))
    (raw / "calib").mkdir()
    for cam in ("cam_l", "cam_r"):
        (raw / "calib" / f"{cam}_k.txt").write_text("40 40 32 24\n", encoding="utf-8")
        (raw / "calib" / f"{cam}_t.txt").write_text(
            "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n", encoding="utf-8"
        )
    (raw / "poses.txt").write_text(
        "1 0 0 0 0 1 0 0 0 0 1 0\n1 0 0 1 0 1 0 0 0 0 1 0\n1 0 0 2 0 1 0 0 0 0 1 0\n",
        encoding="utf-8",
    )

    workdir = Workdir(tmp_path / "work")
    client = TestClient(create_app(workdir, frontend_dir=None), base_url="http://127.0.0.1")

    res = client.post("/api/sources/inspect", json={"path": str(raw)})
    assert res.status_code == 200
    inspected = res.json()
    assert inspected["dataset"] == "custom"
    assert inspected["ingest_supported"] is True
    assert inspected["probe"]["status"] == "needs_confirmation"
    assert inspected["probe"]["tree"]
    assert inspected["probe"]["groups"]
    assert inspected["probe"]["ambiguities"]
    assert inspected["probe"]["method_readiness"]

    # Gửi ingest thiếu xác nhận quy ước -> 400
    bad = client.post(
        "/api/sources/ingest",
        json={"path": str(raw), "source_type": "custom", "sequence": "studio_custom_seq"},
    )
    assert bad.status_code == 400

    # Gửi kèm lựa chọn giải mơ hồ -> 202 -> succeeded
    ok = client.post(
        "/api/sources/ingest",
        json={
            "path": str(raw),
            "source_type": "custom",
            "sequence": "studio_custom_seq",
            "extrinsics_direction": "cam_to_ego",
            "coordinate_convention": "opencv",
        },
    )
    assert ok.status_code == 202
    job = _wait_job(client, ok.json()["job_id"])
    assert job["status"] == "succeeded", job
    scene_id = job["result"]

    detail = client.get(f"/api/scenes/{scene_id}").json()
    assert detail["readiness"]
    by_method = {m["approach_id"]: m for m in detail["readiness"]}
    assert by_method["mcgs"]["status"] in ("ready", "ready_with_warnings")
    assert by_method["pvg"]["status"] == "blocked"

    val = client.post(f"/api/scenes/{scene_id}/validate").json()
    assert val["summary"]["errors"] == 0
    assert val["readiness"]

    # Kiểm tra nhanh trường hợp sẵn sàng 1 bước (không mơ hồ)
    ready_raw = tmp_path / "ready_one_step"
    (ready_raw / "front").mkdir(parents=True)
    for i in range(2):
        (ready_raw / "front" / f"{i:03d}.png").write_bytes(_png(64, 48))
    (ready_raw / "calib.json").write_text(
        json.dumps(
            {
                "front": {
                    "model": "ideal_pinhole",
                    "fx": 40.0,
                    "fy": 40.0,
                    "cx": 32.0,
                    "cy": 24.0,
                    "convention": "opencv",
                    "camera_to_ego": identity_se3(),
                }
            }
        ),
        encoding="utf-8",
    )
    (ready_raw / "poses.txt").write_text(
        "1 0 0 0 0 1 0 0 0 0 1 0\n1 0 0 1 0 1 0 0 0 0 1 0\n", encoding="utf-8"
    )
    r2 = client.post("/api/sources/inspect", json={"path": str(ready_raw)}).json()
    assert r2["probe"]["status"] == "ready"
