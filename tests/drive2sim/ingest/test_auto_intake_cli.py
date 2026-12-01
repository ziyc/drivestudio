"""Kiểm tra luồng CLI tự động: ``source inspect`` → ``scene ingest`` → ``validate/show``."""

import json
import struct
import zlib
from pathlib import Path

import pytest

from drive2sim.cli.main import main
from drive2sim.ingest.readers.geometry import identity_se3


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


def _make_ready_raw(root: Path) -> Path:
    (root / "front").mkdir(parents=True)
    (root / "lidar").mkdir(parents=True)
    for i in range(3):
        (root / "front" / f"{i:03d}.png").write_bytes(_png(64, 48))
        buf = b"".join(struct.pack("<4f", 0.0, 0.0, 6.0 + k, 0.5) for k in range(10))
        (root / "lidar" / f"{i:03d}.bin").write_bytes(buf)
    (root / "calib.json").write_text(
        json.dumps(
            {
                "front": {
                    "model": "opencv_pinhole",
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
    (root / "ego_poses.txt").write_text(
        "1 0 0 0 0 1 0 0 0 0 1 0\n1 0 0 1 0 1 0 0 0 0 1 0\n1 0 0 2 0 1 0 0 0 0 1 0\n",
        encoding="utf-8",
    )
    return root


def test_cli_one_step_auto_intake_and_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("D2S_WORKDIR", str(tmp_path / "work"))
    raw = _make_ready_raw(tmp_path / "my_car_seq")

    assert main(["source", "inspect", str(raw), "--json"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["dataset"] == "custom"
    assert inspected["ingest_supported"] is True
    assert inspected["probe"]["status"] == "ready"
    assert inspected["probe"]["tree"][0] == "my_car_seq/"
    assert inspected["probe"]["method_readiness"]

    assert main(["scene", "ingest", str(raw), "--json"]) == 0
    ingested = json.loads(capsys.readouterr().out)
    scene_id = ingested["manifest"]["scene_id"]
    assert scene_id == "custom_my_car_seq"
    assert ingested["validation"]["summary"]["errors"] == 0
    by_method = {m["approach_id"]: m for m in ingested["readiness"]}
    assert by_method["pvg"]["status"] in ("ready", "ready_with_warnings")
    assert by_method["omnire"]["status"] == "blocked"

    assert main(["scene", "validate", scene_id, "--json"]) == 0
    validated = json.loads(capsys.readouterr().out)
    assert validated["summary"]["errors"] == 0
    assert validated["readiness"]

    assert main(["scene", "show", scene_id, "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["readiness"]


def test_cli_two_step_confirmation_on_ambiguous_camera_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("D2S_WORKDIR", str(tmp_path / "work"))
    raw = tmp_path / "stereo_seq"
    for cam in ("cam_l", "cam_r"):
        (raw / cam).mkdir(parents=True)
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

    # Bước 1 thiếu xác nhận quy ước -> dừng sạch ở mã thoát 2 kèm cờ gợi ý
    assert main(["scene", "ingest", str(raw)]) == 2
    err = capsys.readouterr().err
    assert "--extrinsics-dir" in err and "--convention" in err

    # Bước 2 truyền cờ xác nhận -> chạy 1 mạch tới cảnh chuẩn + MCGS sẵn sàng
    assert (
        main(
            [
                "scene",
                "ingest",
                str(raw),
                "--extrinsics-dir",
                "cam_to_ego",
                "--convention",
                "opencv",
                "--json",
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    by_method = {m["approach_id"]: m for m in out["readiness"]}
    assert by_method["mcgs"]["status"] in ("ready", "ready_with_warnings")
