"""Kiểm tra các phép kiểm tra nội dung và chất lượng mới trong ``validate_scene``."""

import json
import struct
import zlib
from pathlib import Path

from drive2sim.core.schema import SCHEMA_VERSIONS, Manifest
from drive2sim.ingest.validate import validate_scene


def _png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    row = bytes([0]) + b"\x20\x40\x60" * width
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def _eye(tx: float = 0.0) -> str:
    return f"1 0 0 {tx}\n0 1 0 0\n0 0 1 0\n0 0 0 1\n"


def _make_static_scene(
    root: Path,
    num_frames: int = 5,
    with_lidar: bool = True,
    with_pose: bool = True,
) -> tuple[Path, Manifest]:
    for name in ("images", "intrinsics", "extrinsics"):
        (root / name).mkdir(parents=True, exist_ok=True)
    if with_pose:
        (root / "ego_pose").mkdir(parents=True, exist_ok=True)
    if with_lidar:
        (root / "lidar").mkdir(parents=True, exist_ok=True)

    (root / "intrinsics" / "0.txt").write_text("500 500 16 12 0 0 0 0 0\n", encoding="utf-8")
    (root / "extrinsics" / "0.txt").write_text(_eye(), encoding="utf-8")
    for frame in range(num_frames):
        (root / "images" / f"{frame:03d}_0.png").write_bytes(_png(32, 24))
        if with_pose:
            (root / "ego_pose" / f"{frame:03d}.txt").write_text(
                _eye(frame * 1.0), encoding="utf-8"
            )
        if with_lidar:
            (root / "lidar" / f"{frame:03d}.bin").write_bytes(b"\0" * 32)
    (root / "timestamps.txt").write_text(
        "".join(f"{1_000_000 + i * 100_000}\n" for i in range(num_frames)), encoding="utf-8"
    )
    manifest = Manifest.model_validate(
        {
            "schema_version": SCHEMA_VERSIONS["manifest"],
            "scene_id": "custom_check-01",
            "source": {
                "dataset": "custom",
                "sequence_id": "check-01",
                "converter": "custom",
                "converter_version": "0.1.0",
            },
            "track": "pinhole",
            "cameras": [
                {
                    "camera_id": "front",
                    "model": "opencv_pinhole",
                    "resolution": [32, 24],
                    "shutter": "GLOBAL",
                }
            ],
            "lidars": ["LIDAR"] if with_lidar else [],
            "timeline": {"reference_sensor": "front", "num_frames": num_frames},
            "available": {"lidar": with_lidar, "cuboids": "none", "egocar_mask": False},
        }
    )
    return root, manifest


def test_validate_catches_invalid_calib_pose_lidar_and_mid_frame_image(tmp_path: Path) -> None:
    scene_dir, manifest = _make_static_scene(tmp_path / "scene")
    assert validate_scene(scene_dir, manifest).summary.errors == 0

    # Hỏng ảnh ở khung giữa
    (scene_dir / "images" / "002_0.png").write_bytes(b"corrupt")
    # Intrinsics tiêu cự âm
    (scene_dir / "intrinsics" / "0.txt").write_text("-10 500 16 12\n", encoding="utf-8")
    # Extrinsics không phải SE(3)
    (scene_dir / "extrinsics" / "0.txt").write_text("2 0 0 0\n0 2 0 0\n0 0 2 0\n0 0 0 1\n")
    # LiDAR không chia hết 16 byte
    (scene_dir / "lidar" / "001.bin").write_bytes(b"\0" * 10)
    # Pose có NaN
    (scene_dir / "ego_pose" / "003.txt").write_text("nan 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n")

    report = validate_scene(scene_dir, manifest)
    ids = {c.check_id for c in report.checks if c.severity == "error"}
    assert {
        "images.unreadable",
        "calib.intrinsics_invalid",
        "calib.extrinsics_invalid",
        "lidar.invalid",
        "pose.invalid",
    } <= ids


def test_validate_flags_missing_ego_pose_for_static_extrinsics(tmp_path: Path) -> None:
    scene_dir, manifest = _make_static_scene(tmp_path / "no_pose", with_pose=False)
    report = validate_scene(scene_dir, manifest)
    assert any(c.check_id == "pose.missing" and c.severity == "error" for c in report.checks)


def test_validate_runs_camera_tilt_even_without_lidar(tmp_path: Path) -> None:
    scene_dir, manifest = _make_static_scene(tmp_path / "cam_only", with_lidar=False)
    (scene_dir / "reports").mkdir()
    (scene_dir / "reports" / "rig.json").write_text(
        json.dumps({"cameras": [{"camera_id": "front", "tilt_deg": 92.0}]}), encoding="utf-8"
    )
    report = validate_scene(scene_dir, manifest)
    assert any(c.check_id == "projection.camera_tilt" for c in report.checks)


def test_validate_warns_on_pose_jump_and_timestamp_jitter(tmp_path: Path) -> None:
    scene_dir, manifest = _make_static_scene(tmp_path / "jumpy", num_frames=6)
    # Nhảy 50m tại khung 4
    (scene_dir / "ego_pose" / "004.txt").write_text(_eye(54.0), encoding="utf-8")
    (scene_dir / "ego_pose" / "005.txt").write_text(_eye(55.0), encoding="utf-8")
    # Rơi khung tại mốc 3 (dt = 1s so với trung vị 0.1s)
    (scene_dir / "timestamps.txt").write_text(
        "1000000\n1100000\n1200000\n2200000\n2300000\n2400000\n", encoding="utf-8"
    )
    report = validate_scene(scene_dir, manifest)
    warn_ids = {c.check_id for c in report.checks if c.severity == "warning"}
    assert "quality.pose_jump" in warn_ids
    assert "quality.timestamp_jitter" in warn_ids


def _as_dataset(manifest: Manifest, dataset: str) -> Manifest:
    source = manifest.source.model_copy(update={"dataset": dataset})
    return manifest.model_copy(update={"source": source})


def test_validate_lidar_size_follows_dataset_point_layout(tmp_path: Path) -> None:
    # Waymo của DriveStudio ghi 14 float32 mỗi điểm (56 byte), không phải 4 (loaders/waymo.py)
    scene_dir, manifest = _make_static_scene(tmp_path / "waymo")
    waymo = _as_dataset(manifest, "waymo")
    for frame in range(5):
        (scene_dir / "lidar" / f"{frame:03d}.bin").write_bytes(b"\0" * 56 * 3)
    checks = validate_scene(scene_dir, waymo).checks
    assert not [c for c in checks if c.check_id == "lidar.invalid"]

    # 32 byte chia hết cho 16 nhưng không chia hết cho 56: hỏng với Waymo
    (scene_dir / "lidar" / "002.bin").write_bytes(b"\0" * 32)
    bad = [c for c in validate_scene(scene_dir, waymo).checks if c.check_id == "lidar.invalid"]
    assert bad and "56 byte" in bad[0].message
