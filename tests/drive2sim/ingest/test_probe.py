"""Kiểm tra bộ quét tự động ``probe_folder`` và luồng chuyển ``ingest_custom``."""

import json
import struct
import zlib
from pathlib import Path

import pytest

from drive2sim.core import files
from drive2sim.core.schema import Manifest, ValidationReport
from drive2sim.engine.readiness import assess_scene_readiness
from drive2sim.engine.workdir import Workdir
from drive2sim.ingest.custom import CustomOptions, ingest_custom
from drive2sim.ingest.drivestudio import IngestError
from drive2sim.ingest.probe import build_folder_tree, probe_folder
from drive2sim.ingest.readers.geometry import identity_se3


def _png(width: int = 64, height: int = 48) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    row = bytes([0]) + b"\x30\x50\x70" * width
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def test_probe_and_auto_ingest_unstructured_with_pcd_and_boxes(tmp_path: Path) -> None:
    raw = tmp_path / "vinfast_trip01"
    (raw / "cam_front").mkdir(parents=True)
    (raw / "cam_side").mkdir(parents=True)
    (raw / "lidar_top").mkdir(parents=True)
    (raw / "calib").mkdir(parents=True)

    for frame in range(3):
        (raw / "cam_front" / f"{frame:04d}.png").write_bytes(_png(64, 48))
        (raw / "cam_side" / f"{frame:04d}.png").write_bytes(_png(64, 48))
        (raw / "lidar_top" / f"{frame:04d}.pcd").write_text(
            "FIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
            "WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n"
            "0.0 0.0 8.0 0.5\n1.0 0.0 10.0 0.8\n",
            encoding="utf-8",
        )

    (raw / "calib" / "cameras.json").write_text(
        json.dumps(
            {
                "cam_front": {
                    "model": "opencv_pinhole",
                    "fx": 40.0,
                    "fy": 40.0,
                    "cx": 32.0,
                    "cy": 24.0,
                    "convention": "opencv",
                    "camera_to_ego": identity_se3(),
                },
                "cam_side": {
                    "model": "opencv_fisheye",
                    "fx": 30.0,
                    "fy": 30.0,
                    "cx": 32.0,
                    "cy": 24.0,
                    "k1": 0.0,
                    "k2": 0.0,
                    "k3": 0.0,
                    "k4": 0.0,
                    "convention": "opencv",
                    "camera_to_ego": identity_se3(),
                },
            }
        ),
        encoding="utf-8",
    )
    (raw / "ego_traj.txt").write_text(
        "1700000000.0 0.0 0.0 0.0 0 0 0 1\n"
        "1700000000.1 1.0 0.0 0.0 0 0 0 1\n"
        "1700000000.2 2.0 0.0 0.0 0 0 0 1\n",
        encoding="utf-8",
    )
    (raw / "boxes.json").write_text(
        json.dumps(
            [
                {
                    "frame": 0,
                    "track_id": "car_1",
                    "class_name": "Car",
                    "center": [0.0, 0.0, 12.0],
                    "size": [4.5, 2.0, 1.5],
                    "yaw": 0.0,
                }
            ]
        ),
        encoding="utf-8",
    )

    report = probe_folder(raw)
    assert report.kind == "unstructured"
    assert report.status == "ready"
    assert report.confidence == "high"
    assert report.has_lidar is True
    assert report.has_cuboids is True
    assert report.num_frames == 3
    assert any("cam_front" in line for line in report.tree)
    by_method = {m["approach_id"]: m for m in report.method_readiness}
    assert by_method["pvg"]["status"] in ("ready", "ready_with_warnings")
    assert by_method["omnire"]["status"] in ("ready", "ready_with_warnings")

    workdir = Workdir(tmp_path / "work")
    scene_dir = ingest_custom(raw, workdir, "trip01", probe=report)
    manifest = files.load(scene_dir / "manifest.yaml", Manifest)
    val = files.load(scene_dir / "reports" / "validation.json", ValidationReport)
    assert manifest.available.lidar is True
    assert manifest.available.cuboids == "gt"
    assert val.summary.errors == 0


def test_probe_camera_only_ambiguity_then_confirm_enables_mcgs(tmp_path: Path) -> None:
    raw = tmp_path / "stereo_cam_only"
    for cam in ("left", "right"):
        (raw / cam).mkdir(parents=True)
        for frame in range(3):
            (raw / cam / f"{frame:03d}.png").write_bytes(_png(64, 48))
    (raw / "calib").mkdir()
    for cam in ("left", "right"):
        (raw / "calib" / f"{cam}_intr.txt").write_text("40 40 32 24\n", encoding="utf-8")
        # Ma trận 4x4 trần không ghi nhãn chiều/trục -> cần xác nhận
        (raw / "calib" / f"{cam}_ext.txt").write_text(
            "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n", encoding="utf-8"
        )
    (raw / "poses.txt").write_text(
        "1 0 0 0 0 1 0 0 0 0 1 0\n1 0 0 1 0 1 0 0 0 0 1 0\n1 0 0 2 0 1 0 0 0 0 1 0\n",
        encoding="utf-8",
    )

    report = probe_folder(raw)
    assert report.status == "needs_confirmation"
    fields = {a.field for a in report.ambiguities}
    assert {"extrinsics_direction", "coordinate_convention"} <= fields

    workdir = Workdir(tmp_path / "work")
    with pytest.raises(IngestError, match="xác nhận quy ước"):
        ingest_custom(raw, workdir, "stereo01", probe=report)

    scene_dir = ingest_custom(
        raw,
        workdir,
        "stereo01",
        options=CustomOptions(extrinsics_direction="cam_to_ego", coordinate_convention="opencv"),
        probe=report,
    )
    manifest = files.load(scene_dir / "manifest.yaml", Manifest)
    val = files.load(scene_dir / "reports" / "validation.json", ValidationReport)
    assert val.summary.errors == 0
    by_method = {m["approach_id"]: m for m in assess_scene_readiness(manifest, val)}
    assert by_method["mcgs"]["status"] in ("ready", "ready_with_warnings")
    assert by_method["pvg"]["status"] == "blocked"


def test_probe_lidar_self_verifies_unlabeled_extrinsics(tmp_path: Path) -> None:
    raw = tmp_path / "lidar_verify"
    (raw / "front").mkdir(parents=True)
    (raw / "lidar").mkdir(parents=True)
    (raw / "calib").mkdir(parents=True)
    for frame in range(2):
        (raw / "front" / f"{frame:03d}.png").write_bytes(_png(64, 48))
        # 20 điểm LiDAR nằm dọc +X (trục trước FLU) ở x=5..24m, y=0, z=0
        buf = b"".join(struct.pack("<4f", 5.0 + i, 0.0, 0.0, 0.5) for i in range(20))
        (raw / "lidar" / f"{frame:03d}.bin").write_bytes(buf)
    (raw / "calib" / "front_intr.txt").write_text("40 40 32 24\n", encoding="utf-8")
    # Extrinsics đặt camera cách gốc 1.5m về trước và xoay 90° quanh Z (không ghi nhãn):
    # với điểm LiDAR nằm dọc +Y (trước camera khi ego_to_cam + flu), chỉ 1 tổ hợp khớp rõ rệt.
    (raw / "calib" / "front_ext.txt").write_text(
        "0 -1 0 1.5\n1 0 0 0.0\n0 0 1 1.2\n0 0 0 1\n", encoding="utf-8"
    )
    (raw / "poses.txt").write_text(
        "1 0 0 0 0 1 0 0 0 0 1 0\n1 0 0 1 0 1 0 0 0 0 1 0\n", encoding="utf-8"
    )

    # Điểm LiDAR nằm theo hướng camera nhìn (trong ego: +Y từ 5..24m, x=1.5, z=1.2)
    for frame in range(2):
        buf = b"".join(struct.pack("<4f", 1.5, 5.0 + i, 1.2, 0.5) for i in range(20))
        (raw / "lidar" / f"{frame:03d}.bin").write_bytes(buf)

    report = probe_folder(raw)
    assert report.status == "ready"
    assert any("chiếu LiDAR" in n for n in report.notes)
    assert report.matched_cameras[0].extrinsics.direction == "cam_to_ego"
    assert report.matched_cameras[0].extrinsics.convention == "flu"


def test_probe_insufficient_video_and_gps_reports_clear_tree_and_errors(tmp_path: Path) -> None:
    raw = tmp_path / "raw_video_only"
    raw.mkdir()
    (raw / "drive.mp4").write_bytes(b"fake mp4")
    (raw / "gps.csv").write_text("timestamp,lat,lon\n1,21.0,105.8\n2,21.1,105.9\n")

    tree = build_folder_tree(raw)
    assert tree[0] == "raw_video_only/"

    report = probe_folder(raw)
    assert report.status == "insufficient"
    assert any("ảnh camera" in m for m in report.missing)
    assert any("GPS" in e for e in report.errors)
    assert any(g.role == "container_unsupported" for g in report.groups)


def test_probe_natural_sort_shared_images_and_mid_frame_corruption(tmp_path: Path) -> None:
    # 1. Tên file không đệm số 0 (frame_1..frame_12) phải sắp tự nhiên, không đảo frame_10
    s_nat = tmp_path / "nat"
    (s_nat / "cam0").mkdir(parents=True)
    for f in range(1, 13):
        (s_nat / "cam0" / f"frame_{f}.png").write_bytes(_png(64, 48))
    (s_nat / "calib.json").write_text(
        json.dumps(
            {
                "cam0": {
                    "model": "ideal_pinhole",
                    "fx": 40,
                    "fy": 40,
                    "cx": 32,
                    "cy": 24,
                    "convention": "opencv",
                    "camera_to_ego": identity_se3(),
                }
            }
        ),
        encoding="utf-8",
    )
    (s_nat / "poses.txt").write_text(
        "".join(f"1 0 0 {f}.0 0 1 0 0 0 0 1 0\n" for f in range(12)), encoding="utf-8"
    )
    rep_nat = probe_folder(s_nat)
    assert [p.name for p in rep_nat.matched_cameras[0].image_files[:4]] == [
        "frame_1.png",
        "frame_2.png",
        "frame_3.png",
        "frame_4.png",
    ]
    # Ảnh hỏng ở khung 5 giữa chuỗi phải bị bắt ngay lúc probe
    (s_nat / "cam0" / "frame_5.png").write_bytes(b"corrupt")
    rep_bad = probe_folder(s_nat)
    assert any("frame_5.png" in err for err in rep_bad.errors)

    # 2. Thư mục images/ dùng chung nhiều camera (cam_front_000.png, cam_rear_000.png) tự tách đúng
    s_shared = tmp_path / "shared"
    (s_shared / "images").mkdir(parents=True)
    for f in range(4):
        (s_shared / "images" / f"cam_front_{f:03d}.png").write_bytes(_png(64, 48))
        (s_shared / "images" / f"cam_rear_{f:03d}.png").write_bytes(_png(64, 48))
    (s_shared / "calib.json").write_text(
        json.dumps(
            {
                "cam_front": {
                    "model": "ideal_pinhole",
                    "fx": 40,
                    "fy": 40,
                    "cx": 32,
                    "cy": 24,
                    "convention": "opencv",
                    "camera_to_ego": identity_se3(),
                },
                "cam_rear": {
                    "model": "ideal_pinhole",
                    "fx": 40,
                    "fy": 40,
                    "cx": 32,
                    "cy": 24,
                    "convention": "opencv",
                    "camera_to_ego": identity_se3(),
                },
            }
        ),
        encoding="utf-8",
    )
    (s_shared / "poses.txt").write_text(
        "".join(f"1 0 0 {f}.0 0 1 0 0 0 0 1 0\n" for f in range(4)), encoding="utf-8"
    )
    rep_shared = probe_folder(s_shared)
    assert rep_shared.status == "ready"
    assert rep_shared.cameras == ["cam_front", "cam_rear"]
    assert rep_shared.num_frames == 4


def test_probe_aligns_dropped_lidar_frame_and_writer_rejects_corrupt_image(
    tmp_path: Path,
) -> None:
    # 1. Rớt khung LiDAR 002 -> tự đồng bộ theo chỉ số, giữ đúng 000, 001, 003, 004 (không lệch!)
    raw = tmp_path / "dropped_lidar"
    (raw / "front").mkdir(parents=True)
    (raw / "lidar").mkdir(parents=True)
    (raw / "ego_pose").mkdir(parents=True)
    for f in range(5):
        (raw / "front" / f"{f:03d}.png").write_bytes(_png(64, 48))
        (raw / "ego_pose" / f"{f:03d}.txt").write_text(
            f"1 0 0 {float(f)}\n0 1 0 0\n0 0 1 0\n0 0 0 1\n", encoding="utf-8"
        )
        if f != 2:
            buf = b"".join(struct.pack("<4f", 0.0, 0.0, 5.0 + f, 0.5) for _ in range(5))
            (raw / "lidar" / f"{f:03d}.bin").write_bytes(buf)
    (raw / "calib.json").write_text(
        json.dumps(
            {
                "front": {
                    "model": "ideal_pinhole",
                    "fx": 40,
                    "fy": 40,
                    "cx": 32,
                    "cy": 24,
                    "convention": "opencv",
                    "camera_to_ego": identity_se3(),
                }
            }
        ),
        encoding="utf-8",
    )

    rep = probe_folder(raw)
    assert rep.status == "ready"
    assert rep.num_frames == 4
    assert [p.stem for p in rep.matched_cameras[0].image_files] == ["000", "001", "003", "004"]
    assert [p.stem for p in rep.lidar_files] == ["000", "001", "003", "004"]
    assert any("đồng bộ" in n for n in rep.notes)

    # 2. Nếu ảnh cuối bị hỏng trước lúc ghi, write_custom_scene phải chặn tuyệt đối 100%
    (raw / "front" / "004.png").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="ảnh bị hỏng"):
        ingest_custom(raw, Workdir(tmp_path / "work"), "dropped", probe=rep)


def test_probe_aligns_nearest_neighbor_unix_timestamps(tmp_path: Path) -> None:
    raw = tmp_path / "ts_sync"
    (raw / "front").mkdir(parents=True)
    (raw / "lidar").mkdir(parents=True)
    base_ms = 1_700_000_000_000
    for f in range(5):
        (raw / "front" / f"{base_ms + f * 100}.png").write_bytes(_png(64, 48))
        # LiDAR lệch +10ms và rớt khung f=2
        if f != 2:
            buf = b"".join(struct.pack("<4f", 0.0, 0.0, 6.0 + f, 0.5) for _ in range(5))
            (raw / "lidar" / f"{base_ms + f * 100 + 10}.bin").write_bytes(buf)
    (raw / "calib.json").write_text(
        json.dumps(
            {
                "front": {
                    "model": "ideal_pinhole",
                    "fx": 40,
                    "fy": 40,
                    "cx": 32,
                    "cy": 24,
                    "convention": "opencv",
                    "camera_to_ego": identity_se3(),
                }
            }
        ),
        encoding="utf-8",
    )
    (raw / "ego_traj.txt").write_text(
        "".join(f"{(base_ms + f * 100) / 1000.0:.3f} {float(f)} 0 0 0 0 0 1\n" for f in range(5)),
        encoding="utf-8",
    )

    rep = probe_folder(raw)
    assert rep.status == "ready"
    assert rep.num_frames == 4
    assert [p.stem for p in rep.lidar_files] == [str(base_ms + f * 100 + 10) for f in (0, 1, 3, 4)]
    assert any("mốc thời gian gần nhất" in n for n in rep.notes)
