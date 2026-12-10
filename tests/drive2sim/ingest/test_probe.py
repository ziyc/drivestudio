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
from drive2sim.ingest.probe import ProbeReport, build_folder_tree, probe_folder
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


def test_probe_12_item_checklist_and_role_overrides_unlock_methods(tmp_path: Path) -> None:
    raw = tmp_path / "raw_cam_only"
    (raw / "cam_front").mkdir(parents=True)
    for f in range(3):
        (raw / "cam_front" / f"{f:03d}.png").write_bytes(_png(64, 48))
    (raw / "calib.json").write_text(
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
                }
            }
        ),
        encoding="utf-8",
    )
    (raw / "poses.txt").write_text(
        "".join(f"1 0 0 {f}.0 0 1 0 0 0 0 1 0\n" for f in range(3)),
        encoding="utf-8",
    )

    # 1. Ban đầu: đủ 12 mục checklist, thiếu lidar & instances kèm auto_hint rõ tính năng
    base = probe_folder(raw)
    assert base.status == "ready"
    assert len(base.checklist) == 12
    by_role = {item.role: item for item in base.checklist}
    assert by_role["images"].status == "ok"
    assert by_role["intrinsics"].status == "ok"
    assert by_role["ego_pose"].status == "ok"
    assert by_role["lidar"].status == "missing"
    assert by_role["lidar"].auto_hint and "init.depth" in by_role["lidar"].auto_hint
    assert by_role["instances"].status == "missing"
    assert by_role["instances"].auto_hint and "prep.autolabel" in by_role["instances"].auto_hint
    assert by_role["road"].status == "missing"
    assert by_role["road"].auto_hint and "prep.road" in by_role["road"].auto_hint
    base_methods = {m["approach_id"]: m["status"] for m in base.method_readiness}
    assert base_methods["omnire"] == "blocked"
    assert base_methods["pvg"] == "blocked"

    # 2. Chọn file sai định dạng cho instances → báo invalid, không nối vào cảnh
    bad_file = tmp_path / "not_boxes.txt"
    bad_file.write_text("hello world\n", encoding="utf-8")
    bad_rep = probe_folder(raw, role_overrides={"instances": str(bad_file)})
    bad_by_role = {item.role: item for item in bad_rep.checklist}
    assert bad_by_role["instances"].status == "invalid"
    assert bad_by_role["instances"].overridden is True
    assert bad_rep.has_cuboids is False

    # 3. Chọn đúng thư mục LiDAR và file boxes.json nằm ngoài thư mục nguồn → ok & mở khoá method
    ext_lidar = tmp_path / "external_lidar"
    ext_lidar.mkdir()
    for f in range(3):
        buf = b"".join(struct.pack("<4f", 0.0, 0.0, 8.0 + f, 0.5) for _ in range(8))
        (ext_lidar / f"{f:03d}.bin").write_bytes(buf)
    ext_boxes = tmp_path / "external_boxes.json"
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
    overrides = {"lidar": str(ext_lidar), "instances": str(ext_boxes)}
    fixed = probe_folder(raw, role_overrides=overrides)
    fixed_by_role = {item.role: item for item in fixed.checklist}
    assert fixed_by_role["lidar"].status == "ok"
    assert fixed_by_role["lidar"].overridden is True
    assert fixed_by_role["instances"].status == "ok"
    assert fixed_by_role["instances"].overridden is True
    assert fixed.has_lidar is True
    assert fixed.has_cuboids is True
    fixed_methods = {m["approach_id"]: m["status"] for m in fixed.method_readiness}
    assert fixed_methods["pvg"] in ("ready", "ready_with_warnings")
    assert fixed_methods["omnire"] in ("ready", "ready_with_warnings")

    # 4. Ingest với role_overrides thực sự ghi LiDAR và box 3D vào cảnh chuẩn
    workdir = Workdir(tmp_path / "work")
    scene_dir = ingest_custom(
        raw, workdir, "overridden01", options=CustomOptions(role_overrides=overrides)
    )
    manifest = files.load(scene_dir / "manifest.yaml", Manifest)
    val = files.load(scene_dir / "reports" / "validation.json", ValidationReport)
    assert manifest.available.lidar is True
    assert manifest.available.cuboids == "gt"
    assert val.summary.errors == 0


def _single_camera_raw(raw: Path, frames: int = 3) -> None:
    """Nguồn tự do 1 camera: ảnh ``cam_front/``, ``calib.json`` và ``poses.txt`` (KITTI)."""
    (raw / "cam_front").mkdir(parents=True)
    for f in range(frames):
        (raw / "cam_front" / f"{f:03d}.png").write_bytes(_png(64, 48))
    (raw / "calib.json").write_text(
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
                }
            }
        ),
        encoding="utf-8",
    )
    (raw / "poses.txt").write_text(
        "".join(f"1 0 0 {f}.0 0 1 0 0 0 0 1 0\n" for f in range(frames)), encoding="utf-8"
    )


def _boxes_json(path: Path) -> Path:
    path.write_text(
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
    return path


def test_canonical_source_applies_supported_overrides_and_rejects_others(tmp_path: Path) -> None:
    import shutil

    # Dựng một cảnh có box 3D, rồi dùng chính thư mục cảnh đó (bỏ instances/) làm nguồn chuẩn.
    raw = tmp_path / "raw"
    _single_camera_raw(raw)
    boxes = _boxes_json(tmp_path / "boxes.json")
    work = Workdir(tmp_path / "work")
    labelled = ingest_custom(
        raw, work, "labelled", options=CustomOptions(role_overrides={"instances": str(boxes)})
    )
    canonical = tmp_path / "canonical_src"
    shutil.copytree(labelled, canonical, ignore=shutil.ignore_patterns("instances", "reports"))
    (canonical / "sky_masks").mkdir()
    (canonical / "sky_masks" / "000_0.png").write_bytes(_png(64, 48))
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    (downloads / "smpl.pkl").write_bytes(b"smpl")
    (downloads / "unrelated.bin").write_bytes(b"0" * 1024)
    road = tmp_path / "map.xodr"
    road.write_text("<OpenDRIVE/>", encoding="utf-8")

    base = probe_folder(canonical)
    assert base.kind == "canonical"

    def omnire_box_blocked(report: ProbeReport) -> bool:
        omnire = next(m for m in report.method_readiness if m["approach_id"] == "omnire")
        return any("box" in reason for reason in omnire["reasons"])

    assert omnire_box_blocked(base)

    overrides = {
        "instances": str(labelled / "instances"),
        "road": str(road),
        "smpl": str(downloads / "smpl.pkl"),
        "intrinsics": str(raw / "calib.json"),
    }
    rep = probe_folder(canonical, role_overrides=overrides)  # trước đây: ValidationError
    by_role = {item.role: item for item in rep.checklist}
    assert by_role["instances"].status == "ok"
    assert by_role["sky_masks"].status == "ok"
    # Bố cục chuẩn tự định nghĩa calib: lựa chọn intrinsics không áp dụng, báo rõ và ẩn nút chọn.
    assert by_role["intrinsics"].status == "invalid"
    assert by_role["intrinsics"].can_override is False
    assert by_role["lidar"].can_override is False
    assert not omnire_box_blocked(rep)

    json_rep = probe_folder(canonical, role_overrides={"instances": str(boxes)})
    assert {i.role: i for i in json_rep.checklist}["instances"].status == "invalid"
    assert json_rep.has_cuboids is False

    scene = ingest_custom(
        canonical,
        Workdir(tmp_path / "work2"),
        "canon",
        options=CustomOptions(role_overrides=overrides),
    )
    assert (scene / "instances" / "instances_info.json").is_file()
    assert (scene / "sky_masks" / "000_0.png").is_file()
    assert (scene / "road" / "map.xodr").is_file()
    assert sorted(p.name for p in (scene / "humanpose").iterdir()) == ["smpl.pkl"]
    assert files.load(scene / "manifest.yaml", Manifest).available.cuboids == "gt"


def test_unstructured_masks_are_renamed_to_canonical_frames(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _single_camera_raw(raw)
    (raw / "sky_masks" / "cam_front").mkdir(parents=True)
    for f in range(3):
        (raw / "sky_masks" / "cam_front" / f"{f:03d}.png").write_bytes(_png(64, 48))
    (raw / "dynamic_masks" / "human" / "cam_front").mkdir(parents=True)
    (raw / "dynamic_masks" / "human" / "cam_front" / "001.png").write_bytes(_png(64, 48))

    rep = probe_folder(raw)
    by_role = {item.role: item for item in rep.checklist}
    assert by_role["sky_masks"].status == "ok" and "khớp 3" in by_role["sky_masks"].detail
    assert by_role["dynamic_masks"].status == "ok"

    scene = ingest_custom(raw, Workdir(tmp_path / "work"), "masks")
    assert sorted(p.name for p in (scene / "sky_masks").iterdir()) == [
        "000_0.png",
        "001_0.png",
        "002_0.png",
    ]
    assert (scene / "dynamic_masks" / "human" / "001_0.png").is_file()

    # Tên mask không khớp ảnh nào: báo invalid và không chép vào cảnh.
    bad = tmp_path / "bad_masks"
    bad.mkdir()
    (bad / "random.png").write_bytes(_png(64, 48))
    raw2 = tmp_path / "raw2"
    _single_camera_raw(raw2)
    rep2 = probe_folder(raw2, role_overrides={"sky_masks": str(bad)})
    assert {i.role: i for i in rep2.checklist}["sky_masks"].status == "invalid"
    assert rep2.sky_masks_dir is None
    scene2 = ingest_custom(
        raw2,
        Workdir(tmp_path / "work2"),
        "nomasks",
        options=CustomOptions(role_overrides={"sky_masks": str(bad)}),
    )
    assert not (scene2 / "sky_masks").exists()


def test_box_projection_wins_over_existing_dynamic_masks(tmp_path: Path) -> None:
    # Như DriveStudio: có box 3D thì mask vật động chiếu từ box, mask có sẵn bị bỏ qua (có báo).
    raw = tmp_path / "raw"
    _single_camera_raw(raw)
    own = tmp_path / "own_dynamic"
    (own / "all").mkdir(parents=True)
    (own / "all" / "000_0.png").write_bytes(_png(64, 48))
    overrides = {"instances": str(_boxes_json(tmp_path / "boxes.json")), "dynamic_masks": str(own)}
    rep = probe_folder(raw, role_overrides=overrides)
    item = {i.role: i for i in rep.checklist}["dynamic_masks"]
    assert item.status == "ok" and "chiếu từ box" in item.detail and "bỏ qua" in item.detail
    assert rep.dynamic_masks_dir is None
    scene = ingest_custom(
        raw, Workdir(tmp_path / "work"), "boxwins", options=CustomOptions(role_overrides=overrides)
    )
    projected = scene / "dynamic_masks" / "all" / "000_0.png"
    assert (
        projected.is_file() and projected.read_bytes() != (own / "all" / "000_0.png").read_bytes()
    )


def test_nuscenes_layout_canonical_is_rejected_with_guidance(tmp_path: Path) -> None:
    # Bố cục nuScenes đã chuyển đổi: extrinsics theo từng khung, lidar_pose/, không có ego_pose/.
    # Loader standard (kế thừa KITTI) cần extrinsics/<camera>.txt và ego_pose/ nên chặn ngay.
    src = tmp_path / "nusc"
    for name in ("images", "intrinsics", "extrinsics", "lidar_pose"):
        (src / name).mkdir(parents=True)
    (src / "intrinsics" / "0.txt").write_text("40 40 32 24 0 0 0 0 0\n", encoding="utf-8")
    matrix = "".join(" ".join(str(v) for v in row) + "\n" for row in identity_se3())
    for f in range(2):
        (src / "images" / f"{f:03d}_0.png").write_bytes(_png(64, 48))
        (src / "extrinsics" / f"{f:03d}_0.txt").write_text(matrix, encoding="utf-8")
        (src / "lidar_pose" / f"{f:03d}.txt").write_text(matrix, encoding="utf-8")
    rep = probe_folder(src)
    assert rep.kind == "canonical" and rep.status == "insufficient"
    assert any("ego_pose" in m for m in rep.missing)
    assert any("extrinsics" in m for m in rep.missing)
    assert any("nuscenes" in n for n in rep.notes)
    by_role = {i.role: i for i in rep.checklist}
    assert by_role["ego_pose"].status == "invalid" and by_role["ego_pose"].path == "lidar_pose"
    assert by_role["extrinsics"].status == "invalid"
    with pytest.raises(IngestError):
        ingest_custom(src, Workdir(tmp_path / "work"), "nusc")


def test_override_validation_rejects_unknown_roles_and_fake_road_maps(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _single_camera_raw(raw)
    with pytest.raises(ValueError, match="bogus"):
        probe_folder(raw, role_overrides={"bogus": str(raw)})

    fake = tmp_path / "fake.json"
    fake.write_text('{"hello": 1}', encoding="utf-8")
    geo = tmp_path / "lanes.geojson"
    geo.write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
    not_xodr = tmp_path / "x.xodr"
    not_xodr.write_text("hello", encoding="utf-8")
    statuses = {
        name: {i.role: i for i in probe_folder(raw, role_overrides={"road": str(p)}).checklist}[
            "road"
        ].status
        for name, p in (("fake", fake), ("geo", geo), ("not_xodr", not_xodr))
    }
    assert statuses == {"fake": "invalid", "geo": "ok", "not_xodr": "invalid"}

    # Gợi ý có khoá i18n để Studio hiện đúng ngôn ngữ.
    road = {i.role: i for i in probe_folder(raw).checklist}["road"]
    assert road.auto_hint_key == "ingest.probe.hint.road"
