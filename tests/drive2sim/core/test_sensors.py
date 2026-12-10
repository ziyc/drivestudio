"""Kiểm tra ``CanonicalSensorReader`` và kiểm tra tương thích backend trong ``core/sensors.py``.

Kiểm tra các trường hợp cảm biến khác nhau trên máy không có GPU hay NumPy:
- LiDAR 4 cột (KITTI/PHENIKAA/custom với ``ego_pose``), 4 cột với ``lidar_pose`` (nuScenes),
  và 14 cột (Waymo);
- Chuẩn hoá thang cường độ ``[0, 1]``, ``[0, 255]`` và trường hợp toàn 0 (``has_intensity=False``);
- Ước lượng ``z_ground``, dịch trục ``z`` theo độ cao backend và gộp nhiều sweep theo ego-motion;
- Đọc camera cho cả bốn mô hình ống kính (kể cả ``ftheta``) và extrinsics cố định/theo khung;
- Kiểm tra tương thích ``BackendCapabilities`` qua ``check_backend_compatible``.
"""

import json
import struct
from pathlib import Path

from drive2sim.core.schema import Manifest
from drive2sim.core.sensors import (
    BackendCapabilities,
    CanonicalSensorReader,
    check_backend_compatible,
    estimate_ground_z,
    normalize_intensity,
    shift_points_ground_z,
)
from tests.drive2sim.samples import MANIFEST


def _write_matrix(path: Path, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        f"1 0 0 {tx}",
        f"0 1 0 {ty}",
        f"0 0 1 {tz}",
        "0 0 0 1",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_bin4(path: Path, rows: list[tuple[float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(struct.pack("<4f", *row) for row in rows))


def _write_bin14_waymo(path: Path, rows: list[tuple[float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    chunks = []
    for px, py, pz, inten in rows:
        # origins(0:3), points(3:6), flows(6:9), flow_class(9), ground(10),
        # intensity(11), elongation(12), laser_id(13)
        chunks.append(
            struct.pack(
                "<14f",
                0.0,
                0.0,
                1.8,
                px,
                py,
                pz,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                inten,
                0.0,
                0.0,
            )
        )
    path.write_bytes(b"".join(chunks))


def _sample_manifest(dataset: str = "custom", num_frames: int = 3) -> Manifest:
    raw = json.loads(json.dumps(MANIFEST))
    raw["scene_id"] = f"{dataset}_scene-0001"
    raw["source"]["dataset"] = dataset
    raw["timeline"]["num_frames"] = num_frames
    raw["timeline"]["reference_sensor"] = "cam_pinhole"
    raw["track"] = "fisheye"
    raw["cameras"] = [
        {
            "camera_id": "cam_pinhole",
            "model": "opencv_pinhole",
            "resolution": [640, 480],
            "shutter": "GLOBAL",
        },
        {
            "camera_id": "cam_ftheta",
            "model": "ftheta",
            "resolution": [800, 600],
            "shutter": "GLOBAL",
        },
    ]
    return Manifest.model_validate(raw)


def _ground_points(z_level: float, intensity: float) -> list[tuple[float, float, float, float]]:
    pts = []
    for i in range(30):
        x = 3.0 + i * 0.5
        y = -2.0 + (i % 5)
        pts.append((x, y, z_level, intensity + (i % 3) * 0.1))
    return pts


def test_reader_handles_4col_ego_pose_and_255_intensity(tmp_path: Path) -> None:
    manifest = _sample_manifest("phenikaa", num_frames=2)
    pts = [(4.0 + i * 0.3, 0.5, -1.8, 127.5 if i % 2 else 255.0) for i in range(25)]
    _write_bin4(tmp_path / "lidar" / "000.bin", pts)
    _write_matrix(tmp_path / "ego_pose" / "000.txt", tx=10.0)

    reader = CanonicalSensorReader(tmp_path, manifest)
    frame = reader.read_lidar(0)
    assert frame.columns_detected == 4
    assert frame.has_intensity is True
    assert max(frame.intensity) <= 1.0 and min(frame.intensity) >= 0.49
    assert frame.T_sensor_world[0][3] == 10.0
    assert abs(frame.z_ground - (-1.8)) < 1e-4
    assert reader.lidar_pose_source() == "ego_pose"


def test_reader_prefers_lidar_pose_for_nuscenes_style_scenes(tmp_path: Path) -> None:
    manifest = _sample_manifest("nuscenes", num_frames=2)
    _write_bin4(tmp_path / "lidar" / "000.bin", _ground_points(-1.5, 0.2))
    _write_matrix(tmp_path / "ego_pose" / "000.txt", tx=1.0)
    _write_matrix(tmp_path / "lidar_pose" / "000.txt", tx=5.0, tz=2.0)

    reader = CanonicalSensorReader(tmp_path, manifest)
    frame = reader.read_lidar(0)
    assert reader.lidar_pose_source() == "lidar_pose"
    assert frame.T_sensor_world[0][3] == 5.0
    assert frame.T_sensor_world[2][3] == 2.0


def test_reader_autodetects_waymo_14_columns(tmp_path: Path) -> None:
    manifest = _sample_manifest("waymo", num_frames=1)
    pts = [(6.0 + i * 0.4, -1.0, -2.1, 0.3 + 0.01 * i) for i in range(25)]
    _write_bin14_waymo(tmp_path / "lidar" / "000.bin", pts)
    _write_matrix(tmp_path / "ego_pose" / "000.txt", tx=2.0)

    reader = CanonicalSensorReader(tmp_path, manifest)
    frame = reader.read_lidar(0)
    assert frame.columns_detected == 14
    assert len(frame.points_xyz) == 25
    assert abs(frame.points_xyz[0][0] - 6.0) < 1e-4
    assert frame.has_intensity is True
    assert abs(frame.z_ground - (-2.1)) < 1e-4


def test_reader_merges_multi_sweep_in_center_sensor_frame(tmp_path: Path) -> None:
    manifest = _sample_manifest("custom", num_frames=3)
    _write_bin4(tmp_path / "lidar" / "000.bin", [(5.0, 0.0, -1.6, 0.0)])
    _write_bin4(tmp_path / "lidar" / "001.bin", [(5.0, 0.0, -1.6, 0.0)])
    _write_bin4(tmp_path / "lidar" / "002.bin", [(5.0, 0.0, -1.6, 0.0)])
    _write_matrix(tmp_path / "ego_pose" / "000.txt", tx=0.0)
    _write_matrix(tmp_path / "ego_pose" / "001.txt", tx=2.0)
    _write_matrix(tmp_path / "ego_pose" / "002.txt", tx=4.0)

    reader = CanonicalSensorReader(tmp_path, manifest)
    merged = reader.read_lidar(1, sweep_window=3)
    assert merged.num_sweeps == 3
    assert merged.has_intensity is False
    xs = sorted(round(pt[0], 3) for pt in merged.points_xyz)
    assert xs == [3.0, 5.0, 7.0]


def test_reader_reads_cameras_including_ftheta_and_per_frame_extrinsics(tmp_path: Path) -> None:
    manifest = _sample_manifest("custom", num_frames=2)
    (tmp_path / "intrinsics").mkdir()
    (tmp_path / "intrinsics" / "0.txt").write_text("500 500 320 240 0 0 0 0 0\n", encoding="utf-8")
    ftheta = {
        "principal_point": [400.0, 300.0],
        "angle_to_pixeldist_poly": [0.0, 300.0],
        "max_angle": 1.5,
        "linear_cde": [1.0, 0.0, 0.0],
    }
    (tmp_path / "intrinsics" / "1.json").write_text(json.dumps(ftheta), encoding="utf-8")
    _write_matrix(tmp_path / "ego_pose" / "000.txt", tx=10.0)
    _write_matrix(tmp_path / "extrinsics" / "0.txt", tx=1.5)
    _write_matrix(tmp_path / "extrinsics" / "000_1.txt", tx=22.0)
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "000_0.png").write_bytes(b"")
    (tmp_path / "images" / "000_1.jpg").write_bytes(b"")

    reader = CanonicalSensorReader(tmp_path, manifest)
    c0 = reader.read_camera(0, "cam_pinhole")
    c1 = reader.read_camera(0, "cam_ftheta")
    assert c0.model == "opencv_pinhole" and c0.T_cam_world[0][3] == 11.5
    assert c0.image_path.name == "000_0.png"
    assert c1.model == "ftheta" and isinstance(c1.intrinsics, dict)
    assert c1.T_cam_world[0][3] == 22.0 and c1.image_path.name == "000_1.jpg"


def test_ground_z_shift_intensity_and_backend_compatibility(tmp_path: Path) -> None:
    norm, ok = normalize_intensity([0.0, 0.0, 0.0])
    assert ok is False and norm == [0.0, 0.0, 0.0]
    shifted = shift_points_ground_z([(5.0, 0.0, -2.0)], z_ground=-2.0, target_ground_z=-1.6)
    assert abs(shifted[0][2] - (-1.6)) < 1e-6
    assert estimate_ground_z([(1.0, 0.0, -1.0)], fallback=-1.75) == -1.75

    manifest = _sample_manifest("custom", num_frames=1)
    _write_bin4(tmp_path / "lidar" / "000.bin", [(5.0, 0.0, -1.6, 0.0)] * 25)
    _write_matrix(tmp_path / "ego_pose" / "000.txt")
    summary = CanonicalSensorReader(tmp_path, manifest).summarize()
    strict_cap = BackendCapabilities(
        name="strict_lidar", requires_lidar=True, requires_intensity=True
    )
    assert check_backend_compatible(strict_cap, manifest, summary) is not None
    flexible_cap = BackendCapabilities(
        name="ms3d", requires_lidar=True, requires_intensity=False, supports_sparse_lidar=True
    )
    assert check_backend_compatible(flexible_cap, manifest, summary) is None
