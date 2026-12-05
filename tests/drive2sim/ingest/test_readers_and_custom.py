"""Kiểm tra các bộ đọc đa định dạng (``ingest/readers/``) và ``ingest/custom.py``."""

import json
import struct
import zlib
from pathlib import Path

import pytest

from drive2sim.core import files
from drive2sim.core.schema import Manifest, ValidationReport
from drive2sim.engine.workdir import Workdir
from drive2sim.ingest.custom import ingest_canonical, ingest_colmap, ingest_nerfstudio
from drive2sim.ingest.readers.boxes import (
    looks_like_boxes_json,
    looks_like_kitti_label_dir,
    read_generic_boxes_json,
    read_kitti_labels,
    write_instances,
)
from drive2sim.ingest.readers.calib import parse_calib_file
from drive2sim.ingest.readers.geometry import (
    convert_extrinsics,
    identity_se3,
    is_se3,
    quat_to_matrix4,
)
from drive2sim.ingest.readers.pointcloud import (
    convert_pointcloud_to_bin,
    inspect_pointcloud,
    read_pointcloud_xyzi,
)
from drive2sim.ingest.readers.poses import (
    normalize_timestamps_to_us,
    parse_pose_file,
    parse_timestamps_file,
)


def _make_png(width: int = 32, height: int = 24) -> bytes:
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


def test_geometry_conventions_and_quaternions() -> None:
    eye = identity_se3()
    assert is_se3(eye)
    flu_mat = convert_extrinsics(eye, direction="cam_to_ego", convention="flu")
    assert is_se3(flu_mat)
    # Vector OpenCV +Z (0, 0, 1) phải đi vào trục trước FLU +X (1, 0, 0)
    assert flu_mat[0][2] == pytest.approx(1.0)
    assert flu_mat[1][0] == pytest.approx(-1.0)
    assert flu_mat[2][1] == pytest.approx(-1.0)

    q_wxyz = quat_to_matrix4([1.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0], order="wxyz")
    q_xyzw = quat_to_matrix4([0.0, 0.0, 0.0, 1.0], [1.0, 2.0, 3.0], order="xyzw")
    assert q_wxyz == q_xyzw


def test_pointcloud_readers_bin_pcd_ply(tmp_path: Path) -> None:
    # 5-float nuScenes style .bin
    bin5 = tmp_path / "scan5.bin"
    bin5.write_bytes(struct.pack("<5f5f", 1.0, 2.0, 3.0, 0.5, 0.0, 4.0, 5.0, 6.0, 0.8, 1.0))
    info5 = inspect_pointcloud(bin5)
    assert info5.valid and info5.fields_per_point == 5 and info5.num_points == 2
    out_bin = tmp_path / "out.bin"
    convert_pointcloud_to_bin(bin5, out_bin)
    assert out_bin.stat().st_size == 32  # 2 điểm x 4 float32

    # ASCII PCD
    pcd_ascii = tmp_path / "ascii.pcd"
    pcd_ascii.write_text(
        "# .PCD v0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\n"
        "COUNT 1 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n"
        "1.0 2.0 3.0 0.4\n4.0 5.0 6.0 0.9\n",
        encoding="utf-8",
    )
    assert inspect_pointcloud(pcd_ascii).valid
    pts = read_pointcloud_xyzi(pcd_ascii)
    assert len(pts) == 2 and pts[0][0] == pytest.approx(1.0) and pts[1][3] == pytest.approx(0.9)

    # Binary little-endian PLY
    ply_bin = tmp_path / "cloud.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float intensity\nend_header\n"
    ).encode("ascii")
    ply_bin.write_bytes(header + struct.pack("<4f4f", 10.0, 0.0, 2.0, 0.3, 12.0, 1.0, 2.0, 0.7))
    assert inspect_pointcloud(ply_bin).valid
    pts_ply = read_pointcloud_xyzi(ply_bin)
    assert len(pts_ply) == 2 and pts_ply[0][0] == pytest.approx(10.0)


def test_calib_reader_yaml_json_txt(tmp_path: Path) -> None:
    ros_yaml = tmp_path / "front.yaml"
    ros_yaml.write_text(
        "%YAML:1.0\n"
        "camera_name: front_cam\n"
        "image_width: 1280\nimage_height: 720\n"
        "distortion_model: plumb_bob\n"
        "camera_matrix:\n  rows: 3\n  cols: 3\n  data: [800, 0, 640, 0, 800, 360, 0, 0, 1]\n"
        "distortion_coefficients:\n  rows: 1\n  cols: 5\n  data: [0.01, -0.02, 0, 0, 0]\n",
        encoding="utf-8",
    )
    intr, ext = parse_calib_file(ros_yaml)
    assert len(intr) == 1 and not ext
    assert intr[0].camera_hint == "front_cam"
    assert intr[0].model == "opencv_pinhole" and intr[0].model_explicit
    assert intr[0].resolution == (1280, 720)

    ext_json = tmp_path / "rig.json"
    ext_json.write_text(
        json.dumps(
            {
                "camera_id": "front_cam",
                "convention": "flu",
                "ego_to_cam": identity_se3(),
            }
        ),
        encoding="utf-8",
    )
    _, ext2 = parse_calib_file(ext_json)
    assert len(ext2) == 1
    assert ext2[0].direction == "ego_to_cam" and ext2[0].direction_explicit
    assert ext2[0].convention == "flu" and ext2[0].convention_explicit


def test_pose_and_timestamp_readers(tmp_path: Path) -> None:
    tum = tmp_path / "traj.txt"
    tum.write_text(
        "1700000000.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n1700000000.1 1.5 0.0 0.0 0.0 0.0 0.0 1.0\n",
        encoding="utf-8",
    )
    parsed = parse_pose_file(tum)
    assert parsed is not None and parsed.format == "tum" and len(parsed.poses) == 2
    assert parsed.timestamps_us == [1700000000000000, 1700000000100000]

    gps_csv = tmp_path / "gps.csv"
    gps_csv.write_text("timestamp,lat,lon,alt\n1,21.0,105.8,10\n2,21.0001,105.8,10\n")
    gps = parse_pose_file(gps_csv)
    assert gps is not None and gps.error is not None and "GPS" in gps.error

    ts_file = tmp_path / "timestamps.txt"
    ts_file.write_text("1700000000000\n1700000000100\n1700000000200\n", encoding="utf-8")
    assert parse_timestamps_file(ts_file) == [
        1700000000000000,
        1700000000100000,
        1700000000200000,
    ]
    assert normalize_timestamps_to_us([1.0, 1.1]) == [1_000_000, 1_100_000]


def test_boxes_kitti_and_openlabel(tmp_path: Path) -> None:
    label_dir = tmp_path / "label_2"
    label_dir.mkdir()
    (label_dir / "000000.txt").write_text(
        "Car 0.0 0 -1.5 100 100 200 200 1.5 1.8 4.2 1.0 1.5 10.0 0.2\n", encoding="utf-8"
    )
    assert looks_like_kitti_label_dir(label_dir)
    boxes = read_kitti_labels(label_dir, 1, [identity_se3()], identity_se3())
    assert len(boxes) == 1 and boxes[0].class_name == "Car"

    ol_path = tmp_path / "openlabel.json"
    ol_path.write_text(
        json.dumps(
            {
                "openlabel": {
                    "objects": {"trk_1": {"type": "Car"}},
                    "frames": {
                        "0": {
                            "objects": {
                                "trk_1": {
                                    "object_data": {
                                        "cuboid": [
                                            {"val": [5.0, 0.0, 1.0, 0, 0, 0, 1, 4.5, 2.0, 1.5]}
                                        ]
                                    }
                                }
                            }
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    assert looks_like_boxes_json(ol_path)
    ol_boxes = read_generic_boxes_json(ol_path)
    assert len(ol_boxes) == 1 and ol_boxes[0].track_id == "trk_1"
    write_instances(ol_boxes, 1, tmp_path / "instances")
    assert (tmp_path / "instances" / "instances_info.json").is_file()


def test_ingest_colmap_binary_end_to_end(tmp_path: Path) -> None:
    raw = tmp_path / "colmap_scene"
    sparse = raw / "sparse" / "0"
    imgs = raw / "images"
    sparse.mkdir(parents=True)
    imgs.mkdir(parents=True)
    for name in ("000.png", "001.png"):
        (imgs / name).write_bytes(_make_png(32, 24))

    # cameras.bin: 1 camera OPENCV_FISHEYE (model_id = 5, 8 params)
    cam_bin = struct.pack("<Q", 1) + struct.pack("<IiQQ", 1, 5, 32, 24)
    cam_bin += struct.pack("<8d", 24.0, 24.0, 16.0, 12.0, 0.01, -0.01, 0.0, 0.0)
    (sparse / "cameras.bin").write_bytes(cam_bin)

    # images.bin: 2 frames
    img_bin = struct.pack("<Q", 2)
    for idx, name in enumerate(("000.png", "001.png")):
        img_bin += struct.pack("<I", idx + 1)
        img_bin += struct.pack("<4d", 1.0, 0.0, 0.0, 0.0)
        img_bin += struct.pack("<3d", float(-idx), 0.0, 0.0)
        img_bin += struct.pack("<I", 1)
        img_bin += name.encode("utf-8") + b"\x00"
        img_bin += struct.pack("<Q", 0)
    (sparse / "images.bin").write_bytes(img_bin)

    workdir = Workdir(tmp_path / "work")
    scene_dir = ingest_colmap(raw, workdir, "street-01")
    manifest = files.load(scene_dir / "manifest.yaml", Manifest)
    report = files.load(scene_dir / "reports" / "validation.json", ValidationReport)
    assert manifest.source.dataset == "colmap"
    assert manifest.cameras[0].model == "opencv_fisheye"
    assert manifest.timeline.num_frames == 2
    assert report.summary.errors == 0


def test_ingest_nerfstudio_and_canonical_end_to_end(tmp_path: Path) -> None:
    ns_dir = tmp_path / "ns_raw"
    (ns_dir / "imgs").mkdir(parents=True)
    for i in range(2):
        (ns_dir / "imgs" / f"{i:03d}.png").write_bytes(_make_png(32, 24))
    (ns_dir / "transforms.json").write_text(
        json.dumps(
            {
                "camera_model": "OPENCV",
                "fl_x": 28.0,
                "fl_y": 28.0,
                "cx": 16.0,
                "cy": 12.0,
                "w": 32,
                "h": 24,
                "frames": [
                    {
                        "file_path": "imgs/000.png",
                        "transform_matrix": identity_se3(),
                    },
                    {
                        "file_path": "imgs/001.png",
                        "transform_matrix": [
                            [1, 0, 0, 1.0],
                            [0, 1, 0, 0.0],
                            [0, 0, 1, 0.0],
                            [0, 0, 0, 1.0],
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    workdir = Workdir(tmp_path / "work")
    ns_scene = ingest_nerfstudio(ns_dir, workdir, "ns-01")
    assert (
        files.load(ns_scene / "reports" / "validation.json", ValidationReport).summary.errors == 0
    )

    # Đưa chính thư mục cảnh chuẩn vừa sinh qua ingest_canonical sang workdir khác
    workdir2 = Workdir(tmp_path / "work2")
    canon_scene = ingest_canonical(ns_scene, workdir2, "reimported")
    assert (
        files.load(canon_scene / "reports" / "validation.json", ValidationReport).summary.errors
        == 0
    )
