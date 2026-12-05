"""Kiểm tra script chuyển dữ liệu tự thu ``convert_custom_scene.py`` từ đầu tới cuối.

Sinh một cảnh ``custom`` gồm đủ bốn mô hình camera (``opencv_pinhole``, ``ideal_pinhole``,
``opencv_fisheye``, ``ftheta``), LiDAR và mask thân xe qua giao diện ``--spec``, rồi kiểm tra:
- chuẩn hoá ``ego_pose`` về gốc khung đầu, sinh ``manifest.yaml`` và ``validation.json`` 0 lỗi;
- ``resolve`` và ``build_command`` của PVG chọn ``standard``, khớp ``downscale_when_loading``,
  chặn ``3dgs`` trên cảnh fisheye/ftheta và chặn OmniRe khi chưa có ``instances/``;
- từ chối đầu vào sai (mốc thời gian không tăng, sai số phần tử intrinsics);
- khi có PyTorch (``make test-gpu``), ``StandardPixelSource`` nạp trực tiếp cảnh vừa xuất.
"""

import json
import struct
import zlib
from pathlib import Path

import pytest

from drive2sim.core import files
from drive2sim.core.schema import Manifest, Split
from drive2sim.engine.approaches import load_approach
from drive2sim.engine.registry import load_builtin_stages
from drive2sim.engine.resolve import BlockedError, resolve
from drive2sim.ingest.validate import validate_scene
from drive2sim.scripts.convert_custom_scene import convert_from_spec, main
from drive2sim.stages.train.drivestudio import TrainDrivestudioParams, build_command


def _make_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Tạo ảnh PNG RGB tối giản bằng stdlib (không cần Pillow hay NumPy)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    row = bytes([0]) + bytes(rgb) * width
    raw = zlib.compress(row * height)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


def _make_spec(raw_dir: Path, width: int = 32, height: int = 24) -> Path:
    """Ghi ảnh, mask mẫu và file ``scene_spec.json`` cho cảnh 4 mô hình camera + LiDAR."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    img_paths = []
    for frame in range(2):
        row_imgs = []
        for cam in range(4):
            path = raw_dir / f"{frame:03d}_{cam}.png"
            path.write_bytes(_make_png(width, height, (80 + frame * 30, 120, 160)))
            row_imgs.append(path.name)
        img_paths.append(row_imgs)
    mask_path = raw_dir / "front_mask.png"
    mask_path.write_bytes(_make_png(width, height, (0, 0, 0)))

    eye = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    spec = {
        "scene_id": "custom_demo-01",
        "sequence_id": "demo-01",
        "lidar_id": "LIDAR_TOP",
        "cameras": [
            {
                "camera_id": "front_pinhole",
                "model": "opencv_pinhole",
                "intrinsics": [28.0, 28.0, width / 2.0, height / 2.0, 0, 0, 0, 0, 0],
                "camera_to_ego": eye,
                "ego_mask": mask_path.name,
            },
            {
                "camera_id": "front_ideal",
                "model": "ideal_pinhole",
                "intrinsics": [28.0, 28.0, width / 2.0, height / 2.0],
                "camera_to_ego": eye,
            },
            {
                "camera_id": "side_fisheye",
                "model": "opencv_fisheye",
                "intrinsics": [20.0, 20.0, width / 2.0, height / 2.0, 0.0, 0.0, 0.0, 0.0],
                "camera_to_ego": eye,
                "max_angle": 1.3,
            },
            {
                "camera_id": "side_ftheta",
                "model": "ftheta",
                "intrinsics": {
                    "resolution": [width, height],
                    "principal_point": [width / 2.0, height / 2.0],
                    "reference_poly": "PIXELDIST_TO_ANGLE",
                    "pixeldist_to_angle_poly": [0.0, 1.0 / 24.0, 0.0, 0.0, 0.0, 0.0],
                    "angle_to_pixeldist_poly": [0.0, 24.0, 0.0, 0.0, 0.0, 0.0],
                    "max_angle": 1.2,
                    "linear_cde": [1.0, 0.0, 0.0],
                },
                "camera_to_ego": eye,
            },
        ],
        "frames": [
            {
                "timestamp_us": 1_000_000,
                "ego_to_world": [[1, 0, 0, 10.0], [0, 1, 0, -5.0], [0, 0, 1, 0.0], [0, 0, 0, 1]],
                "images": img_paths[0],
                "lidar_points": [[0.0, 0.0, 5.0, 0.5], [1.0, 0.0, 5.0, 0.8]],
            },
            {
                "timestamp_us": 1_100_000,
                "ego_to_world": [[1, 0, 0, 11.5], [0, 1, 0, -5.0], [0, 0, 1, 0.0], [0, 0, 0, 1]],
                "images": img_paths[1],
                "lidar_points": [[0.0, 0.0, 5.0, 0.5], [1.0, 0.0, 5.0, 0.8]],
            },
        ],
    }
    spec_path = raw_dir / "scene_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return spec_path


def test_convert_custom_scene_end_to_end_cli_validate_and_resolve(tmp_path: Path) -> None:
    spec_path = _make_spec(tmp_path / "raw")
    workdir = tmp_path / "work"
    exit_code = main(["--spec", str(spec_path), "--workdir", str(workdir)])
    assert exit_code == 0

    scene_dir = workdir / "data" / "custom_demo-01"
    manifest = files.load(scene_dir / "manifest.yaml", Manifest)
    assert manifest.source.dataset == "custom"
    assert manifest.track == "fisheye"
    assert manifest.available.lidar is True
    assert [c.model for c in manifest.cameras] == [
        "opencv_pinhole",
        "ideal_pinhole",
        "opencv_fisheye",
        "ftheta",
    ]
    assert (scene_dir / "intrinsics" / "3.json").is_file()
    assert (scene_dir / "ego_masks" / "front_pinhole.png").is_file()

    # Frame 0 pose normalized to identity; frame 1 shifted by +1.5m on X
    pose0 = [
        [float(v) for v in line.split()]
        for line in (scene_dir / "ego_pose" / "000.txt").read_text().splitlines()
    ]
    pose1 = [
        [float(v) for v in line.split()]
        for line in (scene_dir / "ego_pose" / "001.txt").read_text().splitlines()
    ]
    assert pose0[0][3] == pytest.approx(0.0, abs=1e-9)
    assert pose1[0][3] == pytest.approx(1.5, abs=1e-9)

    report = validate_scene(scene_dir, manifest)
    assert report.summary.errors == 0

    load_builtin_stages()
    split = Split.model_validate(
        {
            "schema_version": "d2s-split/0.2",
            "split_id": "every2_all4",
            "scene_id": manifest.scene_id,
            "strategy": "every_nth_frame:2",
            "frame_range": [0, 1],
            "cameras": [c.camera_id for c in manifest.cameras],
            "train": [[1, c.camera_id] for c in manifest.cameras],
            "test": [[0, c.camera_id] for c in manifest.cameras],
        }
    )
    pvg = load_approach("pvg")
    with pytest.raises(BlockedError):
        resolve(pvg, manifest, split, option_values={"renderer": "3dgs"})
    plan = resolve(pvg, manifest, split, option_values={"renderer": "3dgut", "campose": False})
    assert "train.drivestudio" in [s.stage_id for s in plan.stages]

    # Cảnh tối giản không có instances/ -> OmniRe bị chặn đúng lý do thiếu box 3D
    omnire = load_approach("omnire")
    with pytest.raises(BlockedError, match="box 3D"):
        resolve(omnire, manifest, split, option_values={"renderer": "3dgut", "campose": False})

    cmd = build_command(
        TrainDrivestudioParams(method="pvg", renderer="3dgut"),
        split,
        manifest,
        tmp_path / "view",
        tmp_path / "out",
    )
    assert "dataset=standard" in cmd
    assert "data.pixel_source.downscale_when_loading=[2,2,2,2]" in cmd


def test_convert_from_spec_rejects_bad_timestamps_and_intrinsics(tmp_path: Path) -> None:
    spec_path = _make_spec(tmp_path / "raw")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["frames"][1]["timestamp_us"] = spec["frames"][0]["timestamp_us"]
    bad_ts = tmp_path / "raw" / "bad_ts.json"
    bad_ts.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="tăng ngặt"):
        convert_from_spec(bad_ts, tmp_path / "w1")

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["cameras"][2]["intrinsics"] = [1.0, 2.0, 3.0]
    bad_intr = tmp_path / "raw" / "bad_intr.json"
    bad_intr.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="opencv_fisheye"):
        convert_from_spec(bad_intr, tmp_path / "w2")


def test_standard_pixel_source_loads_converted_custom_scene(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    omegaconf = pytest.importorskip("omegaconf")
    pytest.importorskip("PIL")

    from drive2sim.recon.data.loaders.standard import StandardPixelSource

    spec_path = _make_spec(tmp_path / "raw", width=64, height=48)
    scene_dir, _, report = convert_from_spec(spec_path, tmp_path / "work")
    assert report.summary.errors == 0

    cfg = omegaconf.OmegaConf.create(
        {
            "cameras": [0, 1, 2, 3],
            "downscale": 1,
            "downscale_when_loading": [2, 2, 2, 2],
            "undistort": False,
            "test_image_stride": 0,
            "load_sky_mask": False,
            "load_dynamic_mask": False,
            "load_objects": False,
            "load_smpl": False,
            "sampler": {"buffer_downscale": 1, "buffer_ratio": 0.0, "start_enhance_weight": 1},
        }
    )
    loaded = StandardPixelSource("standard", cfg, str(scene_dir), 0, 2)
    assert [loaded.camera_data[i].camera_model for i in range(4)] == [
        "pinhole",
        "pinhole",
        "fisheye",
        "ftheta",
    ]
    pts = torch.tensor([[0.0, 0.0, 5.0]], dtype=torch.float32)
    for i in range(4):
        image, info = loaded.camera_data[i].get_image(0)
        assert image["pixels"].shape == (24, 32, 3)
        assert info["height"] == 24
        _, depth, valid = loaded.camera_data[i].project_points(pts, 0)
        assert valid.all()
        assert torch.allclose(depth, torch.tensor([5.0]), atol=1e-4)
