"""Dựng ``scene.usdz`` cho CARLA từ gói xem trước: quỹ đạo, ống kính, mốc, độ cao rig, vật."""

import json
import math
import shutil
import zipfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from drive2sim.recon.tools.spz import write_spz  # noqa: E402
from drive2sim.sim import carla_package, carla_scene  # noqa: E402

FRAMES = 4
GROUND_BELOW_CAMERA = 1.6  # m


def camera_pose(frame: int) -> list[float]:
    """Camera OpenCV nhìn theo +x của world (z world lên), đi 2 m mỗi khung, cao 1,6 m."""
    pose = np.eye(4)
    pose[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)  # cột: x, y, z cam
    pose[:3, 3] = [2.0 * frame, 0.0, GROUND_BELOW_CAMERA]
    return pose.reshape(-1).tolist()


def write_package(root: Path, lens: bool = True, timeline: bool = True) -> Path:
    """Gói 0.3 nhỏ: mặt đường z = 0 trước xe, camera pinhole và mắt cá, một xe đỗ."""
    package = root / "export.preview"
    package.mkdir(parents=True)
    rng = np.random.default_rng(0)
    road = np.c_[rng.uniform(0, 30, 4000), rng.uniform(-3, 3, 4000), np.zeros(4000)]
    n = len(road)
    write_spz(
        {
            "means": road,
            "scales": np.full((n, 3), math.log(0.05)),
            "quats": np.tile([1.0, 0, 0, 0], (n, 1)),
            "f_dc": np.zeros((n, 3)),
            "f_rest": np.zeros((n, 0)),
            "opac": np.full((n, 1), 2.0),
        },
        str(package / "background.spz"),
    )
    k = [500.0, 0, 320, 0, 500, 240, 0, 0, 1]
    pinhole = {"name": "front", "width": 640, "height": 480}
    fisheye = {"name": "fish", "width": 640, "height": 480}
    if lens:
        pinhole["model"] = "opencv_pinhole"
        fisheye.update(model="opencv_fisheye", distortion={"k1": 0.1, "k2": 0, "k3": 0, "k4": 0})
    cameras = []
    for camera in (fisheye, pinhole):  # mắt cá đứng trước: rig vẫn phải gắn ở camera pinhole
        camera.update(c2w=[camera_pose(f) for f in range(FRAMES)], K=[k] * FRAMES)
        cameras.append(camera)
    (package / "cameras.json").write_text(json.dumps({"cameras": cameras}))
    parked = np.eye(4)
    parked[:3, 3] = [15.0, 4.0, 0.8]
    boxes = [
        {
            "track_id": "RigidNodes_0",
            "node": "RigidNodes",
            "size": [4.5, 1.8, 1.6],
            "T_object_world": [parked.reshape(-1).tolist()] * (FRAMES - 1) + [None],
        }
    ]
    (package / "boxes.json").write_text(json.dumps({"boxes": boxes}))
    preview = {
        "schema_version": "d2s-preview/0.3",
        "source_run": "runs/x",
        "sh_degree": 0,
        "splat_format": "spz",
        "render_mode": "ut",
        "near_plane": 0.1,
        "far_plane": 1e10,
        "antialiased": False,
        "timeline": "timeline.json" if timeline else None,
        "boxes": "boxes.json",
    }
    if timeline:
        stamps = [5_000_000 + 100_000 * f for f in range(FRAMES)]
        (package / "timeline.json").write_text(json.dumps({"timestamps_us": stamps}))
    (package / "preview.json").write_text(json.dumps(preview))
    return package


def test_package_parts_rebuild_rig_lens_ground_and_objects(tmp_path: Path) -> None:
    parts = carla_package.package_parts(write_package(tmp_path), "scene-x")
    assert parts["stamps_us"][0] == 5_000_000 and len(parts["stamps_us"]) == FRAMES
    # rig FLU ở camera pinhole: x tới trước theo +x world, gốc ở camera
    assert np.allclose(parts["rig_world"][1][:3, 3], [2.0, 0.0, GROUND_BELOW_CAMERA])
    assert np.allclose(parts["rig_world"][0][:3, 0], [1.0, 0.0, 0.0])
    assert parts["rig_height"] == pytest.approx(GROUND_BELOW_CAMERA, abs=0.05)
    assert parts["rig_height_source"] == "gaussians"
    assert set(parts["cameras"]) == {"front", "fish"}
    _, exact, _ = parts["cameras"]["fish"]
    assert exact["model"] == "fisheye" and exact["radial"][0] == pytest.approx(0.1)
    assert parts["track_counts"] == {"automobile": 1}


def test_package_usdz_is_readable_by_the_server_files(tmp_path: Path) -> None:
    out = tmp_path / "scene.usdz"
    stats = carla_package.write_package_usdz(write_package(tmp_path), out, "scene-x")
    assert stats["cameras"] == 2 and stats["poses"] == FRAMES
    with zipfile.ZipFile(out) as z:
        cameras = json.loads(z.read(carla_scene.CAMERAS_FILE))["cameras"]
        info = json.loads(z.read("data_info.json"))
    assert set(cameras) == {"front", "fish"} and info["sequence_id"] == "scene-x"


def test_package_without_lens_or_timeline(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="xuất lại gói"):
        carla_package.package_parts(write_package(tmp_path / "a", lens=False), "s")
    parts = carla_package.package_parts(write_package(tmp_path / "b", timeline=False), "s")
    assert parts["stamps_us"] == [0, 100_000, 200_000, 300_000]  # mốc giả 10 Hz như renderer


def test_package_3dgs_keeps_only_pinhole(tmp_path: Path) -> None:
    package = write_package(tmp_path)
    preview = json.loads((package / "preview.json").read_text())
    preview["render_mode"] = "default"
    (package / "preview.json").write_text(json.dumps(preview))
    parts = carla_package.package_parts(package, "s", rig_height=1.5, objects=False)
    assert set(parts["cameras"]) == {"front"} and "fish" in parts["skipped"]
    assert parts["rig_height_source"] == "param" and parts["tracks"] is None


def test_package_marks_cars_with_gaussians_controllable(tmp_path: Path) -> None:
    package = write_package(tmp_path)
    flags = carla_package.package_parts(package, "s")["tracks"]["dummy_chunk_id"]["tracks_data"]
    assert flags["tracks_flags"] == [[]]  # gói không có Gaussian của xe: CARLA không gửi pose
    preview = json.loads((package / "preview.json").read_text())
    preview["rigid_actors"] = ["rigid_0000"]  # tên xe trong gói của track RigidNodes_0
    (package / "preview.json").write_text(json.dumps(preview))
    (package / "actors").mkdir()
    shutil.copyfile(package / "background.spz", package / "actors/rigid_0000.spz")
    boxes = json.loads((package / "boxes.json").read_text())["boxes"]
    (package / "actor_poses.json").write_text(
        json.dumps(
            {
                "track_ids": ["rigid_0000"],
                "T_object_world": [[pose] for pose in boxes[0]["T_object_world"]],
            }
        )
    )
    flags = carla_package.package_parts(package, "s")["tracks"]["dummy_chunk_id"]["tracks_data"]
    assert flags["tracks_flags"] == [["CONTROLLABLE"]]
