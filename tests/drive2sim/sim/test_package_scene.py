"""Cảnh từ gói xem trước cho server sensorsim: đặt xe, uốn người, trời, tia camera, nạp gói."""

import json
import math
import zipfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from drive2sim.recon.tools.spz import write_spz  # noqa: E402
from drive2sim.sim import carla_scene, package_scene  # noqa: E402
from drive2sim.sim.package_scene import (  # noqa: E402
    PackageScene,
    Splats,
    camera_rays,
    cube_lookup,
    matrix_to_quat,
    nearest_frame,
    place_rigid,
    place_skinned,
    quat_multiply,
)


def rot_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def splats(means: list) -> Splats:
    n = len(means)
    return Splats(
        means=torch.tensor(means, dtype=torch.float32),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n),
        scales=torch.full((n, 3), 0.1),
        opacities=torch.full((n,), 0.9),
        sh=torch.zeros(n, 1, 3),
    )


def test_matrix_to_quat_and_multiply() -> None:
    q = matrix_to_quat(torch.tensor(rot_z(90), dtype=torch.float32))
    assert torch.allclose(q, torch.tensor([math.sqrt(0.5), 0, 0, math.sqrt(0.5)]), atol=1e-5)
    twice = quat_multiply(q, q)  # 180° quanh z
    assert torch.allclose(twice.abs(), torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-5)
    # ma trận hơi lệch trực chuẩn (blend xương) vẫn ra quaternion đơn vị
    noisy = torch.tensor(rot_z(30) * 0.97, dtype=torch.float32)
    assert torch.isclose(matrix_to_quat(noisy).norm(), torch.tensor(1.0), atol=1e-5)


def test_place_rigid_rotates_and_translates() -> None:
    pose = np.eye(4)
    pose[:3, :3] = rot_z(90)
    pose[:3, 3] = [10.0, 0.0, 1.0]
    means, quats = place_rigid(splats([[1.0, 0.0, 0.0]]), pose)
    assert torch.allclose(means, torch.tensor([[10.0, 1.0, 1.0]]), atol=1e-5)
    assert torch.allclose(
        quats[0], torch.tensor([math.sqrt(0.5), 0, 0, math.sqrt(0.5)]), atol=1e-5
    )


def test_place_skinned_blends_bones_then_offsets() -> None:
    bones = np.zeros((package_scene.NUM_BONES, 12), dtype=np.float32)
    bones[:, [0, 4, 8]] = 1.0  # mọi xương là đơn vị
    rotation = rot_z(90)
    bones[3, :9] = rotation.T.reshape(-1)  # xương 3: 3 cột của phần xoay
    bones[3, 9:] = [0.0, 0.0, 2.0]
    skin = np.array(
        [[255 | (3 << 8), 0, 0, 0], [128 | (3 << 8), 127 | (0 << 8), 0, 0]], dtype="<u2"
    )
    offset = np.eye(4)
    offset[:3, 3] = [5.0, 0.0, 0.0]
    means, _ = place_skinned(splats([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), skin, bones, offset)
    assert torch.allclose(means[0], torch.tensor([5.0, 1.0, 2.0]), atol=1e-5)
    w = 128 / 255
    expected = w * np.array([0.0, 1.0, 2.0]) + (127 / 255) * np.array([1.0, 0.0, 0.0])
    assert torch.allclose(
        means[1], torch.tensor(expected + [5.0, 0, 0], dtype=torch.float32), atol=1e-4
    )


def test_cube_lookup_picks_face_and_side() -> None:
    size = 4
    atlas = torch.zeros(2 * size, 3 * size, 3)
    for i in range(6):  # mỗi mặt một màu đỏ = i / 10
        r, c = i // 3, i % 3
        atlas[r * size : (r + 1) * size, c * size : (c + 1) * size, 0] = i / 10
    face4 = atlas[size:, size : 2 * size]
    face4[:, size // 2 :, 2] = 1.0  # nửa phải (s lớn) của mặt +z OpenGL có màu xanh
    dirs = torch.tensor(
        [
            [1.0, 0.0, 0.0],  # world +x → OpenGL +x: mặt 0
            [0.0, 0.0, 1.0],  # world +z → OpenGL +y: mặt 2
            [0.0, 1.0, 0.0],  # world +y → OpenGL -z: mặt 5
            [0.0, -1.0, 0.0],  # world -y → OpenGL +z: mặt 4
            [0.6, -1.0, 0.0],  # mặt 4, s = (x/|z| + 1) / 2 = 0,8: nửa phải
        ]
    )
    out = cube_lookup(atlas, dirs)
    assert torch.allclose(out[:4, 0], torch.tensor([0.0, 0.2, 0.5, 0.4]), atol=1e-5)
    assert out[4, 2] == pytest.approx(1.0) and out[3, 2] < 1.0


def test_camera_rays_mask_fisheye_beyond_90_degrees() -> None:
    k = np.array([[100.0, 0, 50.0], [0, 100.0, 40.0], [0, 0, 1]])
    rays, valid = camera_rays(k, np.zeros(4), "pinhole", 100, 80, "cpu")
    assert rays.shape == (80, 100, 3) and bool(valid.all())
    expected = torch.nn.functional.normalize(torch.tensor([-0.005, -0.005, 1.0]), dim=0)
    assert torch.allclose(rays[39, 49], expected, atol=1e-5)  # tâm pixel lệch tâm ảnh nửa pixel
    # fisheye đẳng cự (hệ số 0): pixel cách tâm 100·θ ứng với góc θ; quá 90° là không hợp lệ
    rays, valid = camera_rays(k, np.zeros(4), "fisheye", 400, 80, "cpu")
    col = int(50 + 100 * 1.2 - 0.5)
    assert math.acos(float(rays[40, col, 2])) == pytest.approx(1.2, abs=0.01)
    assert bool(valid[40, col]) and not bool(valid[40, int(50 + 100 * 1.7)])


def test_nearest_frame() -> None:
    assert nearest_frame([100, 200, 300], 260) == 2
    assert nearest_frame([100, 200, 300], None) == 0
    assert nearest_frame([100, 200, 300], 10) == 0


def write_package(root: Path, frames: int = 3) -> tuple[Path, Path]:
    """Gói 0.2 nhỏ (nền 3 Gaussian, một xe có mặt 2 khung đầu) và scene.usdz cùng số khung."""
    package = root / "export.preview"
    (package / "actors").mkdir(parents=True)

    def gaussians(means: list) -> dict:
        n = len(means)
        return {
            "means": np.array(means, dtype=np.float64),
            "scales": np.full((n, 3), math.log(0.2)),
            "quats": np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
            "f_dc": np.zeros((n, 3)),
            "f_rest": np.zeros((n, 9)),
            "opac": np.full((n, 1), 2.0),
        }

    write_spz(gaussians([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), str(package / "background.spz"))
    write_spz(gaussians([[0.5, 0, 0]]), str(package / "actors" / "rigid_0000.spz"))
    pose = np.eye(4)
    pose[:3, 3] = [10.0, 0.0, 0.0]
    poses = [[pose.reshape(-1).tolist()] for _ in range(frames - 1)] + [[None]]
    (package / "actor_poses.json").write_text(
        json.dumps({"track_ids": ["rigid_0000"], "T_object_world": poses})
    )
    preview = {
        "schema_version": "d2s-preview/0.2",
        "source_run": "runs/x",
        "sh_degree": 1,
        "splat_format": "spz",
        "up_axis": "+z",
        "antialiased": False,
        "rigid_actors": ["rigid_0000"],
        "humans": [],
        "sky": None,
        "color_affine": None,
        "box_only_actors": [],
        "omitted": ["fisheye"],
    }
    (package / "preview.json").write_text(json.dumps(preview))
    usdz = root / "scene.usdz"
    with zipfile.ZipFile(usdz, "w") as z:
        z.writestr(
            carla_scene.CAMERAS_FILE,
            json.dumps({"cameras": {"front": {"resolution": [64, 48], "K": np.eye(3).tolist(),
                                              "radial": [0, 0, 0, 0], "model": "pinhole"}}}),
        )  # fmt: skip
        stamps = [1_000_000 + 100_000 * i for i in range(frames)]
        trajectory = {"T_rig_worlds": [np.eye(4).tolist()] * frames,
                      "T_rig_world_timestamps_us": stamps}  # fmt: skip
        z.writestr("rig_trajectories.json", json.dumps({"rig_trajectories": [trajectory]}))
        z.writestr("data_info.json", json.dumps({"sequence_id": "scene-x"}))
    return usdz, package


@pytest.mark.parametrize("schema", ["d2s-preview/0.2", "d2s-preview/0.4"])
def test_package_scene_places_actors_by_frame(tmp_path: Path, schema: str) -> None:
    usdz, package = write_package(tmp_path)
    preview = json.loads((package / "preview.json").read_text())
    preview["schema_version"] = schema
    (package / "preview.json").write_text(json.dumps(preview))
    scene = PackageScene(usdz, package, device="cpu")
    assert scene.scene_id == "scene-x" and list(scene.cameras) == ["front"]
    g0 = scene.gaussians_at(nearest_frame(scene.timeline_us, 1_000_000))
    assert len(g0.means) == 4
    assert torch.allclose(g0.means[-1], torch.tensor([10.5, 0.0, 0.0]), atol=1e-3)
    assert len(scene.gaussians_at(2).means) == 3  # xe vắng mặt ở khung cuối
    assert g0.sh.shape == (4, 4, 3)  # SH bậc 1: 4 hệ số


def test_same_frame_count_does_not_allow_different_timestamps(tmp_path: Path) -> None:
    usdz, package = write_package(tmp_path)
    make_pvg(package)
    stamps = json.loads((package / "timeline.json").read_text())
    stamps["timestamps_us"] = [t + 1 for t in stamps["timestamps_us"]]
    (package / "timeline.json").write_text(json.dumps(stamps))
    with pytest.raises(ValueError, match="cùng một run"):
        PackageScene(usdz, package, device="cpu")


def test_package_scene_rejects_mismatched_run(tmp_path: Path) -> None:
    usdz, package = write_package(tmp_path)
    poses = json.loads((package / "actor_poses.json").read_text())
    poses["T_object_world"].append(poses["T_object_world"][0])
    (package / "actor_poses.json").write_text(json.dumps(poses))
    with pytest.raises(ValueError, match="cùng một run"):
        PackageScene(usdz, package, device="cpu")


def test_sensorsim_sources_are_exclusive() -> None:
    from drive2sim.sim.server import sensorsim

    with pytest.raises(SystemExit):
        sensorsim.main(["--usdz", "s.usdz", "--ply", "a.ply", "--package", "p"])


def pvg_temporal(count: int, betas: list) -> dict:
    return {
        "taus": torch.zeros(count),
        "betas": torch.tensor(betas),
        "velocity": torch.tensor([[1.0, 0.0, 0.0]] * count),
        "cycle_length": 0.2,
        "time_interval": 0.02,
    }


def test_pvg_background_moves_fades_and_drops() -> None:
    temporal = pvg_temporal(2, [1.0, 0.01])
    placed = package_scene.pvg_background(splats([[0.0, 0, 0], [0.0, 0, 0]]), temporal, frame=2)
    # t = 2 · 0,02 = 0,04 s; a = 2π / 0,2; dời sin(0,04 · a) / a theo vận tốc
    a = 2 * math.pi / 0.2
    assert len(placed.means) == 1  # β = 0,01: hệ số sống exp(−8) < 0,05, bị bỏ
    assert placed.means[0, 0] == pytest.approx(math.sin(0.04 * a) / a, abs=1e-6)
    assert placed.opacities[0] == pytest.approx(0.9 * math.exp(-0.5 * 0.04**2), abs=1e-6)


def make_pvg(package: Path, frames: int = 3) -> None:
    """Đổi gói của ``write_package`` thành gói 0.3 có nền PVG và ``timeline.json``."""
    (package / "temporal").mkdir()
    np.savez(
        package / "temporal" / "background.npz",
        taus=np.zeros(3, np.float32),
        betas=np.full(3, 10.0, np.float32),
        velocity=np.tile(np.float32([0, 0, 1]), (3, 1)),
        cycle_length=np.float32(0.2),
        time_interval=np.float32(0.02),
    )
    stamps = [1_000_000 + 100_000 * i for i in range(frames)]
    (package / "timeline.json").write_text(json.dumps({"timestamps_us": stamps}))
    preview = json.loads((package / "preview.json").read_text())
    preview.update(
        schema_version="d2s-preview/0.3",
        background_motion="pvg",
        temporal={"background": "temporal/background.npz"},
        timeline="timeline.json",
        render_mode="ut",
    )
    (package / "preview.json").write_text(json.dumps(preview))


def test_package_scene_moves_pvg_background_by_frame(tmp_path: Path) -> None:
    usdz, package = write_package(tmp_path)
    make_pvg(package)
    scene = PackageScene(usdz, package, device="cpu")
    assert scene.render_mode == "ut"
    assert torch.allclose(scene.gaussians_at(0).means[:3], scene.background.means)
    lifted = scene.gaussians_at(2).means[:3, 2] - scene.background.means[:, 2]
    a = 2 * math.pi / 0.2
    assert torch.allclose(lifted, torch.full((3,), math.sin(0.04 * a) / a), atol=1e-5)


def test_package_scene_rejects_mismatched_pvg_or_timeline(tmp_path: Path) -> None:
    usdz, package = write_package(tmp_path)
    make_pvg(package, frames=5)
    with pytest.raises(ValueError, match="cùng một run"):
        PackageScene(usdz, package, device="cpu")
    stamps = {"timestamps_us": [1_000_000 + 100_000 * i for i in range(3)]}
    (package / "timeline.json").write_text(json.dumps(stamps))
    np.savez(
        package / "temporal" / "background.npz",
        taus=np.zeros(2, np.float32),
        betas=np.ones(2, np.float32),
        velocity=np.zeros((2, 3), np.float32),
        cycle_length=np.float32(0.2),
        time_interval=np.float32(0.02),
    )
    with pytest.raises(ValueError, match="xuất lại gói"):
        PackageScene(usdz, package, device="cpu")


def test_package_scene_pads_parts_with_lower_sh_degree(tmp_path: Path) -> None:
    usdz, package = write_package(tmp_path)
    # xe bậc 0 cạnh nền bậc 1 (như người SMPL bậc 1 cạnh nền bậc 3)
    write_spz(
        {
            "means": np.array([[0.5, 0.0, 0.0]]),
            "scales": np.full((1, 3), math.log(0.2)),
            "quats": np.array([[1.0, 0.0, 0.0, 0.0]]),
            "f_dc": np.ones((1, 3)),
            "f_rest": np.zeros((1, 0)),
            "opac": np.full((1, 1), 2.0),
        },
        str(package / "actors" / "rigid_0000.spz"),
    )
    scene = PackageScene(usdz, package, device="cpu")
    assert scene.sh_degree == 1
    g0 = scene.gaussians_at(0)
    assert g0.sh.shape == (4, 4, 3)
    assert torch.all(g0.sh[-1, 1:] == 0)  # hệ số thêm của xe bằng 0: vẫn vẽ bậc 0


def test_package_scene_prefers_unclamped_float_sky(tmp_path: Path) -> None:
    usdz, package = write_package(tmp_path)
    atlas = np.full((8, 12, 3), 2.5, dtype=np.float16)
    np.savez_compressed(package / "sky_cube.npz", atlas=atlas)
    preview = json.loads((package / "preview.json").read_text())
    preview.update(sky="sky_cube.jpg", sky_raw="sky_cube.npz")  # JPEG không có: không được đọc
    (package / "preview.json").write_text(json.dumps(preview))
    scene = PackageScene(usdz, package, device="cpu")
    assert scene.sky.shape == (8, 12, 3) and float(scene.sky.max()) == pytest.approx(2.5)


def test_package_scene_places_actor_at_carla_pose(tmp_path: Path) -> None:
    usdz, package = write_package(tmp_path)
    scene = PackageScene(usdz, package, device="cpu")
    pose = np.eye(4)
    pose[:3, :3] = rot_z(90)
    pose[:3, 3] = [20.0, 5.0, 0.0]
    assert package_scene.actor_id_for_track("RigidNodes_3") == "rigid_0003"
    assert package_scene.actor_id_for_track("SMPLNodes_0") is None
    g0 = scene.gaussians_at(0, {"RigidNodes_0": pose})  # tên track của scene.usdz
    # Gaussian của xe ở (0,5; 0; 0) trong hệ xe → xoay 90° quanh z rồi dời
    assert torch.allclose(g0.means[-1], torch.tensor([20.0, 5.5, 0.0]), atol=1e-3)
    # khung 2 bản ghi không có xe, nhưng CARLA đang giữ actor: vẫn vẽ ở pose được gửi
    assert len(scene.gaussians_at(2, {"rigid_0000": pose}).means) == 4
    assert len(scene.gaussians_at(2, {"không_có": pose}).means) == 3
    assert scene._object_offsets[0] == 1  # chỉ khung có bản ghi mới đo độ lệch


def test_usdz_tracks_mark_controllable_and_read_back(tmp_path: Path) -> None:
    from drive2sim.sim.server import sensorsim

    pose = np.eye(4)
    pose[:3, :3] = rot_z(30)
    moving = carla_scene.Track(
        "rigid_0000", "automobile", [pose, pose @ np.diag([1.0, 1, 1, 1])], [0, 100_000]
    )
    moving.poses[1] = moving.poses[1].copy()
    moving.poses[1][0, 3] = 10.0
    still = carla_scene.Track("smpl_0000", "person", [pose], [0], [0.5, 0.5, 1.8])
    tracks, _ = carla_scene.tracks_json(
        [moving, still], 0, 100_000, controllable=frozenset({"rigid_0000"})
    )
    flags = tracks["dummy_chunk_id"]["tracks_data"]["tracks_flags"]
    assert flags == [["DYNAMIC", "CONTROLLABLE"], []]
    usdz = tmp_path / "scene.usdz"
    with zipfile.ZipFile(usdz, "w") as z:
        z.writestr("sequence_tracks.json", json.dumps(tracks))
    read = sensorsim.usdz_tracks(usdz)
    assert [t["id"] for t in read] == ["rigid_0000", "smpl_0000"]
    assert read[1]["size"] == [0.5, 0.5, 1.8] and read[1]["label"] == "person"
    assert np.allclose(read[0]["poses"][0], pose, atol=1e-6)
    assert read[0]["poses"][1][0, 3] == pytest.approx(10.0)


def test_recorded_position_interpolates_between_frames(tmp_path: Path) -> None:
    usdz, package = write_package(tmp_path, frames=3)
    poses = json.loads((package / "actor_poses.json").read_text())
    moved = np.eye(4)
    moved[:3, 3] = [14.0, 0.0, 0.0]  # khung 1: xe dời 4 m so với khung 0
    poses["T_object_world"][1] = [moved.reshape(-1).tolist()]
    (package / "actor_poses.json").write_text(json.dumps(poses))
    scene = PackageScene(usdz, package, device="cpu")
    # mốc 1 000 000 và 1 100 000 µs: giữa hai khung là 12 m
    middle = scene._recorded_position("rigid_0000", 1_050_000, 0)
    assert np.allclose(middle, [12.0, 0.0, 0.0])
    assert np.allclose(scene._recorded_position("rigid_0000", None, 1), [14.0, 0.0, 0.0])
    # khung 2 không có xe: không nội suy sang đó, giữ vị trí khung 1
    assert np.allclose(scene._recorded_position("rigid_0000", 1_150_000, 1), [14.0, 0.0, 0.0])


def _edit(package: Path, actors: dict) -> "object":
    from drive2sim.core.schema import ActorEdit
    from drive2sim.sim.actors import package_fingerprint

    return ActorEdit.model_validate(
        {
            "schema_version": "d2s-actoredit/0.1",
            "package": {"fingerprint": package_fingerprint(package), "track_ids": ["rigid_0000"]},
            "actors": actors,
        }
    )


def test_package_scene_applies_actor_edit(tmp_path: Path) -> None:
    usdz, package = write_package(tmp_path)
    moved = np.eye(4)
    moved[:3, :3] = rot_z(90)
    moved[:3, 3] = [10.0, 3.0, 0.0]
    edit = _edit(
        package, {"rigid_0000": {"keys": [{"frame": 0, "T": moved.reshape(-1).tolist()}]}}
    )
    scene = PackageScene(usdz, package, device="cpu", edit=edit)
    g = scene.gaussians_at(1)
    # Gaussian của xe ở (0,5; 0; 0) trong hệ xe: xoay 90° quanh z rồi dời tới (10, 3, 0).
    assert torch.allclose(g.means[-1], torch.tensor([10.0, 3.5, 0.0]), atol=1e-4)
    assert len(scene.gaussians_at(2).means) == 3  # khung xe vắng vẫn vắng
    hidden = PackageScene(
        usdz, package, device="cpu", edit=_edit(package, {"rigid_0000": {"state": "hidden"}})
    )
    assert len(hidden.gaussians_at(0).means) == 3 and "rigid_0000" not in hidden.actors
    bad = _edit(package, {"rigid_0000": {"keys": [{"frame": 2, "T": moved.reshape(-1).tolist()}]}})
    with pytest.raises(ValueError, match="absent"):
        PackageScene(usdz, package, device="cpu", edit=bad)


def test_place_skinned_rotates_about_the_human_origin() -> None:
    bones = np.zeros((24, 12), dtype=np.float32)
    bones[:, [0, 4, 8]] = 1.0  # mọi xương: xoay đơn vị, không dời
    skin = np.array([[255, 0, 0, 0]], dtype=np.uint16)
    offset = np.eye(4)
    offset[:3, :3] = rot_z(90)
    offset[:3, 3] = [0.0, 2.0, 0.0]
    means, quats = place_skinned(splats([[1.0, 0.0, 0.0]]), skin, bones, offset)
    assert torch.allclose(means, torch.tensor([[0.0, 3.0, 0.0]]), atol=1e-5)
    assert torch.allclose(
        quats.abs(), torch.tensor([[math.sqrt(0.5), 0, 0, math.sqrt(0.5)]]), atol=1e-5
    )
