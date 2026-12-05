"""CARLA cho run DriveStudio L2: dựng ``scene.usdz`` từ ``Renderer``, cảnh cho server sensorsim."""

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from drive2sim.sim import carla_drivestudio, carla_scene  # noqa: E402
from drive2sim.sim.renderer import CameraSpec  # noqa: E402

FRAMES = 10
HEIGHT = 1.5  # camera trước cao 1,5 m so với mặt đường
# camera OpenCV nhìn theo +x của world (z lên): cột là trục x, y, z của camera trong world
R_FRONT = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)


class RigidNodes:
    """Node xe giả (tên lớp như DriveStudio): 2 xe, xe thứ hai chỉ có mặt 3 khung đầu."""

    def __init__(self) -> None:
        trans = torch.zeros(FRAMES, 2, 3)
        trans[:, 0] = torch.tensor([20.0, 3.5, 0.8])
        trans[:, 1, 0] = torch.arange(FRAMES, dtype=torch.float32) * 2.0 + 10.0
        self.instances_trans = trans
        self.instances_quats = torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(FRAMES, 2, 1)
        visible = torch.ones(FRAMES, 2, dtype=torch.bool)
        visible[3:, 1] = False
        self.instances_fv = visible
        self.instances_size = torch.tensor([[4.5, 1.8, 1.6], [12.0, 2.5, 3.2]])


class SMPLNodes(RigidNodes):
    """Node người giả; quat gốc dạng (khung, người, 1, 4) như ``recon/models/nodes/smpl.py``."""

    def __init__(self) -> None:
        super().__init__()
        self.instances_quats = self.instances_quats.unsqueeze(2)
        self.instances_size = torch.tensor([[0.6, 0.6, 1.7], [0.6, 0.6, 1.7]])


class FakeRenderer:
    """Đủ phần của ``DriveStudioRenderer`` mà ``carla_drivestudio`` dùng."""

    def __init__(self, render_mode: str = "ut") -> None:
        self.render_mode = render_mode
        self.camera_ids = ["front", "fish"]
        self._camera_index = {"front": 0, "fish": 1}
        self.timeline_us = [1_000_000 + 100_000 * i for i in range(FRAMES)]
        poses = []
        for i in range(FRAMES):
            m = np.eye(4)
            m[:3, :3] = R_FRONT
            m[:3, 3] = [1.0 * i, 0.0, HEIGHT]
            poses.append(m)
        front = torch.tensor(np.stack(poses), dtype=torch.float32)
        fish = front.clone()
        fish[:, 1, 3] += 0.8  # camera mắt cá lệch trái 0,8 m
        self.dataset = SimpleNamespace(
            pixel_source=SimpleNamespace(
                camera_data={
                    0: SimpleNamespace(cam_to_worlds=front),
                    1: SimpleNamespace(cam_to_worlds=fish),
                }
            )
        )
        rng = np.random.default_rng(0)
        road = np.c_[rng.uniform(-5, 40, (4000, 2)) * [1, 0.2], np.zeros(4000)]
        clutter = rng.uniform([-5, -10, -1], [40, 10, 6], (1000, 3))
        means = torch.tensor(np.r_[road, clutter], dtype=torch.float32)
        self.trainer = SimpleNamespace(
            models={
                "Background": SimpleNamespace(_means=means),
                "RigidNodes": RigidNodes(),
                "SMPLNodes": SMPLNodes(),
                "Sky": SimpleNamespace(),
            }
        )
        self.calls: list[tuple] = []

    def camera(self, camera_id: str) -> CameraSpec:
        """Camera trước pinhole, camera mắt cá Kannala-Brandt."""
        intr = {"fx": 500.0, "fy": 500.0, "cx": 400.0, "cy": 200.0}
        if camera_id == "fish":
            intr.update(k1=0.1, k2=0.01, k3=0.0, k4=0.0)
            return CameraSpec("opencv_fisheye", 800, 400, intr, source_camera_id="fish")
        return CameraSpec("opencv_pinhole", 800, 400, intr, source_camera_id="front")

    def render(self, camera: CameraSpec, start: object, end: object, stamp: int) -> dict:
        """Ghi lại lời gọi, trả ảnh đen."""
        self.calls.append((camera, np.asarray(start), stamp))
        return {"rgb": np.zeros((camera.height, camera.width, 3), np.uint8)}


def test_scene_parts_rig_cameras_ground_and_tracks() -> None:
    renderer = FakeRenderer()
    parts = carla_drivestudio.scene_parts(renderer, "s")
    assert carla_drivestudio.front_camera(renderer) == "front"
    assert np.allclose(parts["rig_world"][0][:3, :3], np.eye(3))  # rig FLU theo hướng xe chạy
    assert parts["rig_height_source"] == "gaussians"
    assert abs(parts["rig_height"] - HEIGHT) <= carla_drivestudio.GROUND_BIN_M
    _, exact, t_front_rig = parts["cameras"]["front"]
    assert np.allclose(t_front_rig, carla_scene.R_CAM_TO_FLU)  # rig gắn ở camera trước
    assert exact["model"] == "pinhole" and exact["logical_id"] == "front"
    _, fish, t_fish_rig = parts["cameras"]["fish"]
    assert fish["model"] == "fisheye" and fish["radial"][:2] == [0.1, 0.01]
    assert np.allclose(t_fish_rig[:3, 3], [0.0, 0.8, 0.0])
    assert parts["stamps_us"] == renderer.timeline_us
    assert parts["track_counts"] == {
        "automobile": 1,
        "bus (chạy)": 1,
        "person": 1,
        "person (chạy)": 1,
    }
    data = parts["tracks"]["dummy_chunk_id"]["tracks_data"]
    bus = data["tracks_id"].index("RigidNodes_1")
    assert len(data["tracks_timestamps_us"][bus]) == 3  # chỉ những khung xe có mặt


def test_3dgs_run_skips_fisheye_and_params_override() -> None:
    parts = carla_drivestudio.scene_parts(
        FakeRenderer("default"), "s", rig_height=1.7, objects=False
    )
    assert list(parts["cameras"]) == ["front"]
    assert "pinhole" in parts["skipped"]["fish"]
    assert parts["rig_height"] == 1.7 and parts["rig_height_source"] == "param"
    assert parts["tracks"] is None


def test_usdz_and_renderer_scene(tmp_path: Path) -> None:
    renderer = FakeRenderer()
    usdz = tmp_path / "scene.usdz"
    stats = carla_drivestudio.write_run_usdz(renderer, usdz, "run-1")
    assert stats["cameras"] == 2 and stats["poses"] == FRAMES
    with zipfile.ZipFile(usdz) as z:
        assert {"map.xodr", "rig_trajectories.json", "sequence_tracks.json"} <= set(z.namelist())
        rig = json.loads(z.read("rig_trajectories.json"))["rig_trajectories"][0]
    # quỹ đạo dời xuống mặt đường: CARLA đặt xe ego ở gốc rig
    assert abs(rig["T_rig_worlds"][0][2][3] - (HEIGHT - stats["rig_height"])) < 1e-6
    scene = carla_drivestudio.RendererScene(usdz, renderer)
    assert scene.scene_id == "run-1"
    camera = scene.cameras["fish"]
    k, radial, model = scene.intrinsics(camera, 400, 200)
    pose = np.eye(4)
    image = scene.render(
        pose, k, radial, model, 400, 200, timestamp_us=1_300_000, camera_id="fish"
    )
    assert image.shape == (200, 400, 3)
    spec, _, stamp = renderer.calls[-1]
    assert spec.model == "opencv_fisheye" and spec.source_camera_id == "fish"
    assert spec.intrinsics["fx"] == 250.0 and spec.intrinsics["k1"] == pytest.approx(0.1)
    assert stamp == 1_300_000
    scene.render(pose, k, radial, "pinhole", 400, 200, timestamp_us=0, camera_id="other")
    spec, _, stamp = renderer.calls[-1]
    assert spec.source_camera_id is None and stamp == renderer.timeline_us[0]


def test_carla_stage_drivestudio_wiring(tmp_path: Path) -> None:
    from drive2sim.engine.registry import REGISTRY, load_builtin_stages
    from drive2sim.engine.resolve import wire_inputs
    from drive2sim.stages.render import carla

    load_builtin_stages()
    stage = REGISTRY.get("render.carla")
    assert stage.optional_inputs == frozenset({"clip"})

    class Train:  # stage train của DriveStudio: tạo model, không có clip NCore
        inputs: dict = {}
        optional_inputs: frozenset = frozenset()
        outputs = {"model": "model"}

    stages = {"train.x": Train, "render.carla": stage}
    wiring = wire_inputs(["train.x", "render.carla"], SimpleNamespace(get=stages.__getitem__))
    assert wiring[1] == {"model": 0, "split": "split"}  # không có clip NCore: bỏ qua
    params = carla.CarlaParams(objects=False, rig_height=1.6)
    args = carla.run_server_args(tmp_path / "run", tmp_path / "wd", params, ["a", "b"])
    assert args[args.index("--run") + 1] == str(tmp_path / "run")
    assert "--build-usdz" in args and "--no-objects" in args
    assert args[args.index("--cameras") + 1] == "a,b"
    assert args[args.index("--rig-height") + 1] == "1.6"
    assert "--rig-height" not in carla.run_server_args(
        tmp_path, tmp_path, carla.CarlaParams(), ["a"]
    )
    nurec_scene = carla.scene_command(
        tmp_path / "c.json", tmp_path / "s", ["a"], carla.CarlaParams()
    )
    assert nurec_scene[nurec_scene.index("--rig-height") + 1] == str(carla.DEFAULT_RIG_HEIGHT)
    log = tmp_path / "sensorsim.log"
    log.write_text('nạp\nUSDZ {"cameras": 2, "rig_height": 1.4}\nServing on x\n', encoding="utf-8")
    assert carla.usdz_stats(log) == {"cameras": 2, "rig_height": 1.4}
    env = carla.carla_env(1)
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["PYTHONPATH"].split(":")[0] == str(carla.REPO_ROOT)


def test_require_run_renderer_rejects_l1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from drive2sim.stages.render import carla

    record = SimpleNamespace(approach=SimpleNamespace(approach_id="pvg"))
    monkeypatch.setattr(carla, "files", SimpleNamespace(load=lambda *args: record))
    with pytest.raises(RuntimeError, match="L2"):
        carla.require_run_renderer(tmp_path)
    record.approach.approach_id = "streetgs"
    carla.require_run_renderer(tmp_path)  # streetgs đạt L2, codebase drivestudio có Renderer


def test_sensorsim_needs_ply_or_run() -> None:
    from drive2sim.sim.server import sensorsim

    with pytest.raises(SystemExit):
        sensorsim.main(["--usdz", "s.usdz", "--ply", "a.ply", "--run", "r"])
    with pytest.raises(SystemExit):
        sensorsim.main(["--usdz", "s.usdz"])
