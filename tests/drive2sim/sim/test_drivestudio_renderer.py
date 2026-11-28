"""Kiểm tra logic của ``DriveStudioRenderer`` trên trainer giả (chạy CPU, không cần GPU)."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")


class _FakeTrainer:
    """Trainer giả ghi lại tham số ``forward`` để kiểm tra ``DriveStudioRenderer``."""

    def __init__(self, render_mode: str = "default", has_depth: bool = True) -> None:
        self.render_cfg = {"render_mode": render_mode}
        self.normalized_timestamps = torch.linspace(0.0, 1.0, 5)
        self.has_depth = has_depth
        self.eval_called = 0
        self.last_call: dict = {}

    def set_eval(self) -> None:
        self.eval_called += 1

    def __call__(self, image_infos: dict, camera_infos: dict, novel_view: bool = False) -> dict:
        self.last_call = {
            "image_infos": image_infos,
            "camera_infos": camera_infos,
            "novel_view": novel_view,
        }
        H, W = int(camera_infos["height"]), int(camera_infos["width"])
        out = {"rgb": torch.full((H, W, 3), 0.5, dtype=torch.float32)}
        if self.has_depth:
            out["depth"] = torch.full((H, W, 1), 12.5, dtype=torch.float32)
        return out


def _make_renderer(
    tmp_path: Path, render_mode: str = "default", has_depth: bool = True
) -> tuple[object, _FakeTrainer]:
    from drive2sim.core.schema import Manifest
    from drive2sim.engine.workdir import Workdir
    from drive2sim.recon.data.base.pixel_source import ScenePixelSource
    from drive2sim.sim.drivestudio_renderer import DriveStudioRenderer
    from tests.drive2sim.samples import MANIFEST

    workdir = Workdir(tmp_path)
    scene_dir = workdir.scene_dir("nuscenes_scene-0061")
    scene_dir.mkdir(parents=True)
    (scene_dir / "timestamps.txt").write_text("1000\n2000\n3000\n4000\n5000\n")

    class _DummyPixelSource(ScenePixelSource):
        def load_cameras(self) -> None:
            return None

        def load_objects(self) -> None:
            return None

    ps = _DummyPixelSource.__new__(_DummyPixelSource)
    ps.device = torch.device("cpu")
    ps.data_cfg = SimpleNamespace(cameras=[0])
    ps._timesteps = torch.arange(5)
    K0 = torch.tensor([[100.0, 0.0, 16.0], [0.0, 100.0, 12.0], [0.0, 0.0, 1.0]])
    ps.camera_data = {
        0: SimpleNamespace(
            HEIGHT=24,
            WIDTH=32,
            intrinsics=K0[None].repeat(5, 1, 1),
            unique_cam_idx=0,
            camera_model="pinhole",
            cam_name="CAM_FRONT",
        )
    }
    dataset = SimpleNamespace(pixel_source=ps, type="nuscenes")
    trainer = _FakeTrainer(render_mode=render_mode, has_depth=has_depth)
    manifest = Manifest.model_validate(copy.deepcopy(MANIFEST))
    renderer = DriveStudioRenderer(
        tmp_path / "run",
        workdir,
        device="cpu",
        _loaded=(trainer, dataset, 5, torch.device("cpu"), manifest, 0),
    )
    return renderer, trainer


def test_drivestudio_renderer_camera_render_and_errors(tmp_path: Path) -> None:
    from drive2sim.sim.renderer import ActorState, CameraSpec

    renderer, trainer = _make_renderer(tmp_path, render_mode="default", has_depth=True)
    assert trainer.eval_called == 1
    assert renderer.synthetic_timeline is False
    assert renderer.timeline_us == [1000, 2000, 3000, 4000, 5000]

    cam = renderer.camera("CAM_FRONT")
    assert cam.model == "opencv_pinhole" and (cam.width, cam.height) == (32, 24)
    assert cam.source_camera_id == "CAM_FRONT"

    pose = np.eye(4, dtype=np.float32)
    out = renderer.render(cam, pose, pose, timestamp_us=2900, outputs=("rgb", "depth"))
    assert out["rgb"].shape == (24, 32, 3) and out["rgb"].dtype == np.uint8
    assert out["depth"].shape == (24, 32) and out["depth"].dtype == np.float32
    assert int(trainer.last_call["image_infos"]["frame_idx"][0, 0]) == 2
    assert trainer.last_call["novel_view"] is True

    # actors != None -> NotImplementedError
    actor = ActorState("rigid_0", pose, pose)
    with pytest.raises(NotImplementedError):
        renderer.render(cam, pose, pose, 1000, actors=[actor])

    # 3DGS + fisheye -> ValueError
    fisheye_cam = CameraSpec(
        "opencv_fisheye", 32, 24, {"k1": 0.0, "k2": 0.0, "k3": 0.0, "k4": 0.0}
    )
    with pytest.raises(ValueError, match="3DGS"):
        renderer.render(fisheye_cam, pose, pose, 1000)


def test_drivestudio_renderer_rolling_shutter_and_missing_depth(tmp_path: Path) -> None:
    renderer_3dgs, trainer_3dgs = _make_renderer(
        tmp_path / "a", render_mode="default", has_depth=False
    )
    cam = renderer_3dgs.camera("CAM_FRONT")
    cam.shutter = "ROLLING_TOP_TO_BOTTOM"
    pose_a = np.eye(4, dtype=np.float32)
    pose_b = np.eye(4, dtype=np.float32)
    pose_b[:3, 3] = [2.0, 0.0, 0.0]

    # 3DGS dùng mid_pose và cảnh báo đúng một lần
    with pytest.warns(UserWarning, match="mid_pose"):
        renderer_3dgs.render(cam, pose_a, pose_b, 1000)
    assert float(trainer_3dgs.last_call["camera_infos"]["camera_to_world"][0, 3]) == pytest.approx(
        1.0
    )
    assert len(renderer_3dgs.warnings) == 1
    renderer_3dgs.render(cam, pose_a, pose_b, 1000)
    assert len(renderer_3dgs.warnings) == 1

    # Thiếu depth -> ValueError
    with pytest.raises(ValueError, match="depth"):
        renderer_3dgs.render(cam, pose_a, pose_b, 1000, outputs=("rgb", "depth"))

    # UT giữ camera_to_world_end và shutter_type
    renderer_ut, trainer_ut = _make_renderer(tmp_path / "b", render_mode="ut", has_depth=False)
    renderer_ut.render(cam, pose_a, pose_b, 1000)
    assert trainer_ut.last_call["camera_infos"]["shutter_type"] == "ROLLING_TOP_TO_BOTTOM"
    assert float(
        trainer_ut.last_call["camera_infos"]["camera_to_world_end"][0, 3]
    ) == pytest.approx(2.0)


def test_drivestudio_renderer_rejects_cpu_device_when_model_on_cuda(tmp_path: Path) -> None:
    from drive2sim.core.schema import Manifest
    from drive2sim.engine.workdir import Workdir
    from drive2sim.sim.drivestudio_renderer import DriveStudioRenderer
    from tests.drive2sim.samples import MANIFEST

    workdir = Workdir(tmp_path)
    scene_dir = workdir.scene_dir("nuscenes_scene-0061")
    scene_dir.mkdir(parents=True)
    trainer = _FakeTrainer()
    dataset = SimpleNamespace(pixel_source=SimpleNamespace(camera_data={}, camera_list=[0]))
    manifest = Manifest.model_validate(copy.deepcopy(MANIFEST))
    with pytest.raises(ValueError, match="CUDA"):
        DriveStudioRenderer(
            tmp_path / "run",
            workdir,
            device="cpu",
            _loaded=(trainer, dataset, 5, torch.device("cuda"), manifest, 0),
        )


def test_process_camera_allows_rolling_shutter_with_campose_on_novel_view() -> None:
    from drive2sim.recon.trainers.base import BasicTrainer

    trainer = BasicTrainer.__new__(BasicTrainer)
    trainer.models = {"CamPose": lambda c2w, ids: c2w}
    cam_infos = {
        "camera_to_world": torch.eye(4, dtype=torch.float32),
        "camera_to_world_end": torch.eye(4, dtype=torch.float32),
        "intrinsics": torch.eye(3, dtype=torch.float32),
        "height": torch.tensor(24),
        "width": torch.tensor(32),
        "shutter_type": "ROLLING_TOP_TO_BOTTOM",
    }
    image_ids = torch.tensor(0)

    with pytest.raises(ValueError, match="rolling-shutter"):
        trainer.process_camera(cam_infos, image_ids, novel_view=False)

    cam_dict = trainer.process_camera(cam_infos, image_ids, novel_view=True)
    assert cam_dict.shutter_type == "ROLLING_TOP_TO_BOTTOM"
