"""Kiểm tra đánh giá chỉ lấy metric không giữ ảnh cả clip trong RAM.

Fixture chạy vòng render thật trên tensor CPU với LPIPS giả; không cần model hay GPU.
Đối chiếu metric từng ảnh và tổng hợp với chế độ giữ ảnh, đồng thời đếm mảng còn sống.
"""

import weakref
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("skimage")

from drive2sim.recon.rendering import videos  # noqa: E402


def test_metrics_only_releases_frames_and_preserves_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **kwargs: self)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    arrays = []
    original = videos.get_numpy

    def track_array(value: "torch.Tensor") -> "np.ndarray":
        result = original(value)
        arrays.append(weakref.ref(result))
        return result

    monkeypatch.setattr(videos, "get_numpy", track_array)
    pixels = torch.linspace(0.1, 0.8, 16 * 16 * 3).reshape(16, 16, 3)
    live_counts = []

    class Dataset:
        split = "test"

        def __len__(self) -> int:
            return 24

        def get_image(self, index: int, downscale: int) -> tuple[dict, dict]:
            live_counts.append(sum(ref() is not None for ref in arrays))
            image = {"pixels": pixels.clone(), "frame_idx": torch.tensor([index])}
            camera = {
                "cam_name": "camera",
                "cam_id": torch.tensor([index % 2]),
                "width": 16,
                "height": 16,
                "camera_to_world": torch.eye(4),
            }
            return image, camera

    def forward(image: dict, camera: dict) -> dict:
        rgb = image["pixels"] * 0.85
        result = {"rgb": rgb, "depth": torch.ones(16, 16), "opacity": torch.ones(16, 16)}
        for node in ("Background", "RigidNodes", "SMPLNodes", "DeformableNodes", "Dynamic"):
            result[node + "_rgb"] = rgb.clone()
            result[node + "_depth"] = torch.ones(16, 16)
            result[node + "_opacity"] = torch.ones(16, 16, 1)
        return result

    class Trainer:
        lpips = staticmethod(lambda prediction, target: ((prediction - target) ** 2).mean())

        def set_eval(self) -> None:
            pass

        def _get_downscale_factor(self) -> int:
            return 1

        def __call__(self, image: dict, camera: dict) -> dict:
            return forward(image, camera)

    trainer = Trainer()
    reference = videos.render_images(trainer, Dataset(), compute_metrics=True)
    reference_peak = max(live_counts)
    live_counts.clear()
    arrays.clear()
    measured = videos.render_images(trainer, Dataset(), compute_metrics=True, retain_images=False)
    assert reference_peak > 200
    assert max(live_counts) < 30
    for key in ("psnr", "ssim", "lpips", "per_camera", "frames", "depth"):
        assert measured[key] == reference[key]
    assert len(reference["rgbs"]) == 24
    assert measured["rgbs"] == []
    assert "SMPLNodes_rgbs" not in measured


def test_streaming_separate_video_writers_bound_ffmpeg_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict] = []

    class DummyWriter:
        def __init__(self) -> None:
            self.frames = 0

        def append_data(self, frame: "np.ndarray") -> None:
            self.frames += 1

        def close(self) -> None:
            pass

    def fake_get_writer(path: str, **kwargs: object) -> DummyWriter:
        calls.append({"path": path, **kwargs})
        return DummyWriter()

    monkeypatch.setattr(videos.imageio, "get_writer", fake_get_writer)
    frame = np.zeros((16, 16, 3), dtype=np.float32)
    writers: dict = {}
    videos.save_videos(
        {"rgbs": [frame], "cam_names": ["cam0"]},
        save_pth=str(tmp_path / "test.mp4"),
        layout=lambda frames, names: frames[0],
        num_timestamps=10,
        keys=["rgbs"],
        num_cams=1,
        save_seperate_video=True,
        fps=2,
        writers=writers,
        frame_idx=0,
    )
    assert len(calls) == 1
    assert "-threads" in calls[0]["output_params"]
    assert "-x264-params" in calls[0]["output_params"]

    calls.clear()
    videos.save_videos(
        {"rgbs": [frame], "cam_names": ["cam0"]},
        save_pth=str(tmp_path / "step_0.png"),
        layout=lambda frames, names: frames[0],
        num_timestamps=1,
        keys=["rgbs"],
        num_cams=1,
        save_seperate_video=True,
        fps=2,
        writers={},
        frame_idx=0,
    )
    assert len(calls) == 1
    assert "output_params" not in calls[0]
