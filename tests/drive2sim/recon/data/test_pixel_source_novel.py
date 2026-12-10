"""So sánh ``prepare_novel_view_render_data`` mới với công thức gốc trên ``ScenePixelSource`` giả.

Kiểm tra mọi tensor trên cảnh giả 2 camera, 5 khung (chạy CPU, không cần GPU).
"""

from collections.abc import Iterator
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")


def _reference_novel_view_render_data(
    pixel_source: object,
    dataset_type: str,
    traj: object,
    camera_model: object = None,
    camera_id: object = None,
    height: object = None,
    width: object = None,
    fov: object = None,
    radial_coeffs: object = None,
    render_mode: object = None,
) -> Iterator[dict]:
    from drive2sim.recon.utils.geometry import camera_model_rays

    if camera_id is None:
        camera_id = 1 if dataset_type == "argoverse" else pixel_source.camera_list[0]
    source = pixel_source.camera_data[camera_id]
    H, W = int(height or source.HEIGHT), int(width or source.WIDTH)
    source_model = getattr(source, "camera_model", "pinhole")
    model = camera_model or source_model
    K = source.intrinsics[0].to(pixel_source.device).clone()
    K[0] *= W / source.WIDTH
    K[1] *= H / source.HEIGHT
    radial = None
    if model == "fisheye":
        radial = K.new_tensor(radial_coeffs if radial_coeffs is not None else [0.0] * 4)
        fov_val = 180.0 if fov is None else float(fov)
        angle = np.radians(fov_val) / 2
        radius = angle * (1 + sum(float(k) * angle ** (2 * i + 2) for i, k in enumerate(radial)))
        K[0, 0] = K[1, 1] = W / (2 * radius)
        K[:2, 2] = K.new_tensor([W / 2, H / 2])
    elif fov is not None or source_model != "pinhole":
        fov_val = 90.0 if fov is None else float(fov)
        K[0, 0] = K[1, 1] = W / (2 * np.tan(np.radians(fov_val) / 2))
        K[:2, 2] = K.new_tensor([W / 2, H / 2])
    rays, valid = camera_model_rays(H, W, K, model, radial, None)
    y, x = torch.meshgrid(
        torch.arange(H, device=pixel_source.device),
        torch.arange(W, device=pixel_source.device),
        indexing="ij",
    )
    for i, pose in enumerate(traj):
        pose = pose.to(pixel_source.device)
        time = i / max(len(traj) - 1, 1)
        yield {
            "cam_infos": {
                "camera_to_world": pose,
                "intrinsics": K,
                "height": H,
                "width": W,
                "camera_model": model,
                "radial_coeffs": radial,
                "ftheta_parameters": None,
                "render_mode": render_mode,
                "shutter_type": "GLOBAL",
            },
            "image_infos": {
                "origins": pose[:3, 3].expand(H, W, 3),
                "viewdirs": rays @ pose[:3, :3].T,
                "direction_norm": torch.ones_like(rays[..., :1]),
                "img_idx": torch.full(
                    (H, W),
                    round(time * (pixel_source.num_frames - 1)) * pixel_source.num_cams
                    + int(source.unique_cam_idx),
                    dtype=torch.long,
                    device=pixel_source.device,
                ),
                "frame_idx": torch.full(
                    (H, W),
                    round(time * (pixel_source.num_frames - 1)),
                    dtype=torch.long,
                    device=pixel_source.device,
                ),
                "normed_time": torch.full((H, W), time, device=pixel_source.device),
                "pixel_coords": torch.stack((y / H, x / W), -1),
                "egocar_masks": (~valid).float(),
            },
        }


def _make_fake_pixel_source() -> object:
    from drive2sim.recon.data.base.pixel_source import ScenePixelSource

    class _DummyPixelSource(ScenePixelSource):
        def load_cameras(self) -> None:
            return None

        def load_objects(self) -> None:
            return None

    ps = _DummyPixelSource.__new__(_DummyPixelSource)
    ps.device = torch.device("cpu")
    ps.data_cfg = SimpleNamespace(cameras=[0, 1])
    ps._timesteps = torch.arange(5)
    K0 = torch.tensor([[100.0, 0.0, 16.0], [0.0, 100.0, 12.0], [0.0, 0.0, 1.0]])
    K1 = torch.tensor([[80.0, 0.0, 15.0], [0.0, 80.0, 11.0], [0.0, 0.0, 1.0]])
    ps.camera_data = {
        0: SimpleNamespace(
            HEIGHT=24,
            WIDTH=32,
            intrinsics=K0[None].repeat(5, 1, 1),
            unique_cam_idx=0,
            camera_model="pinhole",
        ),
        1: SimpleNamespace(
            HEIGHT=24,
            WIDTH=32,
            intrinsics=K1[None].repeat(5, 1, 1),
            unique_cam_idx=1,
            camera_model="pinhole",
        ),
    }
    return ps


def test_prepare_novel_view_matches_original_generator() -> None:
    ps = _make_fake_pixel_source()
    traj = torch.eye(4).repeat(3, 1, 1)
    for i in range(3):
        traj[i, 0, 3] = float(i)

    for kwargs in (
        {"camera_id": 0},
        {"camera_id": 1, "height": 16, "width": 20, "fov": 70.0},
        {"camera_id": 0, "camera_model": "fisheye", "radial_coeffs": [0.1, -0.02, 0.0, 0.0]},
    ):
        ref = list(_reference_novel_view_render_data(ps, "nuscenes", traj, **kwargs))
        new = list(ps.prepare_novel_view_render_data("nuscenes", traj, **kwargs))
        assert len(ref) == len(new) == 3
        for r_item, n_item in zip(ref, new):
            for section in ("cam_infos", "image_infos"):
                assert set(r_item[section]) == set(n_item[section])
                for key in r_item[section]:
                    rv, nv = r_item[section][key], n_item[section][key]
                    if isinstance(rv, torch.Tensor):
                        assert torch.equal(rv, nv), f"mismatch in {section}.{key}"
                    else:
                        assert rv == nv


def test_novel_view_frame_uses_explicit_frame_idx() -> None:
    ps = _make_fake_pixel_source()
    prepared = ps.prepare_virtual_camera(camera_id=1)
    pose = torch.eye(4)
    out = ps.novel_view_frame(pose, frame_idx=3, prepared=prepared)
    assert int(out["image_infos"]["frame_idx"][0, 0]) == 3
    assert int(out["image_infos"]["img_idx"][0, 0]) == 3 * 2 + 1
    assert float(out["image_infos"]["normed_time"][0, 0]) == pytest.approx(3 / 4)
