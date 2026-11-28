"""Nghiệm thu GPU cho ``DriveStudioRenderer`` mức L2 trên run thật (bước 5).

Kiểm tra 5 phép nghiệm thu của kế hoạch L2:
1. Khớp đường đánh giá (``dataset.full_image_set`` + ``trainer.forward(..., novel_view=True)``)
   trên 3 khung test × mọi camera của split (PSNR ≥ 50 dB).
2. Khớp đường video novel gốc (``front_center_interp``) trên một vài khung.
3. Render được các pose dời mới (dời phải 1 m, 3 m; quay ngang 15°) kèm độ sâu.
4. Mô hình camera: run 3DGS (``default``) từ chối ``opencv_fisheye``; run 3DGUT/3DGEER vẽ được
   ``opencv_fisheye`` (nếu có run KITTI-360 trên máy).
5. Mốc thời gian: cảnh đã có ``timestamps.txt`` thì ``synthetic_timeline`` là ``False`` và khoảng
   cách giữa hai khung dương.

Tự bỏ qua khi máy không có PyTorch/CUDA hoặc không có thư mục run. Đường dẫn run lấy từ biến môi
trường ``D2S_L2_TEST_RUN``, mặc định là run OmniRe ``f8a6`` trong repo.
"""

import json
import math
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

DEFAULT_RUN = "runs/nuscenes_scene-0061/omnire/20261114-123210-omnire-f8a6"
DEFAULT_FISHEYE_RUN = "runs/kitti360_drive0003_v3/omnire/20261121-030815-omnire-82bc"
REPO_ROOT = Path(__file__).resolve().parents[3]


def _psnr_u8(image_a: "np.ndarray", image_b: "np.ndarray") -> tuple[float, int]:
    """Tính PSNR (dB) và sai khác điểm ảnh lớn nhất giữa hai ảnh ``uint8``."""
    diff = np.abs(image_a.astype(np.int32) - image_b.astype(np.int32))
    max_diff = int(diff.max())
    mse = float(np.mean((image_a.astype(np.float64) - image_b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf"), 0
    return 10.0 * math.log10((255.0**2) / mse), max_diff


def _resolve_run(env_var: str, default_rel: str) -> Path:
    """Tìm đường dẫn run từ biến môi trường hoặc mặc định tương đối với gốc repo."""
    raw = os.environ.get(env_var, default_rel)
    path = Path(raw)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cần GPU CUDA để nghiệm thu renderer L2")
def test_l2_renderer_acceptance_on_real_run() -> None:
    run_dir = _resolve_run("D2S_L2_TEST_RUN", DEFAULT_RUN)
    ckpt = run_dir / "d2s" / "stages" / "train.drivestudio" / "checkpoint_final.pth"
    if not ckpt.is_file():
        pytest.skip(f"không có checkpoint thật tại {ckpt}")

    from omegaconf import OmegaConf

    from drive2sim.engine.workdir import Workdir
    from drive2sim.recon.data.driving_dataset import DrivingDataset
    from drive2sim.sim.drivestudio_renderer import DriveStudioRenderer
    from drive2sim.sim.model_files import prepare
    from drive2sim.sim.renderer import CameraSpec
    from drive2sim.sim.trajectory import Offset, offset_pose

    workdir = Workdir(REPO_ROOT)
    renderer = DriveStudioRenderer(run_dir, workdir)
    try:
        # 5. Mốc thời gian
        assert len(renderer.timeline_us) == renderer.num_frames
        if not renderer.synthetic_timeline:
            dt_ms = (renderer.timeline_us[1] - renderer.timeline_us[0]) / 1000.0
            assert dt_ms > 0
            if "nuscenes_scene-0061" in str(run_dir):
                assert 50.0 <= dt_ms <= 150.0

        # 1. Khớp đường eval (3 khung test × mọi camera)
        _, cfg_path, _ = prepare(workdir, run_dir)
        cfg = OmegaConf.load(str(cfg_path))
        cfg.data.viewer = False
        if "lidar_source" in cfg.data and cfg.data.lidar_source is not None:
            cfg.data.lidar_source.load_lidar = False
        full_ds = DrivingDataset(data_cfg=cfg.data)
        try:
            test_frames = list(full_ds.test_timesteps)
            pick_frames = [test_frames[0], test_frames[len(test_frames) // 2], test_frames[-1]]
            num_cams = full_ds.pixel_source.num_cams
            for frame in pick_frames:
                for cam_id in renderer.camera_ids:
                    cam_idx = renderer._camera_index[cam_id]
                    cam_data = full_ds.pixel_source.camera_data[cam_idx]
                    img_idx = frame * num_cams + int(cam_data.unique_cam_idx)
                    image_infos, cam_infos = full_ds.full_image_set.get_image(
                        img_idx, camera_downscale=1.0
                    )
                    for group in (image_infos, cam_infos):
                        for key, value in group.items():
                            if isinstance(value, torch.Tensor):
                                group[key] = value.to(renderer.device, non_blocking=True)
                    with torch.no_grad():
                        raw = renderer.trainer(
                            image_infos=image_infos, camera_infos=cam_infos, novel_view=True
                        )
                    rgb_eval = raw["rgb"].detach().cpu().numpy().clip(min=1e-6, max=1.0 - 1e-6)
                    if "egocar_masks" in image_infos:
                        mask = image_infos["egocar_masks"].detach().cpu().numpy()[..., None]
                        rgb_eval = rgb_eval * (1.0 - mask)
                    u8_eval = (rgb_eval * 255).astype(np.uint8)

                    c2w = cam_data.cam_to_worlds[frame].detach().cpu().numpy()
                    u8_ren = renderer.render(
                        renderer.camera(cam_id), c2w, c2w, renderer.timeline_us[frame]
                    )["rgb"]
                    psnr, max_diff = _psnr_u8(u8_eval, u8_ren)
                    assert psnr >= 50.0, (
                        f"lệch eval ở khung {frame} camera {cam_id}: {psnr:.2f} dB"
                    )
                    assert max_diff <= 2
        finally:
            del full_ds

        # 2. Khớp video novel cũ (front_center_interp)
        traj = renderer.dataset.get_novel_render_traj(["front_center_interp"], target_frames=6)[
            "front_center_interp"
        ]
        old_data = list(
            renderer.dataset.prepare_novel_view_render_data(traj, render_mode=renderer.render_mode)
        )
        cam0_id = renderer.camera_ids[0]
        cam0 = renderer.camera(cam0_id)
        for idx in (0, 3, 5):
            fd = old_data[idx]
            for group in (fd["cam_infos"], fd["image_infos"]):
                for key, value in group.items():
                    if isinstance(value, torch.Tensor):
                        group[key] = value.to(renderer.device, non_blocking=True)
            with torch.no_grad():
                raw = renderer.trainer(
                    image_infos=fd["image_infos"], camera_infos=fd["cam_infos"], novel_view=True
                )
            rgb_old = raw["rgb"].detach().cpu().numpy().clip(min=1e-6, max=1.0 - 1e-6)
            if "egocar_masks" in fd["image_infos"]:
                mask = fd["image_infos"]["egocar_masks"].detach().cpu().numpy()[..., None]
                rgb_old = rgb_old * (1.0 - mask)
            u8_old = (rgb_old * 255).astype(np.uint8)
            frame_idx = int(fd["image_infos"]["frame_idx"][0, 0])
            pose = traj[idx].detach().cpu().numpy()
            u8_new = renderer.render(cam0, pose, pose, renderer.timeline_us[frame_idx])["rgb"]
            psnr, _ = _psnr_u8(u8_old, u8_new)
            assert psnr >= 50.0, f"lệch novel ở khung {idx}: {psnr:.2f} dB"

        # 3. Pose mới (dời phải 1 m, 3 m, quay ngang 15°)
        cams_json = json.loads(
            (run_dir / "d2s" / "stages" / "train.drivestudio" / "cameras.json").read_text(
                encoding="utf-8"
            )
        )
        c0_entry = next(c for c in cams_json["cameras"] if c["name"] == cam0_id)
        mid_f = min(20, renderer.num_frames // 2)
        base_pose = np.asarray(c0_entry["c2w"][mid_f], dtype=np.float32)
        for offset in (
            Offset(shift_right_m=1.0),
            Offset(shift_right_m=3.0),
            Offset(yaw_deg=15.0),
        ):
            shifted = offset_pose(base_pose, offset)
            out = renderer.render(
                cam0, shifted, shifted, renderer.timeline_us[mid_f], outputs=("rgb", "depth")
            )
            assert out["rgb"].shape == (cam0.height, cam0.width, 3)
            assert out["rgb"].dtype == np.uint8
            assert out["depth"].shape == (cam0.height, cam0.width)
            assert np.isfinite(out["depth"]).all()

        # 4. Mô hình camera
        fisheye_spec = CameraSpec(
            "opencv_fisheye",
            320,
            240,
            {"k1": 0.0, "k2": 0.0, "k3": 0.0, "k4": 0.0, "fov_deg": 150},
        )
        if renderer.render_mode == "default":
            with pytest.raises(ValueError, match="3DGS"):
                renderer.render(fisheye_spec, base_pose, base_pose, renderer.timeline_us[mid_f])
        else:
            out_fish = renderer.render(
                fisheye_spec, base_pose, base_pose, renderer.timeline_us[mid_f]
            )
            assert out_fish["rgb"].shape == (240, 320, 3)
    finally:
        del renderer
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cần GPU CUDA để nghiệm thu 3DGUT")
def test_l2_renderer_3dgut_fisheye_acceptance() -> None:
    run_dir = _resolve_run("D2S_L2_FISHEYE_RUN", DEFAULT_FISHEYE_RUN)
    ckpt = run_dir / "d2s" / "stages" / "train.drivestudio" / "checkpoint_final.pth"
    if not ckpt.is_file():
        pytest.skip(f"không có run 3DGUT/3DGEER tại {ckpt}")

    from drive2sim.engine.workdir import Workdir
    from drive2sim.sim.drivestudio_renderer import DriveStudioRenderer
    from drive2sim.sim.renderer import CameraSpec

    workdir = Workdir(REPO_ROOT)
    renderer = DriveStudioRenderer(run_dir, workdir)
    try:
        assert renderer.render_mode in ("ut", "geer")
        cam_id = renderer.camera_ids[0]
        cam = renderer.camera(cam_id)
        cams_json = json.loads(
            (run_dir / "d2s" / "stages" / "train.drivestudio" / "cameras.json").read_text(
                encoding="utf-8"
            )
        )
        entry = next(c for c in cams_json["cameras"] if c["name"] == cam_id)
        pose = np.asarray(entry["c2w"][0], dtype=np.float32)

        out_native = renderer.render(cam, pose, pose, renderer.timeline_us[0])
        assert out_native["rgb"].shape == (cam.height, cam.width, 3)

        virtual_fisheye = CameraSpec(
            "opencv_fisheye",
            640,
            640,
            {"k1": 0.0, "k2": 0.0, "k3": 0.0, "k4": 0.0, "fov_deg": 150.0},
        )
        out_fish = renderer.render(virtual_fisheye, pose, pose, renderer.timeline_us[0])
        assert out_fish["rgb"].shape == (640, 640, 3)
        assert out_fish["rgb"].dtype == np.uint8
    finally:
        del renderer
        torch.cuda.empty_cache()
