"""Street Gaussians (DriveStudio) scenes for gsrepair: load a trained run and render any of the 5 Waymo cameras.

A run trained on the front camera only is rebuilt exactly as DriveStudio's tools/eval.py does it (its saved config,
dataset and checkpoint). A second dataset with all 5 cameras supplies the side cameras, which the model never saw,
so their photos are real held-out views. The per-image modules (Affine colour transform, CamPose refinement) exist
only for training images, so held-out views are rendered without CamPose and with the Affine transform's mean code
(novel_view=True, MeanAppearance).

DriveStudio is imported read-only from ~/projects/drivestudio; nothing is written there.
Run in the drivestudio conda env: PATH=~/miniforge3/envs/drivestudio/bin:$PATH (no conda activate needed).
"""
import os
import sys
from contextlib import contextmanager

import paths
DS = paths.DRIVESTUDIO_ROOT
sys.dont_write_bytecode = True  # no __pycache__ inside the DriveStudio tree
sys.path.insert(0, DS)

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from datasets.driving_dataset import DrivingDataset  # noqa: E402
from utils.misc import import_str  # noqa: E402

CAM_NAMES = {0: "front", 1: "front_left", 2: "front_right", 3: "side_left", 4: "side_right"}


@contextmanager
def in_drivestudio():  # its configs use data paths relative to the repo root
    cwd = os.getcwd()
    os.chdir(DS)
    try:
        yield
    finally:
        os.chdir(cwd)


class StreetScene:
    def __init__(self, run_dir, cameras=(0, 1, 2, 3, 4)):
        self.run_dir = os.path.abspath(run_dir)
        cfg = OmegaConf.load(f"{self.run_dir}/config.yaml")
        # keep the loaded images in RAM: 5 full-size cameras on the GPU need > 30 GB, and the GPUs are shared
        cfg = OmegaConf.merge(cfg, {"data": {"preload_device": "cpu"}})
        with in_drivestudio():
            trained = DrivingDataset(data_cfg=cfg.data)  # the cameras the run was trained on
            # DriveStudio keeps camera_data as a CLASS-level dict shared by every pixel source, so loading the second
            # dataset would overwrite these cameras and their image ids (which index the per-image CamPose / Affine)
            trained.pixel_source.camera_data = dict(trained.pixel_source.camera_data)
            self.trainer = import_str(cfg.trainer.type)(
                **cfg.trainer, num_timesteps=trained.num_img_timesteps, model_config=cfg.model,
                num_train_images=len(trained.train_image_set), num_full_images=len(trained.full_image_set),
                test_set_indices=trained.test_timesteps, scene_aabb=trained.get_aabb().reshape(2, 3),
                device=torch.device("cuda"))
            self.trainer.resume_from_checkpoint(ckpt_path=f"{self.run_dir}/checkpoint_final.pth", load_only_model=True)
            self.trainer.set_eval()
            ps = cfg.data.pixel_source  # per-camera lists must match the camera list; reuse the trained camera's value
            cfg_all = OmegaConf.merge(cfg, {"data": {"pixel_source": {
                "cameras": list(cameras), "downscale_when_loading": [ps.downscale_when_loading[0]] * len(cameras)}}})
            everything = DrivingDataset(data_cfg=cfg_all.data)
            everything.pixel_source.camera_data = dict(everything.pixel_source.camera_data)
        cam0 = cfg.data.pixel_source.cameras[0]
        ids = trained.pixel_source.camera_data[cam0].unique_img_idx
        assert len(cfg.data.pixel_source.cameras) > 1 or torch.equal(ids.cpu(), torch.arange(len(ids))), \
            f"camera {cam0}: training image ids changed after loading the 5-camera dataset"
        self.cfg, self.trained_cams = cfg, list(cfg.data.pixel_source.cameras)
        self.train_set, self.all_set = trained.full_image_set, everything.full_image_set

    def render(self, split_set, i, held_out, shift=0.0, grad=False):
        """Renders image i of split_set. held_out=True: no CamPose refinement, and the Affine colour transform uses
        the mean of the learned per-image codes (DriveStudio's own rule for images it has no code for).
        shift: move the camera this many metres along its own x axis (image right; OpenCV convention), e.g. a lane
        shift. Pure translation, so the per-pixel view directions stay valid; the ray origins move with it.
        grad: keep autograd on (lifting image maps onto Gaussians); off by default.
        Returns (outputs, image_infos, cam_infos), all on the GPU."""
        with torch.set_grad_enabled(grad):
            return self._render(split_set, i, held_out, shift)

    def _render(self, split_set, i, held_out, shift):
        img, cam = split_set.get_image(i, self.trainer._get_downscale_factor())
        img = {k: v.cuda() if torch.is_tensor(v) else v for k, v in img.items()}
        cam = {k: v.cuda() if torch.is_tensor(v) else v for k, v in cam.items()}
        if shift:
            c2w = cam["camera_to_world"].clone()
            d = shift * c2w[..., :3, 0]
            c2w[..., :3, 3] += d
            cam["camera_to_world"] = c2w
            if "origins" in img:
                img["origins"] = img["origins"] + d
        affine = self.trainer.models.get("Affine")
        if held_out and affine is not None:
            self.trainer.models["Affine"] = MeanAppearance(affine)
        try:
            out = self.trainer(img, cam, novel_view=held_out)
        finally:
            if affine is not None:
                self.trainer.models["Affine"] = affine
        out["rgb"] = out["rgb"].clamp(0, 1)
        return out, img, cam


class MeanAppearance(torch.nn.Module):
    """AffineTransform without the image id, so it falls back to the mean appearance code."""

    def __init__(self, affine):
        super().__init__()
        self.affine = affine

    def forward(self, image_infos):
        return self.affine({k: v for k, v in image_infos.items() if k != "img_idx"})
