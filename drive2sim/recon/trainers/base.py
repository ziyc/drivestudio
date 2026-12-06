from typing import Dict, List, Optional, Tuple
from omegaconf import OmegaConf
import os
import time
import logging

import numpy as np
import torch
import torch.nn as nn

import kornia
from enum import IntEnum
import viser
import nerfview
from pytorch_msssim import SSIM
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from drive2sim.recon.tools.viewer import create_gsplat_viewer

from drive2sim.recon.models.gaussians.basics import *
from drive2sim.recon.utils.geometry import camera_shutter_fraction, interpolate_camera_poses
from drive2sim.recon.densify.mcmc import MCMC
from drive2sim.recon.speedups.fastgs import FastGS
from drive2sim.recon.speedups.fastergs import FasterGS
from drive2sim.recon.utils.densify_stats import DensifyStats

logger = logging.getLogger()

class GSModelType(IntEnum):
    Background = 0
    RigidNodes = 1
    SMPLNodes = 2
    DeformableNodes = 3
    BezierNodes = 4

def lr_scheduler_fn(
    cfg: OmegaConf,
    lr_init: float
):
    if cfg.lr_final is None:
        lr_final = lr_init
    else:
        lr_final = cfg.lr_final

    def func(step):
        step = step - cfg.opt_after
        if step < 0:
            return 0.
        
        if step < cfg.warmup_steps:
            if cfg.ramp == "cosine":
                lr = cfg.lr_pre_warmup + (lr_init - cfg.lr_pre_warmup) * np.sin(
                    0.5 * np.pi * np.clip(step / cfg.warmup_steps, 0, 1)
                )
            else:
                lr = (
                    cfg.lr_pre_warmup
                    + (lr_init - cfg.lr_pre_warmup) * step / cfg.warmup_steps
                )
        else:
            t = np.clip(
                (step - cfg.warmup_steps) / (cfg.max_steps - cfg.warmup_steps), 0, 1
            )
            lr = np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)
        return lr  # divided by lr_init because the multiplier is with the initial learning rate

    return func

class BasicTrainer(nn.Module):
    def __init__(
        self,
        type: str = "basic",
        optim: OmegaConf = None,
        losses: OmegaConf = None,
        render: OmegaConf = None,
        fastgs: OmegaConf = None,
        fastergs: OmegaConf = None,
        densify_stats: OmegaConf = None,
        mcmc: OmegaConf = None,
        res_schedule: OmegaConf = None,
        gaussian_optim_general_cfg: OmegaConf = None,
        gaussian_ctrl_general_cfg: OmegaConf = None,
        model_config: OmegaConf = None,
        num_train_images: int = 0,
        num_full_images: int = 0,
        test_set_indices: List[int] = None,
        scene_aabb: torch.Tensor = None,
        device=None,
    ):
        super().__init__()
        self._type = type
        self.optim_general = optim
        self.losses_dict = losses
        self.render_cfg = render
        # FastGS multi-view densification / pruning (drive2sim/recon/speedups/fastgs.py)
        self.fastgs = FastGS(fastgs)
        # Faster-GS, phần Python (drive2sim/recon/speedups/fastergs.py); tắt thì chạy y như trước
        self.fastergs = FasterGS(fastergs)
        # drive2sim: thống kê densify, chỉ đọc (drive2sim/recon/utils/densify_stats.py)
        self.densify_stats = DensifyStats(densify_stats)
        # drive2sim: densify bằng MCMC thay quy tắc theo gradient (drive2sim/recon/densify/mcmc.py,
        # docs/methods/densify_mcmc.md); tắt thì chạy y như trước
        self.mcmc = MCMC(mcmc)
        if self.mcmc.enabled and self.fastgs.enabled:
            raise ValueError("MCMC thay quy tắc densify theo gradient; không bật cùng FastGS")
        self._last_render_inputs = None
        self._init_renderer()
        self.res_schedule = res_schedule
        self.model_config = model_config
        self.num_iters = self.optim_general.get("num_iters", 30000)
        self.gaussian_optim_general_cfg = gaussian_optim_general_cfg
        self.gaussian_ctrl_general_cfg = gaussian_ctrl_general_cfg
        self.step = 0
        self.device = device
        
        # dataset infos
        self.num_train_images = num_train_images
        self.num_full_images = num_full_images
        
        # init scene scale
        self._init_scene(scene_aabb=scene_aabb)
        
        # init models
        self.models = {}
        self.misc_classes_keys = [
            'Sky', 'Affine', 'CamPose', 'CamPosePerturb'
        ]
        self.gaussian_classes = {}
        self._init_models()
        self.pts_labels = None # will be overwritten in forward
        self.render_dynamic_mask = False
        
        # init losses fn
        self._init_losses()
        
        # metrics
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.ssim = self.fastergs.make_ssim(
            SSIM(data_range=1.0, size_average=True, channel=3)
        ).to(self.device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(normalize=True).to(self.device)
        self.step = 0

        # background color
        self.back_color = torch.zeros(3).to(self.device)
    
        # for evaluation
        self.cur_frame = torch.tensor(0, device=self.device)
        self.test_set_indices = test_set_indices # will be override
        
        # a simple viewer for background visualization
        self.viewer = None
    
    @property
    def in_test_set(self):
        return self.cur_frame.item() in self.test_set_indices
    
    def set_train(self):
        for model in self.models.values():
            model.train()
        self.train()
    
    def set_eval(self):
        for model in self.models.values():
            model.eval()
        self.eval()

    def _get_downscale_factor(self):
        if self.training:
            return 2 ** max((self.res_schedule.downscale_times - self.step // self.res_schedule.double_steps), 0)
        else:
            return 1
        
    def update_gaussian_cfg(self, model_cfg: OmegaConf) -> OmegaConf:
        class_optim_cfg = model_cfg.get('optim', None)
        class_ctrl_cfg = model_cfg.get('ctrl', None)
        new_optim_cfg = self.gaussian_optim_general_cfg.copy()
        new_ctrl_cfg = self.gaussian_ctrl_general_cfg.copy()
        if class_optim_cfg is not None:
            new_optim_cfg.update(class_optim_cfg)
        if class_ctrl_cfg is not None:
            new_ctrl_cfg.update(class_ctrl_cfg)
        model_cfg['optim'] = new_optim_cfg
        model_cfg['ctrl'] = new_ctrl_cfg

        return model_cfg
        
    def _init_scene(self, scene_aabb) -> None:
        self.aabb = scene_aabb.to(self.device)
        scene_origin = (self.aabb[0] + self.aabb[1]) / 2
        scene_radius = torch.max(self.aabb[1] - self.aabb[0]) / 2 * 1.1
        self.scene_radius = scene_radius.item()
        self.scene_origin = scene_origin
        logger.info(f"scene origin: {scene_origin}")
        logger.info(f"scene radius: {scene_radius}")
    
    def _init_models(self) -> None:
        raise NotImplementedError("Please implement the _init_models function")
    
    def initialize_optimizer(self) -> None:
        # get param groups first
        self.param_groups = {}
        for class_name, model in self.models.items():
            self.param_groups.update(model.get_param_groups())
                 
        groups = []
        lr_schedulers = {}
        for params_name, params in self.param_groups.items():
            class_name = params_name.split("#")[0]
            component_name = params_name.split("#")[1]
            class_cfg = self.model_config.get(class_name)
            class_optim_cfg = class_cfg["optim"]
            
            raw_optim_cfg = class_optim_cfg.get(component_name, None)
            lr_scale_factor = raw_optim_cfg.get("scale_factor", 1.0)
            if isinstance(lr_scale_factor, str) and lr_scale_factor == "scene_radius":
                # scale the spatial learning rate to scene scale
                lr_scale_factor = self.scene_radius

            optim_cfg = OmegaConf.create({
                "lr": raw_optim_cfg.get('lr', 0.0005),
                "eps": raw_optim_cfg.get('eps', 1.0e-15),
                "weight_decay": raw_optim_cfg.get('weight_decay', 0),
            })
            optim_cfg.lr = optim_cfg.lr * lr_scale_factor
            assert optim_cfg is not None, f"param group {params_name} not found in config"
            lr_init = optim_cfg.lr
            groups.append({
                'params': params,
                'name': params_name,
                'lr': optim_cfg.lr,
                'eps': optim_cfg.eps,
                'weight_decay': optim_cfg.weight_decay
            })
            
            if raw_optim_cfg.get("lr_final", None) is not None:
                sched_cfg = OmegaConf.create({
                    "opt_after": raw_optim_cfg.get('opt_after', 0),
                    "warmup_steps": raw_optim_cfg.get('warmup_steps', 0),
                    "max_steps": raw_optim_cfg.get('max_steps', self.num_iters),
                    "lr_pre_warmup": raw_optim_cfg.get('lr_pre_warmup', 1.0e-8),
                    "lr_final": raw_optim_cfg.get('lr_final', None),
                    "ramp": raw_optim_cfg.get('ramp', "cosine"),
                })
                # scale the learning rate according to the scene scale
                sched_cfg.lr_pre_warmup = sched_cfg.lr_pre_warmup * lr_scale_factor
                sched_cfg.lr_final = sched_cfg.lr_final * lr_scale_factor if sched_cfg.lr_final is not None else None
                # adjust max_steps to account for opt_after
                sched_cfg.max_steps = sched_cfg.max_steps - sched_cfg.opt_after
                lr_schedulers[params_name] = lr_scheduler_fn(sched_cfg, lr_init)

        self.fastergs.prepare_adam_params(groups)
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15, **self.fastergs.adam_kwargs())
        self.lr_schedulers = lr_schedulers
        self.grad_scaler = torch.cuda.amp.GradScaler(enabled=self.optim_general.get("use_grad_scaler", False))

        # restore optimizer state when resuming from a full checkpoint
        pending = getattr(self, "_pending_optimizer_state", None)
        if pending is not None:
            optimizer_state, saved_group_names, grad_scaler_state = pending
            group_names = [g["name"] for g in self.optimizer.param_groups]
            if saved_group_names is not None and saved_group_names != group_names:
                raise ValueError(
                    f"Optimizer param groups differ from the checkpoint: {saved_group_names} vs {group_names}"
                )
            self.optimizer.load_state_dict(optimizer_state)
            if grad_scaler_state is not None:
                self.grad_scaler.load_state_dict(grad_scaler_state)
            self._pending_optimizer_state = None
            logger.info("Restored optimizer and grad-scaler state from the checkpoint")
    
    def _init_losses(self) -> None:
        sky_opacity_loss_fn = None
        if "Sky" in self.models:
            if self.losses_dict.mask.opacity_loss_type == "bce":
                from drive2sim.recon.models.losses import binary_cross_entropy
                sky_opacity_loss_fn = lambda pred, gt: binary_cross_entropy(pred, gt, reduction="mean")
            elif self.losses_dict.mask.opacity_loss_type == "safe_bce":
                from drive2sim.recon.models.losses import safe_binary_cross_entropy
                sky_opacity_loss_fn = lambda pred, gt: safe_binary_cross_entropy(pred, gt, limit=0.1, reduction="mean")
        self.sky_opacity_loss_fn = sky_opacity_loss_fn

        self.use_depth_supervision = (
            self.losses_dict.get("depth") is not None
            or self.losses_dict.get("inverse_depth_smoothness") is not None
        )
        
        depth_loss_fn = None
        depth_loss_cfg = self.losses_dict.get("depth", None)
        if depth_loss_cfg is not None and self.use_depth_supervision:
            from drive2sim.recon.models.losses import DepthLoss
            depth_loss_fn = DepthLoss(
                loss_type=depth_loss_cfg.loss_type,
                normalize=depth_loss_cfg.normalize,
                use_inverse_depth=depth_loss_cfg.inverse_depth,
            )
        self.depth_loss_fn = depth_loss_fn
    
    def optimizer_zero_grad(self) -> None:
        self.optimizer.zero_grad()
    
    def optimizer_step(self) -> None:
        # for params_name, optimizer in self.optimizers.items():
        #     class_name = params_name.split("#")[0]
        #     component_name = params_name.split("#")[1]
        #     max_norm = self.model_config[class_name]["optim"][component_name].get("max_norm", None)
        #     if max_norm is not None:
        #         self.grad_scaler.unscale_(optimizer)
        #         torch.nn.utils.clip_grad_norm_(self.param_groups[params_name], max_norm)
        #     if any(any(p.grad is not None for p in g["params"]) for g in optimizer.param_groups):
        #         self.grad_scaler.step(optimizer)
        self.fastergs.prepare_adam_grads(self.optimizer)
        self.optimizer.step()

    def preprocess_per_train_step(self, step: int) -> None:
        self.step = step
        for class_name in self.gaussian_classes.keys():
            self.models[class_name].preprocess_per_train_step(step)

        # FastGS: score gaussians on a few training views before this step's own forward pass,
        # so the scores are ready (and match the point counts) when the models refine in postprocess.
        self.fastgs.before_step(self, step)

        # viewer
        if self.viewer is not None:
            while self.viewer.state.status == "paused":
                time.sleep(0.01)
            self.viewer.lock.acquire()
            self.tic = time.time()
        
    def postprocess_per_train_step(self, step: int) -> None:
        radii = self.info["radii"]
        if radii.ndim == 3:
            radii = radii.amax(dim=-1)
        if self.render_cfg.get("render_mode", "default") == "default":
            if self.render_cfg.absgrad:
                grads = self.info["means2d"].absgrad.clone()
            else:
                grads = self.info["means2d"].grad.clone()
            grads[..., 0] *= self.info["width"] / 2.0 * self.render_cfg.batch_size
            grads[..., 1] *= self.info["height"] / 2.0 * self.render_cfg.batch_size
        elif self.render_cfg.get("render_mode", "default") == "geer":
            # GEER already accumulates absolute contributions and applies distance scaling.
            grads = self.info["geer_gradient"].grad.clone()
        else:
            if self.render_cfg.absgrad:
                grads = self.info["means3d"].grad.clone().abs()[None, ...]
            else:
                grads = self.info["means3d"].grad.clone()[None, ...]
        
        for class_name in self.gaussian_classes.keys():
            gaussian_mask = self.pts_labels == self.gaussian_classes[class_name]
            if self.mcmc.applies(class_name):
                # MCMC: dời, thêm Gaussian theo độ đục và cộng nhiễu; bỏ quy tắc cũ của node
                # (densify theo gradient, cắt bớt, đặt lại độ đục).
                self.models[class_name].step = step
                self.mcmc.step(class_name, self.models[class_name], step, self.optimizer)
                FastGS.clear_masks(self.models[class_name])
                continue
            
            self.models[class_name].postprocess_per_train_step(
                step=step,
                optimizer=self.optimizer,
                radii=radii[0, gaussian_mask],
                xys_grad=grads[0, gaussian_mask],
                last_size=max(self.info["width"], self.info["height"])
            )
            # FastGS masks are only valid for the point counts of this step
            FastGS.clear_masks(self.models[class_name])
        # Faster-GS: Z-order of the background Gaussians, after refinement (off unless morton_order)
        self.fastergs.after_step(self, step)
        
        # viewer
        if self.viewer is not None:
            num_train_rays_per_step = self.render_cfg.batch_size * self.info["width"] * self.info["height"]
            self.viewer.lock.release()
            num_train_steps_per_sec = 1.0 / (time.time() - self.tic)
            num_train_rays_per_sec = (
                num_train_rays_per_step * num_train_steps_per_sec
            )
            # Update the viewer state.
            self.viewer.state.num_train_rays_per_sec = num_train_rays_per_sec
            # Update the scene.
            self.viewer.update(step, num_train_rays_per_step)
    
    def update_visibility_filter(self) -> None:
        radii = self.info["radii"]
        if radii.ndim == 3:
            radii = radii.amax(dim=-1)
        for class_name in self.gaussian_classes.keys():
            gaussian_mask = self.pts_labels == self.gaussian_classes[class_name]
            self.models[class_name].cur_radii = radii[0, gaussian_mask]

    def process_camera(
        self,
        camera_infos: Dict[str, torch.Tensor],
        image_ids: torch.Tensor,
        novel_view: bool = False
    ) -> dataclass_camera:
        camtoworlds = camtoworlds_gt = camera_infos["camera_to_world"]
        
        if "CamPosePerturb" in self.models.keys() and not novel_view:
            camtoworlds = self.models["CamPosePerturb"](camtoworlds, image_ids)

        if "CamPose" in self.models.keys() and not novel_view:
            camtoworlds = self.models["CamPose"](camtoworlds, image_ids)
        
        # collect camera information
        # drive2sim: với novel_view không áp CamPose nên không xung đột rolling shutter
        if (
            not novel_view
            and camera_infos.get("shutter_type", "GLOBAL") != "GLOBAL"
            and any(key in self.models for key in ("CamPose", "CamPosePerturb"))
        ):
            raise ValueError(
                "Pose optimization for rolling-shutter cameras is unsupported; disable CamPose/CamPosePerturb"
            )
        camera_dict = dataclass_camera(
            camtoworlds=camtoworlds,
            camtoworlds_gt=camtoworlds_gt,
            Ks=camera_infos["intrinsics"],
            H=int(camera_infos["height"]),
            W=int(camera_infos["width"]),
            camera_model=camera_infos.get("camera_model", "pinhole"),
            radial_coeffs=camera_infos.get("radial_coeffs"),
            tangential_coeffs=camera_infos.get("tangential_coeffs"),
            ftheta_parameters=camera_infos.get("ftheta_parameters"),
            camtoworlds_end=camera_infos.get("camera_to_world_end"),
            shutter_type=camera_infos.get("shutter_type", "GLOBAL"),
            render_mode=camera_infos.get("render_mode"),
        )
        
        return camera_dict

    def collect_gaussians(
        self,
        cam: dataclass_camera,
        image_ids: torch.Tensor # leave it here for future use
    ) -> dataclass_gs:
        gs_dict = {
            "_means": [],
            "_scales": [],
            "_quats": [],
            "_rgbs": [],
            "_opacities": [],
            "class_labels": [],
        }
        for class_name in self.gaussian_classes.keys():
            gs = self.models[class_name].get_gaussians(cam)
            if gs is None:
                continue
    
            # collect gaussians
            gs["class_labels"] = torch.full((gs["_means"].shape[0],), self.gaussian_classes[class_name], device=self.device)
            for k, _ in gs.items():
                gs_dict[k].append(gs[k])
        
        for k, v in gs_dict.items():
            gs_dict[k] = torch.cat(v, dim=0)
            
        # get the class labels
        self.pts_labels = gs_dict.pop("class_labels")
        if self.render_dynamic_mask:
            self.dynamic_pts_mask = (self.pts_labels != 0).float()

        gaussians = dataclass_gs(
            _means=gs_dict["_means"],
            _scales=gs_dict["_scales"],
            _quats=gs_dict["_quats"],
            _rgbs=gs_dict["_rgbs"],
            _opacities=gs_dict["_opacities"],
            detach_keys=[],    # if "means" in detach_keys, then the means will be detached
            extras=None        # to save some extra information (TODO) more flexible way
        )
        
        return gaussians
    
    def _init_renderer(self):
        """Inspect the installed rasterizer once, before rendering any frames."""
        import inspect

        self._rasterization_parameters = set(inspect.signature(rasterization).parameters)
        # drive2sim: Faster-GS kernel techniques this gsplat build offers (gsplat/fastergs.py)
        self.fastergs.bind_renderer(self.render_cfg.get("render_mode", "default"))
        self._geer_supports_ftheta = False
        if 'with_geer' in self._rasterization_parameters:
            try:
                from gsplat.geer.camera import get_camera_tanfov
            except ImportError:
                return
            # drive2sim: cận góc nhìn pinhole của GEER phải phủ điểm chính lệch tâm (KITTI-360)
            from drive2sim.recon.utils import geer_fov

            geer_fov.install()
            self._geer_supports_ftheta = (
                'ftheta_coeffs' in inspect.signature(get_camera_tanfov).parameters
            )

    def camera_rasterization_kwargs(self, cam, mode):
        """Build rasterizer arguments for this camera and render mode."""
        if mode not in ('default', 'ut', 'geer'):
            raise ValueError('render_mode must be default, ut or geer')
        parameters = self._rasterization_parameters
        extra = {}
        if mode != 'default':
            if self.render_cfg.packed:
                raise ValueError('DriveStudio UT/GEER training requires packed=false')
            extra.update(with_ut=mode == 'ut', with_eval3d=True)
        if mode == 'geer':
            extra['with_geer'] = True
        if mode == 'default' and (
            cam.radial_coeffs is not None or cam.tangential_coeffs is not None
        ):
            raise ValueError('Native lens distortion requires UT or GEER')
        if cam.camera_model != 'pinhole' and mode == 'default':
            raise ValueError('Native fisheye/FTheta cameras require UT or GEER')
        if cam.camera_model not in ('pinhole', 'fisheye', 'ftheta'):
            raise ValueError('Unsupported camera model: ' + cam.camera_model)
        if cam.camera_model != 'pinhole' or 'camera_model' in parameters:
            extra['camera_model'] = cam.camera_model
        if cam.radial_coeffs is not None:
            extra['radial_coeffs'] = cam.radial_coeffs[None]
        if cam.tangential_coeffs is not None:
            extra['tangential_coeffs'] = cam.tangential_coeffs[None]
        if cam.camera_model == 'ftheta':
            if mode == 'geer' and not self._geer_supports_ftheta:
                raise RuntimeError(
                    'GEER needs native FTheta culling support; install the compatible renderer described in docs/PhysicalAI.md'
                )
            if 'ftheta_coeffs' not in parameters:
                raise RuntimeError('Installed gsplat lacks FTheta support; see docs/PhysicalAI.md')
            from gsplat.cuda._wrapper import FThetaCameraDistortionParameters, FThetaPolynomialType

            p = cam.ftheta_parameters
            if p is None or list(p['resolution']) != [int(cam.W), int(cam.H)]:
                raise ValueError('FTheta calibration must match the rendered image resolution')
            extra['ftheta_coeffs'] = FThetaCameraDistortionParameters(
                reference_poly=FThetaPolynomialType[str(p['reference_poly'])],
                pixeldist_to_angle_poly=tuple(float(v) for v in p['pixeldist_to_angle_poly']),
                angle_to_pixeldist_poly=tuple(float(v) for v in p['angle_to_pixeldist_poly']),
                max_angle=float(p['max_angle']),
                linear_cde=tuple(float(v) for v in p['linear_cde']),
            )
        if cam.shutter_type != 'GLOBAL':
            if mode == 'default' or cam.camtoworlds_end is None:
                raise ValueError('Rolling-shutter cameras require UT/GEER and exposure-end poses')
            from gsplat.cuda._wrapper import RollingShutterType

            extra['rolling_shutter'] = RollingShutterType[cam.shutter_type]
            extra['viewmats_rs'] = torch.linalg.inv(cam.camtoworlds_end)[None]
        missing = set(extra) - set(parameters)
        if missing:
            raise RuntimeError(
                f'Installed gsplat lacks {sorted(missing)} for {mode}; see docs/PhysicalAI.md'
            )
        if self.render_cfg.get('tile_size') is not None:
            extra['tile_size'] = int(self.render_cfg.tile_size)
        # drive2sim: Faster-GS kernel flags supported for this render mode (empty when off)
        extra.update(self.fastergs.kernel_kwargs(mode))
        return extra

    def render_gaussians(
        self,
        gs: dataclass_gs,
        cam: dataclass_camera,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        render_mode = cam.render_mode or self.render_cfg.get("render_mode", "default")
        camera_kwargs = self.camera_rasterization_kwargs(cam, render_mode)
        self._last_render_inputs = (gs, cam, dict(kwargs))   # reused by FastGS scoring
        viewmat = torch.linalg.inv(cam.camtoworlds)
        colors = gs.rgbs
        native_depth = render_mode != "default" and self.use_depth_supervision
        if render_mode != "default":
            kwargs["render_mode"] = "RGB"
        if native_depth:
            # Rasterize world positions so depth can use each pixel's exposure pose.
            colors = torch.cat((colors, gs.means), dim=-1)
            # Separate RGB and XYZ passes limit register use with larger tiles.
            kwargs["channel_chunk"] = 3
            depth_axis, depth_offset = viewmat[2, :3], viewmat[2, 3]
            if cam.shutter_type != "GLOBAL":
                vertical = cam.shutter_type in ("ROLLING_TOP_TO_BOTTOM", "ROLLING_BOTTOM_TO_TOP")
                size = cam.H if vertical else cam.W
                coordinates = torch.arange(size, device=colors.device, dtype=colors.dtype) + 0.5
                pixels = torch.stack((coordinates, coordinates), dim=-1)
                fraction = camera_shutter_fraction(pixels, cam.W, cam.H, cam.shutter_type)
                fraction = fraction[:, None] if vertical else fraction[None, :]
                rotation, origin = interpolate_camera_poses(
                    cam.camtoworlds, cam.camtoworlds_end, fraction
                )
                depth_axis = rotation[..., :, 2]
                depth_offset = -(depth_axis * origin).sum(dim=-1)
    
        def render_fn(opaticy_mask=None, return_info=False):
            renders, alphas, info = rasterization(
                means=gs.means,
                quats=gs.quats,
                scales=gs.scales,
                opacities=gs.opacities.squeeze() *
                opaticy_mask if opaticy_mask is not None else gs.opacities.squeeze(),
                colors=colors,
                viewmats=viewmat[None, ...],  # [C, 4, 4]
                Ks=cam.Ks[None, ...],  # [C, 3, 3]
                width=cam.W,
                height=cam.H,
                packed=self.render_cfg.packed,
                absgrad=self.render_cfg.absgrad,
                sparse_grad=self.render_cfg.sparse_grad,
                rasterize_mode="antialiased" if self.render_cfg.antialiased else "classic",
                **camera_kwargs,
                **kwargs,
            )
            renders = renders[0]
            alphas = alphas[0].squeeze(-1)
            assert self.render_cfg.batch_size == 1, "batch size must be 1, will support batch size > 1 in the future"
            
            if native_depth:
                rendered_rgb, positions = torch.split(renders, [3, 3], dim=-1)
                positions = positions / alphas[..., None].clamp_min(1e-8)
                rendered_depth = (positions * depth_axis).sum(dim=-1) + depth_offset
                rendered_depth = torch.where(alphas > 1e-8, rendered_depth, 0.0)[..., None]
            elif renders.shape[-1] == 4:
                rendered_rgb, rendered_depth = torch.split(renders, [3, 1], dim=-1)
            elif renders.shape[-1] == 3:
                rendered_rgb, rendered_depth = renders, None
            else:
                raise RuntimeError("Unexpected rasterizer output channels")
            
            if not return_info:
                return torch.clamp(rendered_rgb, max=1.0), rendered_depth, alphas[..., None]
            else:
                return torch.clamp(rendered_rgb, max=1.0), rendered_depth, alphas[..., None], info
        
        # render rgb and opacity
        rgb, depth, opacity, self.info = render_fn(return_info=True)
        results = {
            "rgb_gaussians": rgb,
            "opacity": opacity
        }
        
        if depth is not None:
            results["depth"] = depth
        
        if self.training and torch.is_grad_enabled():   # FastGS scoring renders without gradients
            if render_mode == "default":
                self.info["means2d"].retain_grad()
            elif render_mode == "geer":
                if self.info.get("geer_gradient") is None:
                    raise RuntimeError(
                        "GEER training requires gsplat with geer_gradient support"
                    )
                self.info["geer_gradient"].retain_grad()
            else:
                self.info["means3d"] = gs.means
                self.info["means3d"].retain_grad()
        
        return results, render_fn

    def rasterize_features(
        self,
        gs: dataclass_gs,
        cam: dataclass_camera,
        features: torch.Tensor,
        opacity_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vẽ một đặc trưng tuỳ ý của từng Gaussian thay cho màu (có gradient).

        Dùng cho các loss phụ cần một lần vẽ thêm, ví dụ bản đồ vận tốc và ảnh chỉ vật động của
        BezierGS (``trainers/bezier.py``). Dùng chung kwargs của camera, ``near_plane``,
        ``far_plane``, ``radius_clip`` với ``render_gaussians`` nhưng không đụng ``self.info`` và
        ``self._last_render_inputs`` nên thống kê densify của lần vẽ chính không bị ảnh hưởng.
        Chưa chạy thật trên GPU.

        Args:
            gs: Gaussian đã gom của bước hiện tại (``collect_gaussians``).
            cam: Camera đang vẽ.
            features: Đặc trưng của từng Gaussian, shape ``[N, C]``; vẽ như kênh màu.
            opacity_mask: Mask ``[N]`` nhân vào opacity (ví dụ chỉ giữ Gaussian của vật động);
                ``None`` giữ nguyên opacity.

        Returns:
            ``(image [H, W, C], alpha [H, W, 1])``; ``image`` là tổng có trọng số alpha, chưa chia
            cho alpha.
        """
        render_mode = cam.render_mode or self.render_cfg.get("render_mode", "default")
        opacities = gs.opacities.squeeze(-1)
        if opacity_mask is not None:
            opacities = opacities * opacity_mask
        renders, alphas, _ = rasterization(
            means=gs.means,
            quats=gs.quats,
            scales=gs.scales,
            opacities=opacities,
            colors=features,
            viewmats=torch.linalg.inv(cam.camtoworlds)[None],
            Ks=cam.Ks[None],
            width=cam.W,
            height=cam.H,
            packed=self.render_cfg.packed,
            absgrad=False,
            sparse_grad=self.render_cfg.sparse_grad,
            rasterize_mode="antialiased" if self.render_cfg.antialiased else "classic",
            near_plane=self.render_cfg.near_plane,
            far_plane=self.render_cfg.far_plane,
            radius_clip=self.render_cfg.get("radius_clip", 0.0),
            render_mode="RGB",
            **self.camera_rasterization_kwargs(cam, render_mode),
        )
        return renders[0], alphas[0]

    def affine_transformation(
        self,
        rgb_blended: torch.Tensor,
        image_infos: Dict[str, torch.Tensor]
        ):
        if "Affine" in self.models:
            affine_trs = self.models['Affine'](image_infos)
            rgb_transformed = (affine_trs[..., :3, :3] @ rgb_blended[..., None] + affine_trs[..., :3, 3:])[..., 0]
            
            return rgb_transformed
        else:       
            return rgb_blended
    
    def forward(
        self, 
        image_infos: Dict[str, torch.Tensor],
        camera_infos: Dict[str, torch.Tensor],
        novel_view: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Forward pass of the model

        Args:
            image_infos (Dict[str, torch.Tensor]): image and pixels information
            camera_infos (Dict[str, torch.Tensor]): camera information
            novel_view: whether the view is novel, if True, disable the camera refinement

        Returns:
            Dict[str, torch.Tensor]: output of the model
        """

        # for evaluation
        for model in self.models.values():
            if hasattr(model, 'in_test_set'):
                model.in_test_set = self.in_test_set
        
        # prapare data
        processed_cam = self.process_camera(
            camera_infos=camera_infos,
            image_ids=image_infos["img_idx"].flatten()[0],
            novel_view=novel_view
        )
        gs = self.collect_gaussians(
            cam=processed_cam,
            image_ids=image_infos["img_idx"].flatten()[0]
        )

        # render gaussians
        outputs, _ = self.render_gaussians(
            gs=gs,
            cam=processed_cam,
            near_plane=self.render_cfg.near_plane,
            far_plane=self.render_cfg.far_plane,
            render_mode="RGB+ED" if self.render_cfg.get("render_mode", "default") == "default" else "RGB",
            radius_clip=self.render_cfg.get('radius_clip', 0.)
        )
        
        # render sky
        sky_model = self.models['Sky']
        outputs["rgb_sky"] = sky_model(image_infos)
        outputs["rgb_sky_blend"] = outputs["rgb_sky"] * (1.0 - outputs["opacity"])
        
        # affine transformation
        outputs["rgb"] = self.affine_transformation(
            outputs["rgb_gaussians"] + outputs["rgb_sky"] * (1.0 - outputs["opacity"]), image_infos
        )
        
        return outputs
    
    def backward(self, loss_dict: Dict[str, torch.Tensor]) -> None:
        # ----------------- backward ----------------
        total_loss = sum(loss for loss in loss_dict.values())
        self.grad_scaler.scale(total_loss).backward()
        self.optimizer_step()
        
        scale = self.grad_scaler.get_scale()
        self.grad_scaler.update()
        
        # If the gradient scaler is decreased, no optimization step is performed so we should not step the scheduler.
        if scale <= self.grad_scaler.get_scale():
            for group in self.optimizer.param_groups:
                if group["name"] in self.lr_schedulers:
                    new_lr = self.lr_schedulers[group["name"]](self.step)
                    group["lr"] = new_lr
                
    def compute_losses(
        self,
        outputs: Dict[str, torch.Tensor],
        image_infos: Dict[str, torch.Tensor],
        cam_infos: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        # calculate loss
        loss_dict = {}
        
        if "egocar_masks" in image_infos:
            # in the case of egocar, we need to mask out the egocar region
            valid_loss_mask = (1.0 - image_infos["egocar_masks"]).float()
        else:
            valid_loss_mask = torch.ones_like(image_infos["sky_masks"])
            
        gt_rgb = image_infos["pixels"] * valid_loss_mask[..., None]
        predicted_rgb = outputs["rgb"] * valid_loss_mask[..., None]
        
        gt_occupied_mask = (1.0 - image_infos["sky_masks"]).float() * valid_loss_mask
        pred_occupied_mask = outputs["opacity"].squeeze() * valid_loss_mask
        
        # rgb loss
        Ll1 = torch.abs(gt_rgb - predicted_rgb).mean()
        simloss = 1 - self.ssim(gt_rgb.permute(2, 0, 1)[None, ...], predicted_rgb.permute(2, 0, 1)[None, ...])
        loss_dict.update({
            "rgb_loss": self.losses_dict.rgb.w * Ll1,
            "ssim_loss": self.losses_dict.ssim.w * simloss,
        })
        
        # mask loss
        if self.sky_opacity_loss_fn is not None:
            sky_loss_opacity = self.sky_opacity_loss_fn(pred_occupied_mask, gt_occupied_mask) * self.losses_dict.mask.w
            loss_dict.update({"sky_loss_opacity": sky_loss_opacity})
        
        # depth loss
        if self.use_depth_supervision and self.depth_loss_fn is not None:
            gt_depth = image_infos["lidar_depth_map"] 
            lidar_hit_mask = (gt_depth > 0).float() * valid_loss_mask
            pred_depth = outputs["depth"]
            depth_loss = self.depth_loss_fn(pred_depth, gt_depth, lidar_hit_mask)
            
            lidar_w_decay = self.losses_dict.depth.get("lidar_w_decay", -1)
            if lidar_w_decay > 0:
                decay_weight = np.exp(-self.step / 8000 * lidar_w_decay)
            else:
                decay_weight = 1
            depth_loss = depth_loss * self.losses_dict.depth.w * decay_weight
            loss_dict.update({"depth_loss": depth_loss})
            
        # ----- reg loss -----
        opacity_entropy_reg = self.losses_dict.get("opacity_entropy", None)
        if opacity_entropy_reg is not None:
            pred_opacity = torch.clamp(outputs["opacity"].squeeze(), 1e-6, 1 - 1e-6)
            loss_dict.update({
                "opacity_entropy_loss": opacity_entropy_reg.w * (-pred_opacity * torch.log(pred_opacity)).mean()
            })
            
        # from pvg: https://github.com/fudan-zvg/PVG/blob/b4162a9135282e0f3c929054f16be1b3fbacd77a/train.py#L161
        inverse_depth_smoothness_reg = self.losses_dict.get("inverse_depth_smoothness", None)
        if self.use_depth_supervision and inverse_depth_smoothness_reg is not None:
            inverse_depth = 1 / (outputs["depth"] + 1e-5)
            loss_inv_depth = kornia.losses.inverse_depth_smoothness_loss(
                inverse_depth[None].repeat(1, 1, 1, 3).permute(0, 3, 1, 2),
                image_infos["pixels"][None].permute(0, 3, 1, 2)
            )
            loss_dict.update({
                "inverse_depth_smoothness_loss": inverse_depth_smoothness_reg.w * loss_inv_depth
            })
            
        # affine reg loss
        affine_reg = self.losses_dict.get("affine", None)
        if affine_reg is not None and "Affine" in self.models:
            affine_trs = self.models['Affine']({"img_idx": image_infos["img_idx"].flatten()[0]})
            reg_mat = torch.eye(3, device=self.device)
            reg_shift = torch.zeros(3, device=self.device)
            loss_affine = torch.abs(affine_trs[..., :3, :3] - reg_mat).mean() + torch.abs(affine_trs[..., :3, 3:] - reg_shift).mean()
            loss_dict.update({
                "affine_loss": affine_reg.w * loss_affine
            })

        # dynamic region loss
        dynamic_region_weighted_losses = self.losses_dict.get("dynamic_region", None)
        if dynamic_region_weighted_losses is not None:
            weight_factor = dynamic_region_weighted_losses.get("w", 1.0)
            start_from = dynamic_region_weighted_losses.get("start_from", 0)
            if self.step == start_from:
                self.render_dynamic_mask = True
            if self.step > start_from and "Dynamic_opacity" in outputs:
                dynamic_pred_mask = (outputs["Dynamic_opacity"].data > 0.2).squeeze()
                dynamic_pred_mask = dynamic_pred_mask & valid_loss_mask.bool()
                
                if dynamic_pred_mask.sum() > 0:
                    Ll1 = torch.abs(gt_rgb[dynamic_pred_mask] - predicted_rgb[dynamic_pred_mask]).mean()
                    loss_dict.update({
                        "vehicle_region_rgb_loss": weight_factor * Ll1,
                    })
            
        # compute gaussian reg loss
        for class_name in self.gaussian_classes.keys():
            class_reg_loss = self.models[class_name].compute_reg_loss()
            if self.mcmc.applies(class_name):
                class_reg_loss.update(self.mcmc.regularization(self.models[class_name]))
            for k, v in class_reg_loss.items():
                loss_dict[f"{class_name}_{k}"] = v
        return loss_dict
    
    def compute_metrics(
        self,
        outputs: Dict[str, torch.Tensor],
        image_infos: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        metric_dict = {}
        psnr = self.psnr(outputs["rgb"], image_infos["pixels"])
        metric_dict.update({"psnr": psnr})
        return metric_dict
    
    def get_gaussian_count(self):
        num_dict = {}
        for class_name in self.gaussian_classes.keys():
            num_dict[class_name] = self.models[class_name].num_points
        return num_dict
    
    def state_dict(self, only_model: bool = True):
        state_dict = super().state_dict()
        state_dict.update({
            "models": {k: v.state_dict() for k, v in self.models.items()},
            "step": self.step,
        })
        if not only_model:
            # Learning rates follow self.step through self.lr_schedulers, so only the
            # optimizer and grad-scaler states are needed to resume training.
            state_dict.update({
                "optimizer": self.optimizer.state_dict(),
                "optimizer_group_names": [g["name"] for g in self.optimizer.param_groups],
                "grad_scaler": self.grad_scaler.state_dict(),
            })
        return state_dict

    def load_state_dict(self, state_dict: dict, load_only_model: bool =True, strict: bool = True):
        step = state_dict.pop("step")
        self.step = step
        logger.info(f"Loading checkpoint at step {step}")

        # Optimizer state is kept aside and applied by initialize_optimizer(), which
        # builds the optimizer for the parameters loaded below.
        optimizer_state = state_dict.pop("optimizer", None)
        optimizer_group_names = state_dict.pop("optimizer_group_names", None)
        grad_scaler_state = state_dict.pop("grad_scaler", None)
        self._pending_optimizer_state = None
        if not load_only_model:
            if optimizer_state is None:
                raise ValueError("Checkpoint has no optimizer state; it was saved with save_only_model=True")
            self._pending_optimizer_state = (optimizer_state, optimizer_group_names, grad_scaler_state)
        
        # load model
        model_state_dict = state_dict.pop("models")
        for class_name in list(self.models.keys()):
            model = self.models[class_name]
            model.step = step
            if class_name not in model_state_dict:
                if class_name in self.gaussian_classes:
                    # drive2sim: a Gaussian node missing from the checkpoint was removed at init
                    # because it had no points (scene_graph.init_gaussians_from_dataset). Remove it
                    # the same way here; DriveStudio kept the empty node, so resuming a scene
                    # without humans crashed in initialize_optimizer (SMPLNodes.get_param_groups).
                    self.gaussian_classes.pop(class_name)
                    del self.models[class_name]
                    model_config = getattr(self, "model_config", None)
                    if model_config is not None and class_name in model_config:
                        del model_config[class_name]
                    logger.warning(f"{class_name} is not in the checkpoint (empty at init), removed")
                    continue
                logger.warning(f"Cannot find {class_name} in the checkpoint")
                continue
            msg = model.load_state_dict(model_state_dict[class_name], strict=strict)
            logger.info(f"{class_name}: {msg}")
        msg = super().load_state_dict(state_dict, strict)
        logger.info(f"BasicTrainer: {msg}")
        
    def resume_from_checkpoint(
        self,
        ckpt_path: str,
        load_only_model: bool=True
    ) -> None:
        """
        Load model from checkpoint.
        """
        logger.info(f"Loading checkpoint from {ckpt_path}")
        # drive2sim: DriveStudio checkpoints hold numpy scalars; PyTorch >= 2.6 refuses them with the
        # default weights_only=True. Only the project's own checkpoints are loaded here.
        state_dict = torch.load(ckpt_path, weights_only=False)
        if not load_only_model and "optimizer" not in state_dict:
            logger.warning(f"{ckpt_path} holds only the model; training resumes with a fresh optimizer")
            load_only_model = True
        self.load_state_dict(state_dict, load_only_model=load_only_model, strict=True)
        
    def save_checkpoint(
        self,
        log_dir: str,
        save_only_model: bool=True,
        is_final: bool=False,
        name: str=None,
    ) -> None:
        """
        Save model (and, if save_only_model is False, optimizer state) to checkpoint.
        The file is written under a temporary name and then renamed, so an interrupted
        save never leaves a truncated checkpoint.
        """
        if name is not None:
            ckpt_path = os.path.join(log_dir, name)
        elif is_final:
            ckpt_path = os.path.join(log_dir, f"checkpoint_final.pth")
        else:
            ckpt_path = os.path.join(log_dir, f"checkpoint_{self.step:05d}.pth")
        tmp_path = ckpt_path + ".tmp"
        torch.save(self.state_dict(only_model=save_only_model), tmp_path)
        os.replace(tmp_path, ckpt_path)
        logger.info(f"Saved a checkpoint to {ckpt_path}")
        
    def init_viewer(self, port: int = 8080):
        self.viewer = create_gsplat_viewer(
            self,
            port=port,
            mode="training",
            num_frames=getattr(self, "num_timesteps", 1),
        )
        self.server = self.viewer.server

    @torch.no_grad()
    def _viewer_render_fn(
        self, camera_state: nerfview.CameraState, img_wh: Tuple[int, int]
    ):
        """Callable function for the viewer."""
        W, H = img_wh
        c2w = camera_state.c2w
        K = camera_state.get_K(img_wh)
        c2w = torch.from_numpy(c2w).float().to(self.device)
        K = torch.from_numpy(K).float().to(self.device)
        
        cam = dataclass_camera(
            camtoworlds=c2w,
            camtoworlds_gt=c2w,
            Ks=K,
            H=H,
            W=W
        )
        
        gs_dict = {
            "_means": [],
            "_scales": [],
            "_quats": [],
            "_rgbs": [],
            "_opacities": [],
        }
        for class_name in ["Background"]:
            gs = self.models[class_name].get_gaussians(cam)
            if gs is None:
                continue

            for k, _ in gs.items():
                gs_dict[k].append(gs[k])
        
        for k, v in gs_dict.items():
            gs_dict[k] = torch.cat(v, dim=0)

        gs = dataclass_gs(
            _means=gs_dict["_means"],
            _scales=gs_dict["_scales"],
            _quats=gs_dict["_quats"],
            _rgbs=gs_dict["_rgbs"],
            _opacities=gs_dict["_opacities"],
            detach_keys=[],
            extras=None
        )
        
        render_colors, _, _ = rasterization(
            means=gs.means,
            quats=gs.quats,
            scales=gs.scales,
            opacities=gs.opacities.squeeze(),
            colors=gs.rgbs,
            viewmats=torch.linalg.inv(cam.camtoworlds)[None, ...],  # [C, 4, 4]
            Ks=cam.Ks[None, ...],  # [C, 3, 3]
            width=cam.W,
            height=cam.H,
            packed=self.render_cfg.packed,
            absgrad=self.render_cfg.absgrad,
            sparse_grad=self.render_cfg.sparse_grad,
            rasterize_mode="antialiased" if self.render_cfg.antialiased else "classic",
            radius_clip=4.0,  # skip GSs that have small image radius (in pixels)
        )
        return render_colors[0].cpu().numpy()