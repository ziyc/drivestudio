"""Nạp dữ liệu ảnh của camera và tạo các tensor đưa vào trainer DriveStudio.

``CameraData`` nạp ảnh, calib và mask, rồi trả dữ liệu từng khung qua ``get_image``.
``ScenePixelSource`` quản lý nhiều camera, thời gian và thông tin vật thể trong một cảnh.
Các loader trong ``recon/data/loaders`` kế thừa hai lớp này khi dựng ``DrivingDataset``.
Mask nhị phân được giữ bằng boolean trong RAM/VRAM và đổi về float32 khi lấy từng ảnh,
để giảm bộ nhớ mà giữ nguyên đầu vào loss và render. Xem ARCHITECTURE mục 2.9.
"""

from drive2sim.paths import EGO_MASKS_DIR
from typing import Dict, Tuple, List, Callable
from omegaconf import OmegaConf
from pathlib import Path
import os
import abc
import cv2
import random
import logging
import numpy as np
from tqdm import tqdm
from PIL import Image

import torch
from torch import Tensor
from drive2sim.recon.data.dataset_meta import DATASETS_CONFIG

logger = logging.getLogger()

def idx_to_3d(idx, H, W):
    """
    Converts a 1D index to a 3D index (img_id, row_id, col_id)

    Args:
        idx (int): The 1D index to convert.
        H (int): The height of the 3D space.
        W (int): The width of the 3D space.

    Returns:
        tuple: A tuple containing the 3D index (i, j, k),
                where i is the image index, j is the row index,
                and k is the column index.
    """
    i = idx // (H * W)
    j = (idx % (H * W)) // W
    k = idx % W
    return i, j, k


def get_rays(
    x: Tensor, y: Tensor, c2w: Tensor, intrinsic: Tensor
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Args:
        x: the horizontal coordinates of the pixels, shape: (num_rays,)
        y: the vertical coordinates of the pixels, shape: (num_rays,)
        c2w: the camera-to-world matrices, shape: (num_cams, 4, 4)
        intrinsic: the camera intrinsic matrices, shape: (num_cams, 3, 3)
    Returns:
        origins: the ray origins, shape: (num_rays, 3)
        viewdirs: the ray directions, shape: (num_rays, 3)
        direction_norm: the norm of the ray directions, shape: (num_rays, 1)
    """
    if len(intrinsic.shape) == 2:
        intrinsic = intrinsic[None, :, :]
    if len(c2w.shape) == 2:
        c2w = c2w[None, :, :]
    camera_dirs = torch.nn.functional.pad(
        torch.stack(
            [
                (x - intrinsic[:, 0, 2] + 0.5) / intrinsic[:, 0, 0],
                (y - intrinsic[:, 1, 2] + 0.5) / intrinsic[:, 1, 1],
            ],
            dim=-1,
        ),
        (0, 1),
        value=1.0,
    )  # [num_rays, 3]

    # rotate the camera rays w.r.t. the camera pose
    directions = (camera_dirs[:, None, :] * c2w[:, :3, :3]).sum(dim=-1)
    origins = torch.broadcast_to(c2w[:, :3, -1], directions.shape)
    # TODO: not sure if we still need direction_norm
    direction_norm = torch.linalg.norm(directions, dim=-1, keepdims=True)
    # normalize the ray directions
    viewdirs = directions / (direction_norm + 1e-8)
    return origins, viewdirs, direction_norm

def sparse_lidar_map_downsampler(lidar_depth_map, downscale_factor):
    # NOTE(ziyu): Important! 
    # This is the correct way to downsample the sparse lidar depth map.  
    raw_avg = torch.nn.functional.interpolate(
        lidar_depth_map.unsqueeze(0).unsqueeze(0),
        scale_factor=downscale_factor,
        mode="area",
    ).squeeze(0).squeeze(0)
    raw_mask = torch.nn.functional.interpolate(
        (lidar_depth_map > 1e-3).float().unsqueeze(0).unsqueeze(0),
        scale_factor=downscale_factor,
        mode="area",
    ).squeeze(0).squeeze(0)
    downsampled_lidar_map = torch.zeros_like(raw_avg)
    downsampled_lidar_map[raw_mask > 0] = raw_avg[raw_mask > 0] / raw_mask[raw_mask > 0]
    return downsampled_lidar_map

class CameraData(object):
    def __init__(
        self,
        dataset_name: str,
        data_path: str,
        cam_id: int,
        # the start timestep to load
        start_timestep: int = 0,
        # the end timestep to load
        end_timestep: int = None,
        # whether to load the dynamic masks
        load_dynamic_mask: bool = False,
        # whether to load the sky masks
        load_sky_mask: bool = False,
        # the size to load the images
        downscale_when_loading: float = 1.0,
        # whether to undistort the images
        undistort: bool = False,
        # whether to use buffer sampling
        buffer_downscale: float = 1.0,
        # whether this camera is being loaded for the checkpoint viewer
        viewer: bool = False,
        # the device to move the camera to
        device: torch.device = torch.device("cpu"),
    ):
        self.dataset_name = dataset_name
        self.cam_id = cam_id
        self.data_path = data_path
        self.start_timestep = start_timestep
        self.end_timestep = end_timestep
        self.undistort = undistort
        self.buffer_downscale = buffer_downscale
        self.device = device
        
        metadata = getattr(self, "camera_metadata", None) or DATASETS_CONFIG[dataset_name][cam_id]
        self.cam_name = metadata["camera_name"]
        self.original_size = metadata["original_size"]
        self.load_size = [
            int(self.original_size[0] / downscale_when_loading),
            int(self.original_size[1] / downscale_when_loading),
        ]
        
        # Load the images, dynamic masks, sky masks, etc.
        self.create_all_filelist()
        self.load_calibrations()
        self.images = None
        if not viewer:
            self.load_images()
        self.load_egocar_mask()

        self.dynamic_masks = None
        self.human_masks = None
        self.vehicle_masks = None
        self.sky_masks = None
        
        if load_dynamic_mask:
            self.load_dynamic_masks()
        if load_sky_mask:
            self.load_sky_masks()
        self.lidar_depth_maps = None # will be loaded by: self.load_depth()
        self.image_error_maps = None # will be built by: self.build_image_error_buffer()
        self.to(self.device)
        self.downscale_factor = 1.0
        
    @property
    def num_frames(self) -> int:
        return self.cam_to_worlds.shape[0]
    
    @property
    def HEIGHT(self) -> int:
        return self.load_size[0]

    @property
    def WIDTH(self) -> int:
        return self.load_size[1]
    
    def __len__(self):
        return self.num_frames
    
    def set_downscale_factor(self, downscale_factor: float):
        self.downscale_factor = downscale_factor
        
    def set_unique_ids(self, unique_cam_idx: int, unique_img_idx: Tensor):
        """
        unique id is the compact order of the camera index and frame index
        for example camera idx is [0, 2, 4]
        the camera index is [0, 1, 2]
        """
        self.unique_cam_idx = unique_cam_idx
        self.unique_img_idx = unique_img_idx.to(self.device)
        
    def load_calibrations(
        self,
        unique_img_idx,
        cam_to_worlds,
        intrinsics,
        distortions,
    ):
        self.unique_img_idx = unique_img_idx
        # Load the camera intrinsics, extrinsics, timestamps, etc.
        # Compute the camera-to-world matrices, ego-to-world matrices, etc.
        self.cam_to_worlds = cam_to_worlds # (num_frames, 4, 4)
        self.intrinsics = intrinsics # (num_frames, 3, 3)
        self.distortions = distortions # (num_frames, 5)

    def create_all_filelist(self):
        """
        Create file lists for all data files.
        e.g., img files, feature files, etc.
        """
        # ---- define filepaths ---- #
        img_filepaths = []
        dynamic_mask_filepaths, sky_mask_filepaths = [], []
        human_mask_filepaths, vehicle_mask_filepaths = [], []
        
        fine_mask_path = os.path.join(self.data_path, "fine_dynamic_masks")
        if os.path.exists(fine_mask_path):
            dynamic_mask_dir = "fine_dynamic_masks"
            logger.info("Using fine dynamic masks")
        else:
            dynamic_mask_dir = "dynamic_masks"
            logger.info("Using coarse dynamic masks")

        # Note: we assume all the files in waymo dataset are synchronized
        for t in range(self.start_timestep, self.end_timestep):
            img_filepaths.append(
                os.path.join(self.data_path, "images", f"{t:03d}_{self.cam_id}.jpg")
            )
            dynamic_mask_filepaths.append(
                os.path.join(
                    self.data_path, dynamic_mask_dir, "all", f"{t:03d}_{self.cam_id}.png"
                )
            )
            human_mask_filepaths.append(
                os.path.join(
                    self.data_path, dynamic_mask_dir, "human", f"{t:03d}_{self.cam_id}.png"
                )
            )
            vehicle_mask_filepaths.append(
                os.path.join(
                    self.data_path, dynamic_mask_dir, "vehicle", f"{t:03d}_{self.cam_id}.png"
                )
            )
            sky_mask_filepaths.append(
                os.path.join(self.data_path, "sky_masks", f"{t:03d}_{self.cam_id}.png")
            )
        self.img_filepaths = np.array(img_filepaths)
        self.dynamic_mask_filepaths = np.array(dynamic_mask_filepaths)
        self.human_mask_filepaths = np.array(human_mask_filepaths)
        self.vehicle_mask_filepaths = np.array(vehicle_mask_filepaths)
        self.sky_mask_filepaths = np.array(sky_mask_filepaths)
        
    def load_images(self):
        images = []
        for ix, fname in tqdm(
            enumerate(self.img_filepaths),
            desc="Loading images",
            dynamic_ncols=True,
            total=len(self.img_filepaths),
        ):
            rgb = Image.open(fname).convert("RGB")
            # resize them to the load_size
            rgb = rgb.resize(
                (self.load_size[1], self.load_size[0]), Image.BILINEAR
            )
            # undistort the images
            if self.undistort:
                if ix == 0:
                    print("undistorting rgb")
                rgb = cv2.undistort(
                    np.array(rgb),
                    self.intrinsics[ix].numpy(),
                    self.distortions[ix].numpy(),
                )
            images.append(rgb)
        # Lưu uint8 (1 byte/kênh) thay vì float32 (4 byte/kênh): tiết kiệm 75% RAM ảnh (~7,42 GiB
        # cho 6 camera x 200 khung 960x768) và đổi sang float32 [0, 1] theo từng khung ở
        # image_float() với giá trị giống hệt.
        self.images = torch.from_numpy(np.stack(images, axis=0)).to(torch.uint8)

    def image_float(self, frame_idx: int) -> Tensor:
        """Lấy ảnh RGB của một khung ở dạng float32 trong đoạn [0, 1].

        Args:
            frame_idx: Chỉ số khung trong đoạn dữ liệu đã nạp.

        Returns:
            Tensor ``(H, W, 3)`` kiểu ``float32`` trên thiết bị hiện tại của ``self.images``.
        """
        frame = self.images[frame_idx]
        if frame.dtype == torch.uint8:
            return frame.float() / 255.0
        return frame
    
    def load_egocar_mask(self):
        """Nạp mask hiệu lực của cảnh để loại thân xe khỏi loss và chấm điểm.

        Ưu tiên file cảnh, rồi xác nhận không thấy thân xe, rồi asset của dataset.
        Cảnh ảo của run trỏ ego_masks vào snapshot để tiếp tục dùng cùng dữ liệu khi resume.
        Mask được đổi về kích thước nạp và khử méo như ảnh RGB.
        """
        from drive2sim.ingest.ego_masks import effective_mask

        mask_path = effective_mask(
            Path(self.data_path), self.dataset_name, self.cam_name, self.cam_id
        )
        if mask_path is not None:
            egocar_mask = Image.open(mask_path).convert("L")
            # resize them to the load_size
            egocar_mask = egocar_mask.resize(
                (self.load_size[1], self.load_size[0]), Image.BILINEAR
            )
            if self.undistort:
                egocar_mask = cv2.undistort(
                    np.array(egocar_mask),
                    self.intrinsics[0].numpy(),
                    self.distortions[0].numpy(),
                )
            self.egocar_mask = torch.from_numpy(np.array(egocar_mask) > 0).float()
        else:
            self.egocar_mask = None
        
    def load_dynamic_masks(self) -> None:
        """Nạp mask vật động, người và xe dưới dạng boolean cho toàn bộ khung.

        Phép resize, khử méo và lấy vùng có giá trị dương giữ nguyên như trước.
        Chỉ đổi kiểu lưu trong bộ nhớ; ``get_image`` trả mask float32 cho trainer.
        Ba tensor được ghi vào ``dynamic_masks``, ``human_masks`` và ``vehicle_masks``.
        """
        dynamic_masks = []
        for ix, fname in tqdm(
            enumerate(self.dynamic_mask_filepaths),
            desc="Loading dynamic masks",
            dynamic_ncols=True,
            total=len(self.dynamic_mask_filepaths),
        ):  
            dyn_mask = Image.open(fname).convert("L")
            # resize them to the load_size
            dyn_mask = dyn_mask.resize(
                (self.load_size[1], self.load_size[0]), Image.BILINEAR
            )
            if self.undistort:
                if ix == 0:
                    print("undistorting dynamic mask")
                dyn_mask = cv2.undistort(
                    np.array(dyn_mask),
                    self.intrinsics[ix].numpy(),
                    self.distortions[ix].numpy(),
                )
            dynamic_masks.append(np.array(dyn_mask) > 0)
        self.dynamic_masks = torch.from_numpy(np.stack(dynamic_masks, axis=0))
        
        human_masks = []
        for ix, fname in tqdm(
            enumerate(self.human_mask_filepaths),
            desc="Loading human masks",
            dynamic_ncols=True,
            total=len(self.human_mask_filepaths),
        ):  
            human_mask = Image.open(fname).convert("L")
            # resize them to the load_size
            human_mask = human_mask.resize(
                (self.load_size[1], self.load_size[0]), Image.BILINEAR
            )
            if self.undistort:
                if ix == 0:
                    print("undistorting human mask")
                human_mask = cv2.undistort(
                    np.array(human_mask),
                    self.intrinsics[ix].numpy(),
                    self.distortions[ix].numpy(),
                )
            human_masks.append(np.array(human_mask) > 0)
        self.human_masks = torch.from_numpy(np.stack(human_masks, axis=0))
        
        vehicle_masks = []
        for ix, fname in tqdm(
            enumerate(self.vehicle_mask_filepaths),
            desc="Loading vehicle masks",
            dynamic_ncols=True,
            total=len(self.vehicle_mask_filepaths),
        ):  
            vehicle_mask = Image.open(fname).convert("L")
            # resize them to the load_size
            vehicle_mask = vehicle_mask.resize(
                (self.load_size[1], self.load_size[0]), Image.BILINEAR
            )
            if self.undistort:
                if ix == 0:
                    print("undistorting vehicle mask")
                vehicle_mask = cv2.undistort(
                    np.array(vehicle_mask),
                    self.intrinsics[ix].numpy(),
                    self.distortions[ix].numpy(),
                )
            vehicle_masks.append(np.array(vehicle_mask) > 0)
        self.vehicle_masks = torch.from_numpy(np.stack(vehicle_masks, axis=0))
        
    def load_sky_masks(self) -> None:
        """Nạp mask bầu trời nhị phân và giữ một byte cho mỗi pixel.

        Mask được resize bằng nearest, khử méo nếu cần rồi ghi vào ``sky_masks``.
        ``get_image`` đổi riêng khung được lấy về float32 trước khi resize hoặc trả ra.
        """
        sky_masks = []
        for ix, fname in tqdm(
            enumerate(self.sky_mask_filepaths),
            desc="Loading sky masks",
            dynamic_ncols=True,
            total=len(self.sky_mask_filepaths),
        ):
            sky_mask = Image.open(fname).convert("L")
            # resize them to the load_size
            sky_mask = sky_mask.resize(
                (self.load_size[1], self.load_size[0]), Image.NEAREST
            )
            if self.undistort:
                if ix == 0:
                    print("undistorting sky mask")
                sky_mask = cv2.undistort(
                    np.array(sky_mask),
                    self.intrinsics[ix].numpy(),
                    self.distortions[ix].numpy(),
                )
            sky_masks.append(np.array(sky_mask) > 0)
        self.sky_masks = torch.from_numpy(np.stack(sky_masks, axis=0))
        
    def load_depth(
        self,
        lidar_depth_maps: Tensor,
    ):
        self.lidar_depth_maps = lidar_depth_maps.to(self.device)
        
    def load_time(
        self,
        normalized_time: Tensor,
    ):
        self.normalized_time = normalized_time.to(self.device)
        
    def build_image_error_buffer(self) -> None:
        """
        Build the image error buffer.
        """
        # Tensor (num_frames, H // buffer_downscale, W // buffer_downscale)
        self.image_error_maps = torch.ones(
            (
                self.num_frames,
                self.HEIGHT // self.buffer_downscale,
                self.WIDTH // self.buffer_downscale,
            ),
            dtype=torch.float32,
            device=self.device,
        )
        
    def get_image_error_video(self) -> List[np.ndarray]:
        """
        Get the pixel sample weights video.
        Returns:
            frames: the pixel sample weights video.
                shape: (num_frames, H, W, 3)
        """
        # normalize the image error buffer to [0, 1]
        image_error_maps = (
            self.image_error_maps - self.image_error_maps.min()
        ) / (self.image_error_maps.max() - self.image_error_maps.min())
        
        maps = []
        loss_maps = (
            image_error_maps.detach()
            .cpu()
            .numpy()
            .reshape(
                self.num_frames,
                self.HEIGHT // self.buffer_downscale,
                self.WIDTH // self.buffer_downscale,
            )
        )
        for i in range(self.num_frames):
            maps.append(loss_maps[i])
        return maps
    
    def update_image_error_maps(self, render_results: Dict[str, Tensor]) -> None:
        """
        Update the image error buffer with the given render results.
        """
        gt_rgbs = render_results["gt_rgbs"]
        pred_rgbs = render_results["rgbs"]
        gt_rgbs = torch.from_numpy(np.stack(gt_rgbs, axis=0))
        pred_rgbs = torch.from_numpy(np.stack(pred_rgbs, axis=0))
        image_error_maps = torch.abs(gt_rgbs - pred_rgbs).mean(dim=-1)
        assert image_error_maps.shape == self.image_error_maps.shape
        if "Dynamic_opacities" in render_results:
            if len(render_results["Dynamic_opacities"]) > 0:
                dynamic_opacity = render_results["Dynamic_opacities"]
                dynamic_opacity = torch.from_numpy(np.stack(dynamic_opacity, axis=0))
                # we prioritize the dynamic objects by multiplying the error by 5
                image_error_maps[dynamic_opacity > 0.1] *= 5
        # update the image error buffer
        self.image_error_maps: Tensor = image_error_maps.to(self.device)
        logger.info(f"Updated image error buffer for camera {self.cam_id}.")

    def to(self, device: torch.device):
        """
        Move the camera to the given device.
        Args:
            device: the device to move the camera to.
        """
        self.cam_to_worlds = self.cam_to_worlds.to(device)
        self.intrinsics = self.intrinsics.to(device)
        if self.distortions is not None:
            self.distortions = self.distortions.to(device)
        if self.images is not None:
            self.images = self.images.to(device)
        if self.egocar_mask is not None:
            self.egocar_mask = self.egocar_mask.to(device)
        if self.dynamic_masks is not None:
            self.dynamic_masks = self.dynamic_masks.to(device)
        if self.human_masks is not None:
            self.human_masks = self.human_masks.to(device)
        if self.vehicle_masks is not None:
            self.vehicle_masks = self.vehicle_masks.to(device)
        if self.sky_masks is not None:
            self.sky_masks = self.sky_masks.to(device)
        if self.lidar_depth_maps is not None:
            self.lidar_depth_maps = self.lidar_depth_maps.to(device)
        if self.image_error_maps is not None:
            self.image_error_maps = self.image_error_maps.to(device)
    
    def get_image(self, frame_idx: int) -> tuple[dict[str, Tensor], dict[str, object]]:
        """Lấy ảnh, mask và tia camera cho một khung ở độ phân giải đang chọn.

        Mask boolean trong bộ nhớ được đổi về float32 riêng cho khung này trước
        khi nội suy, để loss và renderer nhận đúng dạng dữ liệu như loader cũ.

        Args:
            frame_idx: Chỉ số khung tính từ đầu đoạn dữ liệu đã nạp.

        Returns:
            Cặp ``(image_infos, cam_infos)`` chứa ảnh, mask float32, tia và calib.

        Raises:
            IndexError: Nếu chỉ số khung nằm ngoài đoạn dữ liệu đã nạp.
        """
        rgb, sky_mask = None, None
        dynamic_mask, human_mask, vehicle_mask = None, None, None
        pixel_coords, normalized_time = None, None
        egocar_mask = None
        
        if self.images is not None:
            rgb = self.image_float(frame_idx)
            if self.downscale_factor != 1.0:
                rgb = (
                    torch.nn.functional.interpolate(
                        rgb.unsqueeze(0).permute(0, 3, 1, 2),
                        scale_factor=self.downscale_factor,
                        mode="bicubic",
                        antialias=True,
                    )
                    .squeeze(0)
                    .permute(1, 2, 0)
                )
                img_height, img_width = rgb.shape[:2]
            else:
                img_height, img_width = self.HEIGHT, self.WIDTH

        x, y = torch.meshgrid(
            torch.arange(img_width),
            torch.arange(img_height),
            indexing="xy",
        )
        x, y = x.flatten(), y.flatten()
        x, y = x.to(self.device), y.to(self.device)
        # pixel coordinates
        pixel_coords = (
            torch.stack([y / img_height, x / img_width], dim=-1)
            .float()
            .reshape(img_height, img_width, 2)
        )
        if self.egocar_mask is not None:
            egocar_mask = self.egocar_mask
            if self.downscale_factor != 1.0:
                egocar_mask = (
                    torch.nn.functional.interpolate(
                        egocar_mask.unsqueeze(0).unsqueeze(0),
                        scale_factor=self.downscale_factor,
                        mode="nearest",
                    )
                    .squeeze(0)
                    .squeeze(0)
                )
        if self.sky_masks is not None:
            sky_mask = self.sky_masks[frame_idx].float()
            if self.downscale_factor != 1.0:
                sky_mask = (
                    torch.nn.functional.interpolate(
                        sky_mask.unsqueeze(0).unsqueeze(0),
                        scale_factor=self.downscale_factor,
                        mode="nearest",
                    )
                    .squeeze(0)
                    .squeeze(0)
                )
        if self.dynamic_masks is not None:
            dynamic_mask = self.dynamic_masks[frame_idx].float()
            if self.downscale_factor != 1.0:
                dynamic_mask = (
                    torch.nn.functional.interpolate(
                        dynamic_mask.unsqueeze(0).unsqueeze(0),
                        scale_factor=self.downscale_factor,
                        mode="nearest",
                    )
                    .squeeze(0)
                    .squeeze(0)
                )
        if self.human_masks is not None:
            human_mask = self.human_masks[frame_idx].float()
            if self.downscale_factor != 1.0:
                human_mask = (
                    torch.nn.functional.interpolate(
                        human_mask.unsqueeze(0).unsqueeze(0),
                        scale_factor=self.downscale_factor,
                        mode="nearest",
                    )
                    .squeeze(0)
                    .squeeze(0)
                )
        if self.vehicle_masks is not None:
            vehicle_mask = self.vehicle_masks[frame_idx].float()
            if self.downscale_factor != 1.0:
                vehicle_mask = (
                    torch.nn.functional.interpolate(
                        vehicle_mask.unsqueeze(0).unsqueeze(0),
                        scale_factor=self.downscale_factor,
                        mode="nearest",
                    )
                    .squeeze(0)
                    .squeeze(0)
                )
            
        lidar_depth_map = None
        if self.lidar_depth_maps is not None:
            lidar_depth_map = self.lidar_depth_maps[frame_idx]
            if self.downscale_factor != 1.0:
                # BUG: cannot use, need futher investigation
                # if self.data_cfg.denser_lidar_times > 1:
                #     lidar_supervision_downsample = 1 / self.data_cfg.denser_lidar_times * self.downscale_factor
                #     lidar_depth_map = sparse_lidar_map_downsampler(lidar_depth_map, lidar_supervision_downsample)
                    
                #     # resize back
                #     lidar_depth_map = (
                #         torch.nn.functional.interpolate(
                #             lidar_depth_map.unsqueeze(0).unsqueeze(0),
                #             scale_factor=self.data_cfg.denser_lidar_times,
                #             mode="bicubic",
                #         )
                #         .squeeze(0)
                #         .squeeze(0)
                #     )
                # else:
                lidar_depth_map = sparse_lidar_map_downsampler(lidar_depth_map, self.downscale_factor)

        if self.normalized_time is not None:
            normalized_time = torch.full(
                (img_height, img_width),
                self.normalized_time[frame_idx],
                dtype=torch.float32,
            )
        camera_id = torch.full(
            (img_height, img_width),
            self.cam_id,
            dtype=torch.long,
        )
        image_id = torch.full(
            (img_height, img_width),
            self.unique_img_idx[frame_idx],
            dtype=torch.long,
        )
        frame_id = torch.full(
            (img_height, img_width),
            frame_idx,
            dtype=torch.long,
        )
        c2w = self.cam_to_worlds[frame_idx]
        intrinsics = self.intrinsics[frame_idx] * self.downscale_factor
        intrinsics[2, 2] = 1.0
        origins, viewdirs, direction_norm = get_rays(x, y, c2w, intrinsics)
        origins = origins.reshape(img_height, img_width, 3)
        viewdirs = viewdirs.reshape(img_height, img_width, 3)
        direction_norm = direction_norm.reshape(img_height, img_width, 1)
        _image_infos = {
            "origins": origins,
            "viewdirs": viewdirs,
            "direction_norm": direction_norm,
            "pixel_coords": pixel_coords,
            "normed_time": normalized_time,
            "img_idx": image_id,
            "frame_idx": frame_id,
            "pixels": rgb,
            "sky_masks": sky_mask,
            "dynamic_masks": dynamic_mask,
            "human_masks": human_mask,
            "vehicle_masks": vehicle_mask,
            "egocar_masks": egocar_mask,
            "lidar_depth_map": lidar_depth_map,
        }
        if egocar_mask is not None:
            # Thân xe bị loại cả khi chấm điểm, không chỉ khỏi loss.
            _image_infos["valid_masks"] = ~egocar_mask.bool()
        image_infos = {k: v for k, v in _image_infos.items() if v is not None}
        
        cam_infos = {
            "cam_id": camera_id,
            "cam_name": self.cam_name,
            "camera_to_world": c2w,
            "height": torch.tensor(img_height, dtype=torch.long, device=c2w.device),
            "width": torch.tensor(img_width, dtype=torch.long, device=c2w.device),
            "intrinsics": intrinsics,
        }
        return image_infos, cam_infos

def scene_ego_mask(data_path: str, camera_name: str, original_size) -> "Image.Image | None":
    """Mask thân xe đi kèm cảnh: ``<cảnh>/ego_masks/<camera_name>.png`` (trắng: thân xe).

    Converter chép mask của dataset vào đây, đã biến đổi giống ảnh trong ``images/``, nên mask
    phải đúng kích thước gốc của ảnh; sai kích thước là mask của bộ camera khác, báo lỗi thay vì
    co giãn.

    Args:
        data_path: Thư mục cảnh.
        camera_name: Tên camera (``camera_id`` trong manifest).
        original_size: Kích thước gốc của ảnh, ``(cao, rộng)``.

    Returns:
        Ảnh mask mức xám, hoặc ``None`` nếu cảnh không có mask cho camera này.

    Raises:
        ValueError: Nếu mask khác kích thước ảnh.
    """
    path = os.path.join(str(data_path), "ego_masks", f"{camera_name}.png")
    if not os.path.isfile(path):
        return None
    mask = Image.open(path).convert("L")
    height, width = int(original_size[0]), int(original_size[1])
    if mask.size != (width, height):
        raise ValueError(
            f"{path}: mask {mask.size[0]}x{mask.size[1]} khác ảnh {width}x{height} của camera"
        )
    return mask


class ScenePixelSource(abc.ABC):
    """
    The base class for all pixel sources of a scene.
    """
    # define a transformation matrix to convert the opencv camera coordinate system to the dataset camera coordinate system
    data_cfg: OmegaConf = None
    # the dataset name, choose from ["waymo", "kitti", "nuscenes", "pandaset", "argoverse"]
    dataset_name: str = None
    # the dict of camera data
    camera_data: Dict[int, CameraData] = {}
    # the normalized time of all images (normalized to [0, 1]), shape: (num_frames,)
    _normalized_time: Tensor = None
    # timestep indices of frames, shape: (num_frames,)
    _timesteps: Tensor = None
    # image error buffer, (num_images, )
    image_error_buffer: Tensor = None
    # whether the buffer is computed
    image_error_buffered: bool = False
    # the downscale factor of the error buffer
    buffer_downscale: float = 1.0
    
    # -------------- object annotations
    # (num_frame, num_instances, 4, 4)
    instances_pose: Tensor = None
    # (num_instances, 3) 
    instances_size: Tensor = None
    # (num_instances, )
    instances_true_id: Tensor = None
    # (num_instances, )
    instances_model_types: Tensor = None
    # (num_frame, num_instances)
    per_frame_instance_mask: Tensor = None

    def __init__(
        self, dataset_name, pixel_data_config: OmegaConf, device: torch.device = torch.device("cpu")
    ) -> None:
        # hold the config of the pixel data
        self.dataset_name = dataset_name
        self.data_cfg = pixel_data_config
        self.device = device
        # Dict riêng cho mỗi nguồn ảnh: thuộc tính lớp ``camera_data = {}`` bị mọi nguồn ảnh trong
        # cùng tiến trình dùng chung, nguồn nạp sau ghi đè camera của nguồn trước.
        self.camera_data = {}
        self._downscale_factor = 1 / pixel_data_config.downscale
        self._old_downscale_factor = []

    @abc.abstractmethod
    def load_cameras(self) -> None:
        """
        Load the camera intrinsics, extrinsics, timestamps, etc.
        Load the images, dynamic masks, sky masks, etc.
        """
        raise NotImplementedError
    
    @abc.abstractmethod
    def load_objects(self) -> None:
        """
        Load the object annotations.
        """
        raise NotImplementedError

    def load_data(self) -> None:
        """
        A general function to load all data.
        """
        self.load_cameras()
        self.build_image_error_buffer()
        logger.info("[Pixel] All Pixel Data loaded.")
        
        if self.data_cfg.load_objects:
            self.load_objects()
            logger.info("[Pixel] All Object Annotations loaded.")
        
        # set initial downscale factor
        for cam_id in self.camera_list:
            self.camera_data[cam_id].set_downscale_factor(self._downscale_factor)

    def to(self, device: torch.device) -> "ScenePixelSource":
        """
        Move the dataset to the given device.
        Args:
            device: the device to move the dataset to.
        """
        self.device = device
        if self._timesteps is not None:
            self._timesteps = self._timesteps.to(device)
        if self._normalized_time is not None:
            self._normalized_time = self._normalized_time.to(device)
        if self.instances_pose is not None:
            self.instances_pose = self.instances_pose.to(device)
        if self.instances_size is not None:
            self.instances_size = self.instances_size.to(device)
        if self.per_frame_instance_mask is not None:
            self.per_frame_instance_mask = self.per_frame_instance_mask.to(device)
        if self.instances_model_types is not None:
            self.instances_model_types = self.instances_model_types.to(device)
        return self

    def get_aabb(self) -> Tensor:
        """
        Returns:
            aabb_min, aabb_max: the min and max of the axis-aligned bounding box of the scene
        Note:
            We compute the coarse aabb by using the front camera positions / trajectories. We then
            extend this aabb by 40 meters along horizontal directions and 20 meters up and 5 meters
            down along vertical directions.
        """
        front_camera_trajectory = self.front_camera_trajectory

        # compute the aabb
        aabb_min = front_camera_trajectory.min(dim=0)[0]
        aabb_max = front_camera_trajectory.max(dim=0)[0]

        # extend aabb by 40 meters along forward direction and 40 meters along the left/right direction
        # aabb direction: x, y, z: front, left, up
        aabb_max[0] += 40
        aabb_max[1] += 40
        # when the car is driving uphills
        aabb_max[2] = min(aabb_max[2] + 20, 20)

        # for waymo, there will be a lot of waste of space because we don't have images in the back,
        # it's more reasonable to extend the aabb only by a small amount, e.g., 5 meters
        # we use 40 meters here for a more general case
        aabb_min[0] -= 40
        aabb_min[1] -= 40
        # when a car is driving downhills
        aabb_min[2] = max(aabb_min[2] - 5, -5)
        aabb = torch.tensor([*aabb_min, *aabb_max])
        logger.info(f"[Pixel] Auto AABB from camera: {aabb}")
        return aabb
    
    @property
    def front_camera_trajectory(self) -> Tensor:
        """
        Returns:
            the front camera trajectory.
        """
        # drive2sim: camera đầu tiên của split, không phải camera số 0 (split chỉ có camera mắt cá
        # image_02, image_03 của KITTI-360 không có camera 0)
        front_camera = self.camera_data[next(iter(self.camera_data))]
        assert (
            front_camera.cam_to_worlds is not None
        ), "Camera poses not loaded, cannot compute front camera trajectory."
        return front_camera.cam_to_worlds[:, :3, 3]
    
    def parse_img_idx(self, img_idx: int) -> Tuple[int, int]:
        """
        Parse the image index to the camera index and frame index.
        Args:
            img_idx: the image index.
        Returns:
            cam_idx: the camera index.
            frame_idx: the frame index.
        """
        unique_cam_idx = img_idx % self.num_cams
        frame_idx = img_idx // self.num_cams
        return unique_cam_idx, frame_idx

    def get_image(self, img_idx: int) -> Dict[str, Tensor]:
        """
        Get the rays for rendering the given image index.
        Args:
            img_idx: the image index.
        Returns:
            a dict containing the rays for rendering the given image index.
        """
        unique_cam_idx, frame_idx = self.parse_img_idx(img_idx)
        for cam_id in self.camera_list:
            if unique_cam_idx == self.camera_data[cam_id].unique_cam_idx:
                return self.camera_data[cam_id].get_image(frame_idx)

    @property
    def camera_list(self) -> List[int]:
        """
        Returns:
            the list of camera indices
        """
        return self.data_cfg.cameras
    
    @property
    def num_cams(self) -> int:
        """
        Returns:
            the number of cameras in the dataset
        """
        return len(self.data_cfg.cameras)
    
    @property
    def num_frames(self) -> int:
        """
        Returns:
            the number of frames in the dataset
        """
        return len(self._timesteps)
    
    @property
    def num_timesteps(self) -> int:
        """
        Returns:
            the number of image timesteps in the dataset
        """
        return len(self._timesteps)

    @property
    def num_imgs(self) -> int:
        """
        Returns:
            the number of images in the dataset
        """
        return self.num_cams * self.num_frames

    @property
    def timesteps(self) -> Tensor:
        """
        Returns:
            the integer timestep indices of all images,
            shape: (num_imgs,)
        Note:
            the difference between timestamps and timesteps is that
            timestamps are the actual timestamps (minus 1e9) of images
            while timesteps are the integer timestep indices of images.
        """
        return self._timesteps

    @property
    def normalized_time(self) -> Tensor:
        """
        Returns:
            the normalized timestamps of all images
            (normalized to the range [0, 1]),
            shape: (num_imgs,)
        """
        return self._normalized_time

    def register_normalized_timestamps(self) -> None:
        # normalized timestamps are between 0 and 1
        normalized_time = (self._timesteps - self._timesteps.min()) / (
            self._timesteps.max() - self._timesteps.min()
        )
        
        self._normalized_time = normalized_time.to(self.device)
        self._unique_normalized_timestamps = self._normalized_time.unique()

    def find_closest_timestep(self, normed_timestamp: float) -> int:
        """
        Find the closest timestep to the given timestamp.
        Args:
            normed_timestamp: the normalized timestamp to find the closest timestep for.
        Returns:
            the closest timestep to the given timestamp.
        """
        return torch.argmin(
            torch.abs(self._normalized_time - normed_timestamp)
        )
    
    def propose_training_image(
        self,
        candidate_indices: Tensor = None,
    ) -> Dict[str, Tensor]:
        if random.random() < self.buffer_ratio and self.image_error_buffered:
            # sample according to the image error buffer
            image_mean_error = self.image_error_buffer[candidate_indices]
            start_enhance_weight = self.data_cfg.sampler.get('start_enhance_weight', 1)
            if start_enhance_weight > 1:
                # increase the error of the first 10% frames
                frame_num = int(self.num_imgs / self.num_cams)
                error_weight = torch.cat((
                    torch.linspace(start_enhance_weight, 1, int(frame_num * 0.1)),
                    torch.ones(frame_num - int(frame_num * 0.1))
                ))
                error_weight = error_weight[..., None].repeat(1, self.num_cams).reshape(-1)
                error_weight = error_weight[candidate_indices].to(self.device)
                
                image_mean_error = image_mean_error * error_weight
            idx = torch.multinomial(
                image_mean_error, 1, replacement=False
            ).item()
            img_idx = candidate_indices[idx]
        else:
            # random sample one from candidate_indices
            img_idx = random.choice(candidate_indices)
            
        return img_idx
        
    def build_image_error_buffer(self) -> None:
        """
        Build the image error buffer.
        """
        if self.buffer_ratio > 0:
            for cam_id in self.camera_list:
                self.camera_data[cam_id].build_image_error_buffer()
        else:
            logger.info("Not building image error buffer because buffer_ratio <= 0.")
        
    def update_image_error_maps(self, render_results: Dict[str, Tensor]) -> None:
        """
        Update the image error buffer with the given render results for each camera.
        """
        # (img_num, )
        image_error_buffer = torch.zeros(self.num_imgs, device=self.device)
        image_cam_id = torch.from_numpy(np.stack(render_results["cam_ids"], axis=0))
        for cam_id in self.camera_list:
            cam_name = self.camera_data[cam_id].cam_name
            gt_rgbs, pred_rgbs = [], []
            Dynamic_opacities = []
            for img_idx, img_cam in enumerate(render_results["cam_names"]):
                if img_cam == cam_name:
                    gt_rgbs.append(render_results["gt_rgbs"][img_idx])
                    pred_rgbs.append(render_results["rgbs"][img_idx])
                    if "Dynamic_opacities" in render_results:
                        Dynamic_opacities.append(render_results["Dynamic_opacities"][img_idx])
            
            camera_results = {
                "gt_rgbs": gt_rgbs,
                "rgbs": pred_rgbs,
            }
            if len(Dynamic_opacities) > 0:
                camera_results["Dynamic_opacities"] = Dynamic_opacities
            self.camera_data[cam_id].update_image_error_maps(
                camera_results
            )
            
            # update the image error buffer
            image_error_buffer[image_cam_id == cam_id] = \
                self.camera_data[cam_id].image_error_maps.mean(dim=(1, 2))
            
                
        self.image_error_buffer = image_error_buffer
        self.image_error_buffered = True
        logger.info("Successfully updated image error buffer")

    def get_image_error_video(self, layout: Callable) -> List[np.ndarray]:
        """
        Get the image error buffer video.
        Returns:
            frames: the pixel sample weights video.
        """
        per_cam_video = {}
        for cam_id in self.camera_list:
            per_cam_video[cam_id] = self.camera_data[cam_id].get_image_error_video()
        
        all_error_images = []
        all_cam_names = []
        for frame_id in range(self.num_frames):
            for cam_id in self.camera_list:
                all_error_images.append(per_cam_video[cam_id][frame_id])
                all_cam_names.append(self.camera_data[cam_id].cam_name)
                
        merged_list = []
        for i in range(len(all_error_images) // self.num_cams):
            frames = all_error_images[
                i
                * self.num_cams : (i + 1)
                * self.num_cams
            ]
            frames = [
                np.stack([frame, frame, frame], axis=-1) for frame in frames
            ]
            cam_names = all_cam_names[
                i
                * self.num_cams : (i + 1)
                * self.num_cams
            ]
            tiled_img = layout(frames, cam_names)
            merged_list.append(tiled_img)
        
        merged_video = np.stack(merged_list, axis=0)
        merged_video -= merged_video.min()
        merged_video /= merged_video.max()
        merged_video = np.clip(merged_video * 255, 0, 255).astype(np.uint8)
        return merged_video

    @property
    def downscale_factor(self) -> float:
        """
        Returns:
            downscale_factor: the downscale factor of the images
        """
        return self._downscale_factor

    def update_downscale_factor(self, downscale: float) -> None:
        """
        Args:
            downscale: the new downscale factor
        Updates the downscale factor
        """
        self._old_downscale_factor.append(self._downscale_factor)
        self._downscale_factor = downscale
        for cam_id in self.camera_list:
            self.camera_data[cam_id].set_downscale_factor(self._downscale_factor)

    def reset_downscale_factor(self) -> None:
        """
        Resets the downscale factor to the original value
        """
        assert len(self._old_downscale_factor) > 0, "No downscale factor to reset to"
        self._downscale_factor = self._old_downscale_factor.pop()
        for cam_id in self.camera_list:
            self.camera_data[cam_id].set_downscale_factor(self._downscale_factor)

    @property
    def buffer_ratio(self) -> float:
        """
        Returns:
            buffer_ratio: the ratio of the rays sampled from the image error buffer
        """
        return self.data_cfg.sampler.buffer_ratio
    
    @property
    def buffer_downscale(self) -> float:
        """
        Returns:
            buffer_downscale: the downscale factor of the image error buffer
        """
        return self.data_cfg.sampler.buffer_downscale
    
    # drive2sim: tách cấu hình camera ảo và dựng từng khung ra khỏi vòng lặp để Renderer L2 dùng chung.
    def prepare_virtual_camera(
        self,
        dataset_type=None,
        camera_model=None,
        camera_id=None,
        height=None,
        width=None,
        fov=None,
        radial_coeffs=None,
        ftheta_parameters=None,
        render_mode=None,
        intrinsics=None,
        fisheye_max_angle=None,
    ):
        """Chuẩn bị K, tia pixel và mask hợp lệ một lần cho một cấu hình camera ảo.

        Giữ nguyên công thức co K và tạo K theo ``fov`` của ``prepare_novel_view_render_data`` khi
        không truyền ``intrinsics``; khi ``Renderer`` L2 truyền ma trận ``intrinsics`` 3×3 tường
        minh (không có ``fov``) thì giữ đúng K đó (kể cả với camera fisheye đã train).
        """
        import json
        from drive2sim.recon.utils.geometry import camera_model_rays, scale_ftheta_calibration

        if camera_id is None:
            if dataset_type == 'argoverse':
                camera_id = 1
            else:
                camera_id = self.camera_list[0]
        source = self.camera_data[camera_id]
        H, W = int(height or source.HEIGHT), int(width or source.WIDTH)
        if H <= 0 or W <= 0:
            raise ValueError('Virtual camera dimensions must be positive')
        source_model = getattr(source, 'camera_model', 'pinhole')
        model = camera_model or source_model
        if model not in ('pinhole', 'fisheye', 'ftheta'):
            raise ValueError('camera_model must be pinhole, fisheye or ftheta')
        K = source.intrinsics[0].to(self.device).clone()
        K[0] *= W / source.WIDTH
        K[1] *= H / source.HEIGHT
        radial = None
        params = None
        if model == 'ftheta':
            params = ftheta_parameters
            if isinstance(params, str):
                with open(params) as stream:
                    params = json.load(stream)
            if params is None:
                params = getattr(source, 'ftheta_parameters', None)
            if params is None:
                raise ValueError(
                    'FTheta virtual rendering requires ftheta_parameters (JSON path or calibration mapping)'
                )
            if fov is not None:
                raise ValueError('FTheta uses its calibration, not a separate fov override')
            params = scale_ftheta_calibration(params, W, H)
            K = torch.eye(3, device=self.device)
            K[:2, 2] = K.new_tensor(params['principal_point']) + 0.5
        elif model == 'fisheye':
            radial = K.new_tensor(radial_coeffs if radial_coeffs is not None else [0.0] * 4)
            if radial.shape != (4,) or not torch.isfinite(radial).all():
                raise ValueError('OpenCV fisheye requires four finite radial_coeffs')
            if intrinsics is not None and fov is None:
                K = torch.as_tensor(intrinsics, dtype=K.dtype, device=self.device).reshape(3, 3).clone()
            else:
                fov = 180.0 if fov is None else float(fov)
                if not 0 < fov <= 180:
                    raise ValueError('OpenCV fisheye fov must be in (0, 180] degrees')
                angle = np.radians(fov) / 2
                radius = angle * (
                    1 + sum(float(k) * angle ** (2 * i + 2) for i, k in enumerate(radial))
                )
                if radius <= 0:
                    raise ValueError('Fisheye calibration produces a nonpositive image radius')
                K[0, 0] = K[1, 1] = W / (2 * radius)
                K[:2, 2] = K.new_tensor([W / 2, H / 2])
        elif intrinsics is not None and fov is None:
            K = torch.as_tensor(intrinsics, dtype=K.dtype, device=self.device).reshape(3, 3).clone()
        elif fov is not None or source_model != 'pinhole':
            fov = 90.0 if fov is None else float(fov)
            if not 0 < fov < 180:
                raise ValueError('Pinhole fov must be in (0, 180) degrees')
            K[0, 0] = K[1, 1] = W / (2 * np.tan(np.radians(fov) / 2))
            K[:2, 2] = K.new_tensor([W / 2, H / 2])
        ray_kwargs = {}
        if fisheye_max_angle is not None:
            ray_kwargs['fisheye_max_angle'] = float(fisheye_max_angle)
        rays, valid = camera_model_rays(H, W, K, model, radial, params, **ray_kwargs)
        y, x = torch.meshgrid(
            torch.arange(H, device=self.device), torch.arange(W, device=self.device), indexing='ij'
        )
        return {
            'source': source,
            'H': H,
            'W': W,
            'K': K,
            'model': model,
            'radial': radial,
            'params': params,
            'render_mode': render_mode,
            'rays': rays,
            'valid': valid,
            'pixel_coords': torch.stack((y / H, x / W), -1),
            'egocar_masks': (~valid).float(),
        }

    # drive2sim: dựng cam_infos và image_infos cho một khung từ frame_idx tường minh.
    def novel_view_frame(self, pose, frame_idx, prepared, normed_time=None):
        """Dựng dict ``cam_infos`` và ``image_infos`` cho một pose ở khung ``frame_idx``."""
        pose = torch.as_tensor(pose, dtype=torch.float32, device=self.device).reshape(4, 4)
        frame_idx = int(frame_idx)
        H, W = prepared['H'], prepared['W']
        rays = prepared['rays']
        source = prepared['source']
        time = frame_idx / max(self.num_frames - 1, 1) if normed_time is None else float(normed_time)
        return {
            'cam_infos': {
                'camera_to_world': pose,
                'intrinsics': prepared['K'],
                'height': H,
                'width': W,
                'camera_model': prepared['model'],
                'radial_coeffs': prepared['radial'],
                'ftheta_parameters': prepared['params'],
                'render_mode': prepared['render_mode'],
                'shutter_type': 'GLOBAL',
            },
            'image_infos': {
                'origins': pose[:3, 3].expand(H, W, 3),
                'viewdirs': rays @ pose[:3, :3].T,
                'direction_norm': torch.ones_like(rays[..., :1]),
                'img_idx': torch.full(
                    (H, W),
                    frame_idx * self.num_cams + int(source.unique_cam_idx),
                    dtype=torch.long,
                    device=self.device,
                ),
                'frame_idx': torch.full(
                    (H, W),
                    frame_idx,
                    dtype=torch.long,
                    device=self.device,
                ),
                'normed_time': torch.full((H, W), time, device=self.device),
                'pixel_coords': prepared['pixel_coords'],
                'egocar_masks': prepared['egocar_masks'],
            },
        }

    def prepare_novel_view_render_data(
        self,
        dataset_type,
        traj,
        camera_model=None,
        camera_id=None,
        height=None,
        width=None,
        fov=None,
        radial_coeffs=None,
        ftheta_parameters=None,
        render_mode=None,
    ):
        """Yield virtual-camera frames without materializing a full video in memory.

        FTheta calibration may be a JSON path or a mapping. With no override,
        use the selected dataset camera model/calibration. Virtual cameras use
        a global shutter; recorded-camera evaluation retains capture timing.
        """
        # drive2sim: gọi lại prepare_virtual_camera + novel_view_frame để giữ đúng kết quả cũ
        prepared = self.prepare_virtual_camera(
            dataset_type=dataset_type,
            camera_model=camera_model,
            camera_id=camera_id,
            height=height,
            width=width,
            fov=fov,
            radial_coeffs=radial_coeffs,
            ftheta_parameters=ftheta_parameters,
            render_mode=render_mode,
        )
        for i, pose in enumerate(traj):
            time = i / max(len(traj) - 1, 1)
            frame_idx = round(time * (self.num_frames - 1))
            yield self.novel_view_frame(pose, frame_idx, prepared, normed_time=time)
