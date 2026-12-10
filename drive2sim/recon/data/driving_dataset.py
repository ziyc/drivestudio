from typing import Dict, Union, Literal
import logging
import json
import os
import cv2
import numpy as np
from tqdm import trange, tqdm
from omegaconf import OmegaConf

import torch
from torch import Tensor

from drive2sim.recon.models.gaussians.basics import *
from drive2sim.recon.data.base.scene_dataset import ModelType
from drive2sim.recon.data.base.scene_dataset import SceneDataset
from drive2sim.recon.data.base.split_wrapper import SplitWrapper
from drive2sim.recon.data.calib_perturb import apply_calib_perturb  # drive2sim
from drive2sim.recon.data.split_indices import split_indices
from drive2sim.recon.utils.visualization import get_layout
from drive2sim.recon.utils.geometry import nearest_depth_map, transform_points
from drive2sim.recon.utils.camera import get_interp_novel_trajectories
from drive2sim.recon.utils.misc import export_points_to_ply, import_str

logger = logging.getLogger()

DEBUG_PCD=False
if DEBUG_PCD:
    DEBUG_OUTPUT_DIR="debug"
    os.makedirs(DEBUG_OUTPUT_DIR, exist_ok=True)

NAME_TO_NODE = {
    "RigidNodes": ModelType.RigidNodes,
    "SMPLNodes": ModelType.SMPLNodes,
    "DeformableNodes": ModelType.DeformableNodes
}

class DrivingDataset(SceneDataset):
    def __init__(
        self,
        data_cfg: OmegaConf,
    ) -> None:
        super().__init__(data_cfg)
        
        # AVAILABLE DATASETS:
        #   Waymo:    5 Cameras
        #   KITTI:    2 Cameras
        #   NuScenes: 6 Cameras
        #   ArgoVerse:7 Cameras
        #   PandaSet: 6 Cameras
        #   NuPlan:   8 Cameras
        self.type = self.data_cfg.dataset
        if self.data_cfg.get("viewer", False):
            self.data_cfg.pixel_source.viewer = True
            self.data_cfg.pixel_source.load_dynamic_mask = False
            self.data_cfg.pixel_source.load_sky_mask = False
            self.data_cfg.pixel_source.load_objects = False
            self.data_cfg.pixel_source.load_smpl = False
            self.data_cfg.pixel_source.undistort = False
            self.data_cfg.lidar_source.load_lidar = False
        try: # For Waymo, NuScenes, ArgoVerse, PandaSet
            self.data_path = os.path.join(
                self.data_cfg.data_root,
                f"{int(self.scene_idx):03d}"
            )
        except: # For KITTI, NuPlan
            self.data_path = os.path.join(self.data_cfg.data_root, self.scene_idx)
            
        assert os.path.exists(self.data_path), f"{self.data_path} does not exist"
        if os.path.exists(os.path.join(self.data_path, "ego_pose")):
            total_frames = len(os.listdir(os.path.join(self.data_path, "ego_pose")))
        elif os.path.exists(os.path.join(self.data_path, "lidar_pose")):
            total_frames = len(os.listdir(os.path.join(self.data_path, "lidar_pose")))
        else:
            raise ValueError("Unable to determine the total number of frames. Neither 'ego_pose' nor 'lidar_pose' directories found.")

        # ---- find the number of synchronized frames ---- #
        if self.data_cfg.end_timestep == -1:
            end_timestep = total_frames - 1
        else:
            end_timestep = self.data_cfg.end_timestep
        # to make sure the last timestep is included
        self.end_timestep = end_timestep + 1
        self.start_timestep = self.data_cfg.start_timestep
        
        # ---- create layout for visualization ---- #
        self.layout = get_layout(self.type)

        # ---- create data source ---- #
        self.pixel_source, self.lidar_source = self.build_data_source()
        assert self.pixel_source is not None, "Must have pixel source"
        if self.lidar_source is not None:
            self.project_lidar_pts_on_images(
                delete_out_of_view_points=True
            )
        self.depth_geometry = None
        depth_path = self.data_cfg.get("depth_geometry", None)
        if depth_path:
            self._load_depth_geometry(depth_path)
        self.aabb = self.get_aabb()

        # ---- define train and test indices ---- #
        # note that the timestamps of the pixel source and the lidar source are the same in waymo dataset
        (
            self.train_timesteps,
            self.test_timesteps,
            self.train_indices,
            self.test_indices,
        ) = self.split_train_test()

        # ---- create split wrappers ---- #
        image_sets = self.build_split_wrapper()
        self.train_image_set, self.test_image_set, self.full_image_set = image_sets
        
        # debug use
        # self.seg_dynamic_instances_in_lidar_frame(-1, frame_idx=0)
        # self.get_init_objects()
        
    @property
    def instance_num(self):
        # drive2sim: load_objects False (or a scene without boxes) leaves no instances; the
        # scene-graph trainer then drops the empty RigidNodes/DeformableNodes classes.
        if getattr(self.pixel_source, "instances_pose", None) is None:
            return 0
        return len(self.pixel_source.instances_pose[0])
    
    @property
    def frame_num(self):
        return self.pixel_source.num_frames
    
    def get_instance_infos(self):
        return (
            self.pixel_source.instances_pose.clone(),
            self.pixel_source.instances_size.clone(),
            self.pixel_source.instances_model_types.clone(),
            self.pixel_source.per_frame_instance_mask.clone()
        )

    def build_split_wrapper(self):
        train_image_set = SplitWrapper(
            datasource=self.pixel_source,
            # train_indices are img indices, so the length is num_cams * num_train_timesteps
            split_indices=self.train_indices,
            split="train",
        )
        full_image_set = SplitWrapper(
            datasource=self.pixel_source,
            # cover all the images
            split_indices=np.arange(self.pixel_source.num_imgs).tolist(),
            split="full",
        )
        test_image_set = None
        if len(self.test_indices) > 0:
            test_image_set = SplitWrapper(
                datasource=self.pixel_source,
                # test_indices are img indices, so the length is num_cams * num_test_timesteps
                split_indices=self.test_indices,
                split="test",
            )
        image_sets = (train_image_set, test_image_set, full_image_set)
        return image_sets

    def build_data_source(self):
        """
        Create the data source for the dataset.
        """
        # ---- create pixel source ---- #
        pixel_source = import_str(self.data_cfg.pixel_source.type)(
            self.data_cfg.dataset,
            self.data_cfg.pixel_source,
            self.data_path,
            self.start_timestep,
            self.end_timestep,
            device=self.device,
        )
        pixel_source.to(self.device)
        # drive2sim: lệch calibration có kiểm soát cho sensitivity analysis (calib_perturb.py);
        # áp trước khi chiếu LiDAR lên ảnh nên LiDAR cũng thấy pose đã lệch.
        for applied in apply_calib_perturb(pixel_source, self.data_cfg.pixel_source):
            logger.info(
                "calib_perturb: camera %s lệch %.3f độ, %.3f m", applied["camera"],
                applied["rot_deg"], applied["trans_m"],
            )
        
        # ---- create lidar source ---- #
        lidar_source = None
        if self.data_cfg.lidar_source.load_lidar:
            lidar_source = import_str(self.data_cfg.lidar_source.type)(
                self.data_cfg.lidar_source,
                self.data_path,
                self.start_timestep,
                self.end_timestep,
                device=self.device,
            )
            lidar_source.to(self.device)
            assert (pixel_source._unique_normalized_timestamps - lidar_source._unique_normalized_timestamps).abs().sum().item() == 0., \
                "The timestamps of the pixel source and the lidar source are not synchronized"
        return pixel_source, lidar_source
    
    def _load_depth_geometry(self, artifact_path: str) -> None:
        """Nạp điểm G2 và đổi từ world chuẩn sang world thật của loader hiện tại.

        Dùng camera chung đầu tiên để suy phép đổi world, vì nuScenes dùng gốc camera
        còn KITTI dùng gốc ego. Không tạo ``SceneLidarSource`` và không nạp depth model vào
        loader. Artifact chỉ chứa ảnh train nên điểm khởi tạo không nhìn ảnh đánh giá.

        Args:
            artifact_path: Thư mục artifact chứa điểm và metadata G2.

        Raises:
            ValueError: Nếu artifact không có camera chung hoặc sai quy ước hệ toạ độ.
        """
        with open(os.path.join(artifact_path, "depth_index.json"), encoding="utf-8") as stream:
            metadata = json.load(stream)
        if metadata.get("coordinate_system") != "canonical_world":
            raise ValueError("depth geometry must use canonical_world coordinates")
        alignment = None
        for cam_id, camera in self.pixel_source.camera_data.items():
            for offset in range(self.end_timestep - self.start_timestep):
                key = f"{self.start_timestep + offset:03d}_{cam_id}"
                if key in metadata["camera_poses"]:
                    canonical_pose = torch.tensor(metadata["camera_poses"][key],
                                                  dtype=torch.float32, device=self.device)
                    alignment = camera.cam_to_worlds[offset] @ torch.linalg.inv(canonical_pose)
                    break
            if alignment is not None:
                break
        if alignment is None:
            raise ValueError("depth geometry has no camera shared with this split")
        with np.load(os.path.join(artifact_path, "points_init.npz")) as arrays:
            points = torch.from_numpy(arrays["points"].copy()).float().to(self.device)
            colors = torch.from_numpy(arrays["colors"].copy()).float().to(self.device)
            frames = torch.from_numpy(arrays["frame_indices"].copy()).long().to(self.device)
        selected = (frames >= self.start_timestep) & (frames < self.end_timestep)
        points = transform_points(points[selected], alignment)
        self.depth_geometry = (points, colors[selected], frames[selected] - self.start_timestep)

    def _initialization_frame(self, frame_idx: int) -> tuple:
        """Đọc điểm và màu khởi tạo từ G2 hoặc LiDAR thật của một khung.

        Args:
            frame_idx: Chỉ số khung tương đối với đầu split.

        Returns:
            Hai tensor điểm world N×3 và màu RGB N×3.
        """
        geometry = getattr(self, "depth_geometry", None)
        if geometry is not None:
            points, colors, frames = geometry
            mask = frames == frame_idx
            return points[mask], colors[mask]
        lidar = self.lidar_source.get_lidar_rays(frame_idx)
        points = lidar["lidar_origins"] + lidar["lidar_viewdirs"] * lidar["lidar_ranges"]
        return points, self.lidar_source.colors[lidar["lidar_mask"]]

    def get_lidar_samples(
        self, 
        num_samples: float = None,
        downsample_factor: float = None,
        return_color=False,
        return_normalized_time=False,
        device: torch.device = torch.device("cpu")
        ) -> Tensor:
        geometry = getattr(self, "depth_geometry", None)
        if geometry is not None:
            points, colors, frames = geometry
            count = int(len(points) / downsample_factor) if downsample_factor else num_samples
            if count is None:
                raise ValueError("provide num_samples or downsample_factor")
            indices = torch.randperm(len(points), device=points.device)[:int(count)]
            times = frames[indices].float() / max(1, self.frame_num - 1)
            return (points[indices].to(device),
                    colors[indices].to(device) if return_color else None,
                    times[:, None].to(device) if return_normalized_time else None)
        assert self.lidar_source is not None, "Must have lidar source if you want to get init pcd"
        assert (num_samples is None) != (downsample_factor is None), \
            "Must provide either num_samples or downsample_factor, but not both"
        if downsample_factor is not None:
            num_samples = int(len(self.lidar_source.pts_xyz) / downsample_factor)
        if num_samples > len(self.lidar_source.pts_xyz):
            logger.warning(f"num_samples {num_samples} is larger than the number of points {len(self.lidar_source.pts_xyz)}")
            num_samples = len(self.lidar_source.pts_xyz)
        
        # randomly sample points
        sampled_idx = torch.randperm(len(self.lidar_source.pts_xyz))[:num_samples]
        sampled_pts = self.lidar_source.pts_xyz[sampled_idx].to(device)
        
        # get color if needed
        sampled_color = None
        if return_color:
            sampled_color = self.lidar_source.colors[sampled_idx].to(device)
        
        sampled_time = None
        if return_normalized_time:
            sampled_time = self.lidar_source._normalized_time[sampled_idx].to(device)
            sampled_time = sampled_time[..., None]
        
        return sampled_pts, sampled_color, sampled_time
    
    def seg_dynamic_instances_in_lidar_frame(
        self,
        instance_ids: Union[int, list],
        frame_idx: int
        ):
        if isinstance(instance_ids, int):
            instance_num = len(self.pixel_source.instances_pose[frame_idx])
            assert instance_ids < instance_num, f"instance_id {instance_ids} is larger than the number of instances {instance_num}"
            if instance_ids == -1:
                instance_ids = list(range(instance_num))
            else:
                instance_ids = [instance_ids]
        elif isinstance(instance_ids, list):
            instance_ids = instance_ids
        
        # get the lidar points
        lidar_dict = self.lidar_source.get_lidar_rays(frame_idx)
        lidar_pts = lidar_dict["lidar_origins"] + lidar_dict["lidar_viewdirs"] * lidar_dict["lidar_ranges"]
        valid_mask = torch.zeros_like(lidar_pts[:, 0]).bool()
        for instance_id in instance_ids:
            is_valid_instance = self.pixel_source.per_frame_instance_mask[frame_idx, instance_id]
            if not is_valid_instance:
                continue
            # get the pose of the instance at the given frame
            o2w = self.pixel_source.instances_pose[frame_idx, instance_id]
            o_size = self.pixel_source.instances_size[instance_id]
            
            # transform the lidar points to the instance's coordinate system
            # instance_pose [4, 4], pts [N, 3]
            w2o = torch.inverse(o2w)
            o_pts = transform_points(lidar_pts, w2o)
            # get the mask of the points that are inside the instance's bounding box
            mask = (
                (o_pts[:, 0] > -o_size[0] / 2)
                & (o_pts[:, 0] < o_size[0] / 2)
                & (o_pts[:, 1] > -o_size[1] / 2)
                & (o_pts[:, 1] < o_size[1] / 2)
                & (o_pts[:, 2] > -o_size[2] / 2)
                & (o_pts[:, 2] < o_size[2] / 2)
            )
            valid_mask = valid_mask | mask

        valid_points = lidar_pts[valid_mask]
        valid_colors = self.lidar_source.colors[lidar_dict["lidar_mask"]][valid_mask]
        
        if DEBUG_PCD:
            export_points_to_ply(
                valid_points,
                valid_colors,
                save_path=os.path.join(DEBUG_OUTPUT_DIR, "vehicle_lidar_pts.ply")
            )
            export_points_to_ply(
                lidar_pts,
                self.lidar_source.colors[lidar_dict["lidar_mask"]],
                save_path=os.path.join(DEBUG_OUTPUT_DIR, "lidar_pts.ply")
            )
        
    def get_init_objects(
        self,
        cur_node_type: Literal["RigidNodes", "DeformableNodes"],
        instance_max_pts: int = 5000,
        only_moving: bool = True,
        traj_length_thres: float = 0.5,
        exclude_smpl: bool = False,
        ) -> dict[int, dict[str, object]]:
        """Gom điểm và màu LiDAR để khởi tạo các vật thể cùng loại node.

        Điểm được đưa vào hệ toạ độ từng vật, giới hạn số lượng và có thể lọc
        theo độ dài quỹ đạo. Bảng màu LiDAR của một khung được dùng lại cho mọi
        vật trong khung đó; phép lọc màu không phụ thuộc bounding box của vật.

        Args:
            cur_node_type: Loại node cần khởi tạo, ``RigidNodes`` hoặc ``DeformableNodes``.
            instance_max_pts: Số điểm tối đa mỗi vật; vượt mức thì lấy mẫu ngẫu nhiên.
            only_moving: Chỉ giữ vật có quỹ đạo dài hơn ngưỡng nếu bật.
            traj_length_thres: Ngưỡng độ dài quỹ đạo, đơn vị mét; KITTI luôn dùng 5 mét.
            exclude_smpl: Loại người đã có SMPL khi khởi tạo ``DeformableNodes``.

        Returns:
            Dict theo chỉ số vật, chứa điểm trong hệ vật, màu, số điểm, pose,
            kích thước và mask các khung mà vật xuất hiện.

        Raises:
            AssertionError: Nếu bật ``exclude_smpl`` cho loại node khác ``DeformableNodes``
                khi xét một vật đang hoạt động thuộc loại đó.
        """
        if self.type == "KITTI":
            traj_length_thres = 5.0
            logger.info(f"For KITTI dataset, the trajectory length threshold is set \
                to {traj_length_thres} to filter out noisy short trajectories of static objects")

        instance_dict = {}
        for fi in range(self.frame_num):
            lidar_pts, frame_colors = None, None
            for ins_id in range(self.instance_num):
                instance_active = self.pixel_source.per_frame_instance_mask[fi, ins_id]
                o_type = self.pixel_source.instances_model_types[ins_id].item()
                
                if not instance_active:
                    continue
                
                if cur_node_type == "DeformableNodes":
                    if not (
                        o_type == ModelType.DeformableNodes or 
                        o_type == ModelType.SMPLNodes
                    ):
                        continue
                elif cur_node_type == "RigidNodes":
                    if not o_type == ModelType.RigidNodes:
                        continue
                
                if exclude_smpl:
                    # objects with smpl pose will be modeled by SMPLNodes
                    assert cur_node_type == "DeformableNodes", \
                        "Only exclude SMPL for DeformableNodes"
                    true_id = self.pixel_source.instances_true_id[ins_id].item()
                    if true_id in self._smpl_humans():
                        continue

                if lidar_pts is None:
                    lidar_pts, frame_colors = DrivingDataset._initialization_frame(self, fi)
                if ins_id not in instance_dict:
                    instance_dict[ins_id] = {
                        "node_type": cur_node_type,
                        "pts": [],
                        "colors": [],
                        # "flows": [],
                    }
                # get the pose of the instance at the given frame
                o2w = self.pixel_source.instances_pose[fi, ins_id]
                o_size = self.pixel_source.instances_size[ins_id]
                # convert the lidar points to the instance's coordinate system
                w2o = torch.inverse(o2w)
                o_pts = transform_points(lidar_pts, w2o)
                # get the mask of the points that are inside the instance's bounding box
                mask = (
                    (o_pts[:, 0] > -o_size[0] / 2)
                    & (o_pts[:, 0] < o_size[0] / 2)
                    & (o_pts[:, 1] > -o_size[1] / 2)
                    & (o_pts[:, 1] < o_size[1] / 2)
                    & (o_pts[:, 2] > -o_size[2] / 2)
                    & (o_pts[:, 2] < o_size[2] / 2)
                )
                valid_pts = o_pts[mask]
                valid_colors = frame_colors[mask]
                # valid_flows = lidar_dict["lidar_flows"][mask]
                instance_dict[ins_id]["pts"].append(valid_pts)
                instance_dict[ins_id]["colors"].append(valid_colors)
                # instance_dict[ins_id]["flows"].append(valid_flows)
        
        logger.info(f"Aggregating lidar points across {self.frame_num} frames")
        for ins_id in instance_dict:
            instance_dict[ins_id]["pts"] = torch.cat(instance_dict[ins_id]["pts"], dim=0)
            instance_dict[ins_id]["colors"] = torch.cat(instance_dict[ins_id]["colors"], dim=0)
            # instance_dict[ins_id]["flows"] = torch.cat(instance_dict[ins_id]["flows"], dim=0)
            instance_dict[ins_id]["num_pts"] = instance_dict[ins_id]["pts"].shape[0]
            if instance_dict[ins_id]["num_pts"] > instance_max_pts:
                # randomly sample points
                sampled_idx = torch.randperm(instance_dict[ins_id]["num_pts"])[:instance_max_pts]
                instance_dict[ins_id]["pts"] = instance_dict[ins_id]["pts"][sampled_idx]
                instance_dict[ins_id]["colors"] = instance_dict[ins_id]["colors"][sampled_idx]
                # instance_dict[ins_id]["flows"] = instance_dict[ins_id]["flows"][sampled_idx]
                instance_dict[ins_id]["num_pts"] = instance_max_pts
            logger.info(f"Instance {ins_id} has {instance_dict[ins_id]['num_pts']} lidar sample points")
        
        if only_moving:
            # consider only the instances with non-zero flows
            logger.info(f"Filtering out the instances with non-moving trajectories")
            new_instance_dict = {}
            for k, v in instance_dict.items():
                if v["num_pts"] > 0:
                    # flows = v["flows"]
                    # if flows.norm(dim=-1).mean() > moving_thres:
                    #     v.pop("flows")
                    #     new_instance_dict[k] = v
                    #     logger.info(f"Instance {k} has {v['num_pts']} lidar sample points")
                    frame_info = self.pixel_source.per_frame_instance_mask[:, k]
                    instances_pose = self.pixel_source.instances_pose[:, k]
                    instances_trans = instances_pose[:, :3, 3]
                    valid_trans = instances_trans[frame_info]
                    traj_length = valid_trans[1:] - valid_trans[:-1]
                    traj_length = torch.norm(traj_length, dim=-1).sum()
                    if traj_length > traj_length_thres:
                        new_instance_dict[k] = v
                        logger.info(f"Instance {k} has {v['num_pts']} lidar sample points")
            instance_dict = new_instance_dict
            
        # get instance info
        for ins_id in instance_dict:
            instance_dict[ins_id]["poses"] = self.pixel_source.instances_pose[:, ins_id]
            instance_dict[ins_id]["size"] = self.pixel_source.instances_size[ins_id]
            instance_dict[ins_id]["frame_info"] = self.pixel_source.per_frame_instance_mask[:, ins_id]
        
        if DEBUG_PCD:
            output_dir = os.path.join(DEBUG_OUTPUT_DIR, "aggregated_instance_lidar_pts")
            os.makedirs(output_dir, exist_ok=True)
            for ins_id in instance_dict:
                export_points_to_ply(
                    instance_dict[ins_id]["pts"],
                    instance_dict[ins_id]["colors"],
                    save_path=os.path.join(output_dir, f"ID={ins_id}.ply")
                )
        return instance_dict
    
    def _smpl_humans(self) -> dict:
        """SMPL theo người đã nạp; ``{}`` khi train tắt ``load_smpl``.

        drive2sim: loader chỉ gán ``smpl_human_all`` khi ``load_smpl`` bật. Config OmniRe vẫn có
        ``SMPLNodes`` khi split không có người (stage SMPL bị bỏ, ``train.drivestudio`` tắt
        ``load_smpl``), nên đọc thẳng thuộc tính sẽ lỗi ``AttributeError``. Trả ``{}`` cho kết quả
        như DriveStudio với ``smpl.pkl`` rỗng: không người nào được dựng bằng ``SMPLNodes`` (node
        rỗng bị bỏ ở ``init_gaussians_from_dataset``), người có box (nếu có) vào
        ``DeformableNodes``. Chưa chạy thật trên GPU.
        """
        return getattr(self.pixel_source, "smpl_human_all", {})

    def get_init_smpl_objects(self, only_moving: bool = False, traj_length_thres: float = 0.5):
        instance_dict = {}
        """
        instance_dict = {
            ins_id: {
                "node_type": str, 
                "pts": Tensor, [frame_num, num_pts, 3]
                "colors": Tensor, [frame_num, num_pts, 3]
                "quats": Tensor, [frame_num, 4]
                "trans": Tensor, [frame_num, 3]
                "size": Tensor, [3]
                "frame_info": Tensor, [frame_num]
        }
        """
        
        smpl_humans = self._smpl_humans()
        for ins_id in range(self.instance_num):
            true_id = self.pixel_source.instances_true_id[ins_id].item()
            if true_id in smpl_humans:
                if self.pixel_source.smpl_human_all[true_id]["frame_valid"].sum() == 0:
                    continue
                smpl_trans = self.pixel_source.smpl_human_all[true_id]["smpl_trans"]
                frame_info = self.pixel_source.smpl_human_all[true_id]["frame_valid"]
                if only_moving and traj_length_thres > 0:
                    # compute the distance between two consecutive frames
                    traj_length = smpl_trans[frame_info][1:] - smpl_trans[frame_info][:-1]
                    traj_length = torch.norm(traj_length, dim=-1).sum()
                    if traj_length < traj_length_thres:
                        continue
                smpl_quats = self.pixel_source.smpl_human_all[true_id]["smpl_quats"]
                smpl_betas = self.pixel_source.smpl_human_all[true_id]["smpl_betas"]
                size = self.pixel_source.instances_size[ins_id]
                # NOTE: set the first frame's betas as the betas of the instance
                first_frame_betas = smpl_betas[frame_info][0]

                collected_lidar_pts = []
                collected_lidar_colors = []
                for fi in range(self.frame_num):
                    lidar_pts, frame_colors = DrivingDataset._initialization_frame(self, fi)
                    instance_active = self.pixel_source.per_frame_instance_mask[fi, ins_id]
                    if not instance_active:
                        continue
                    
                    # get the pose of the instance at the given frame
                    o2w = self.pixel_source.instances_pose[fi, ins_id]
                    o_size = self.pixel_source.instances_size[ins_id]
                    # convert the lidar points to the instance's coordinate system
                    w2o = torch.inverse(o2w)
                    o_pts = transform_points(lidar_pts, w2o)
                    # get the mask of the points that are inside the instance's bounding box
                    mask = (
                        (o_pts[:, 0] > -o_size[0] / 2)
                        & (o_pts[:, 0] < o_size[0] / 2)
                        & (o_pts[:, 1] > -o_size[1] / 2)
                        & (o_pts[:, 1] < o_size[1] / 2)
                        & (o_pts[:, 2] > -o_size[2] / 2)
                        & (o_pts[:, 2] < o_size[2] / 2)
                    )
                    valid_pts = o_pts[mask]
                    valid_colors = frame_colors[mask]
                    # valid_flows = lidar_dict["lidar_flows"][mask]
                    collected_lidar_pts.append(valid_pts)
                    collected_lidar_colors.append(valid_colors)
                
                instance_dict[ins_id] = {
                    "node_type": "SMPLNodes",
                    "smpl_quats": smpl_quats,           # [frame_num, 24, 4]
                    "smpl_trans": smpl_trans,           # [frame_num, 3]
                    "smpl_betas": first_frame_betas,    # [10]
                    "size":       size,                 # [3]
                    "frame_info": frame_info,           # [frame_num]
                    "pts": torch.cat(collected_lidar_pts, dim=0),
                    "colors": torch.cat(collected_lidar_colors, dim=0),
                }
        
        return instance_dict

    def filter_pts_in_boxes(
        self,
        seed_pts: Tensor,
        valid_instances_dict: Dict[int, Dict[str, Tensor]],
        seed_colors: Tensor = None,
        seed_time: Tensor = None,
    ):
        """
        This function is used to filter out the points that are inside the bounding boxes of the instances
        """
        if DEBUG_PCD:
            os.makedirs(DEBUG_OUTPUT_DIR, exist_ok=True)
            export_points_to_ply(
                seed_pts,
                seed_colors,
                save_path=os.path.join(DEBUG_OUTPUT_DIR, "original_seed_pts.ply")
            )
        valid_instance_keys = valid_instances_dict.keys()
        
        inside_mask = torch.zeros_like(seed_pts[:, 0]).bool()
        for fi in range(self.frame_num):
            for ins_id in valid_instance_keys:
                instance_active = self.pixel_source.per_frame_instance_mask[fi, ins_id]
                if not instance_active:
                    continue
                # get the pose of the instance at the given frame
                o2w = self.pixel_source.instances_pose[fi, ins_id].to(seed_pts.device)
                o_size = self.pixel_source.instances_size[ins_id].to(seed_pts.device)
                # convert the lidar points to the instance's coordinate system
                w2o = torch.inverse(o2w)
                o_pts = transform_points(seed_pts, w2o)
                # get the mask of the points that are inside the instance's bounding box
                mask = (
                    (o_pts[:, 0] > -o_size[0] / 2)
                    & (o_pts[:, 0] < o_size[0] / 2)
                    & (o_pts[:, 1] > -o_size[1] / 2)
                    & (o_pts[:, 1] < o_size[1] / 2)
                    & (o_pts[:, 2] > -o_size[2] / 2)
                    & (o_pts[:, 2] < o_size[2] / 2)
                )
                inside_mask = inside_mask | mask
        
        # filter out the points that are inside the bounding boxes
        seed_pts = seed_pts[~inside_mask]
        if seed_colors is not None:
            seed_colors = seed_colors[~inside_mask]
        if seed_time is not None:
            seed_time = seed_time[~inside_mask]
        
        if DEBUG_PCD:
            export_points_to_ply(
                seed_pts,
                seed_colors,
                save_path=os.path.join(DEBUG_OUTPUT_DIR, "filtered_seed_pts.ply")
            )
            
            for fi in range(self.frame_num):
                if fi % 10 != 0:
                    continue
                frame_save_dir = os.path.join(DEBUG_OUTPUT_DIR, f"frame_{fi}")
                os.makedirs(frame_save_dir, exist_ok=True)
                for ins_id in valid_instances_dict:
                    # print number of points
                    # print(f"Frame {fi}, Instance {ins_id} has {valid_instances_dict[ins_id]['pts'].shape[0]} points")
                    o2w = self.pixel_source.instances_pose[fi, ins_id]
                    pts_in_obj = valid_instances_dict[ins_id]["pts"]
                    # rotate the points back to the world coordinate system
                    pts_in_world = transform_points(pts_in_obj, o2w)
                    export_points_to_ply(
                        pts_in_world,
                        valid_instances_dict[ins_id]["colors"],
                        save_path=os.path.join(frame_save_dir, f"ID={ins_id}.ply")
                    )
        
        return {
            "pts": seed_pts,
            "colors": seed_colors,
            "time": seed_time
        }

    def check_pts_visibility(self, pts_xyz):
        # filter out the lidar points that are not visible from the camera
        pts_xyz = pts_xyz.to(self.device)
        valid_mask = torch.zeros_like(pts_xyz[:, 0]).bool()
        # project lidar points to the image plane
        for cam in self.pixel_source.camera_data.values():
            for frame_idx in range(len(cam)):
                if hasattr(cam, "project_points"):
                    _, _, visible = cam.project_points(pts_xyz, frame_idx)
                    valid_mask |= visible
                    continue
                intrinsic_4x4 = torch.nn.functional.pad(
                    cam.intrinsics[frame_idx], (0, 1, 0, 1)
                )
                intrinsic_4x4[3, 3] = 1.0
                lidar2img = (
                    intrinsic_4x4 @ cam.cam_to_worlds[frame_idx].inverse()
                )
                projected_points = (
                    lidar2img[:3, :3] @ pts_xyz.T + lidar2img[:3, 3:4]
                ).T
                depth = projected_points[:, 2]
                cam_points = projected_points[:, :2] / (depth.unsqueeze(-1) + 1e-6)
                current_valid_mask = (
                    (cam_points[:, 0] >= 0)
                    & (cam_points[:, 0] < cam.WIDTH)
                    & (cam_points[:, 1] >= 0)
                    & (cam_points[:, 1] < cam.HEIGHT)
                    & (depth > 0)
                )
                valid_mask = valid_mask | current_valid_mask
        return valid_mask

    def split_train_test(self):
        # drive2sim: the rule lives in split_indices (pure Python, unit-tested) so that cameras
        # listed in data.pixel_source.test_only_cameras (positions in pixel_source.cameras) never
        # enter train_indices; without that option the result equals the original DriveStudio rule.
        train_timesteps, test_timesteps, train_indices, test_indices = split_indices(
            self.num_img_timesteps,
            self.pixel_source.num_cams,
            self.data_cfg.pixel_source.test_image_stride,
            list(self.data_cfg.pixel_source.get("test_only_cameras", [])),
        )
        # integer arrays: they index np.arange(...) below and stay indexable when empty
        train_timesteps = np.array(train_timesteps, dtype=int)
        test_timesteps = np.array(test_timesteps, dtype=int)
        logger.info(
            f"Train timesteps: \n{np.arange(self.start_timestep, self.end_timestep)[train_timesteps]}"
        )
        logger.info(
            f"Test timesteps: \n{np.arange(self.start_timestep, self.end_timestep)[test_timesteps]}"
        )

        logger.info(f"Number of train indices: {len(train_indices)}")
        logger.info(f"Train indices: {train_indices}")
        logger.info(f"Number of test indices: {len(test_indices)}")
        logger.info(f"Test indices: {test_indices}")

        # Again, training and testing indices are indices into the full dataset
        # train_indices are img indices, so the length is num_cams * num_train_timesteps
        # but train_timesteps are timesteps, so the length is num_train_timesteps (len(unique_train_timestamps))
        return train_timesteps, test_timesteps, train_indices, test_indices
    
    def project_lidar_pts_on_images(self, delete_out_of_view_points=True):
        """
        Project the lidar points on the images and attribute the color of the nearest pixel to the lidar point.
        
        Args:
            delete_out_of_view_points: bool
                If True, the lidar points that are not visible from the camera will be removed.
        """
        # drive2sim: cameras in data.pixel_source.test_only_cameras (positions in
        # pixel_source.cameras) are held out for evaluation. They still get a LiDAR depth map
        # (depth metrics need it), but neither their pixels colour the LiDAR points nor their view
        # decides which points are kept, so no test-only image leaks into the initial point cloud.
        test_only_positions = set(self.data_cfg.pixel_source.get("test_only_cameras", []))
        camera_position = {
            cam_id: position for position, cam_id in enumerate(self.pixel_source.camera_list)
        }
        for cam_id, cam in self.pixel_source.camera_data.items():
            is_test_only = camera_position[cam_id] in test_only_positions
            lidar_depth_maps = []
            for frame_idx in tqdm(
                range(len(cam)), 
                desc="Projecting lidar pts on images for camera {}".format(cam.cam_name),
                dynamic_ncols=True
            ):
                normed_time = self.pixel_source.normalized_time[frame_idx]
                
                # get lidar depth on image plane
                closest_lidar_idx = self.lidar_source.find_closest_timestep(normed_time)
                lidar_infos = self.lidar_source.get_lidar_rays(closest_lidar_idx)
                lidar_points = (
                    lidar_infos["lidar_origins"]
                    + lidar_infos["lidar_viewdirs"] * lidar_infos["lidar_ranges"]
                )
                
                if hasattr(cam, "project_points"):
                    cam_points, depth, valid_mask = cam.project_points(lidar_points, frame_idx)
                else:
                    # project lidar points to the image plane
                    if cam.undistort:
                        new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
                            cam.intrinsics[frame_idx].cpu().numpy(),
                            cam.distortions[frame_idx].cpu().numpy(),
                            (cam.WIDTH, cam.HEIGHT),
                            alpha=1,
                        )
                        intrinsic_4x4 = torch.nn.functional.pad(
                            torch.from_numpy(new_camera_matrix), (0, 1, 0, 1)
                        ).to(self.device)
                    else:
                        intrinsic_4x4 = torch.nn.functional.pad(
                            cam.intrinsics[frame_idx], (0, 1, 0, 1)
                        )
                    intrinsic_4x4[3, 3] = 1.0
                    lidar2img = intrinsic_4x4 @ cam.cam_to_worlds[frame_idx].inverse()
                    lidar_points = (
                        lidar2img[:3, :3] @ lidar_points.T + lidar2img[:3, 3:4]
                    ).T  # (num_pts, 3)

                    depth = lidar_points[:, 2]
                    cam_points = lidar_points[:, :2] / (depth.unsqueeze(-1) + 1e-6)  # (num_pts, 2)
                    valid_mask = (
                        (cam_points[:, 0] >= 0)
                        & (cam_points[:, 0] < cam.WIDTH)
                        & (cam_points[:, 1] >= 0)
                        & (cam_points[:, 1] < cam.HEIGHT)
                        & (depth > 0)
                    )  # (num_pts, )
                    if cam.egocar_mask is not None:
                        # điểm rơi lên thân xe không tô màu, không khởi tạo
                        selected = valid_mask.nonzero().flatten()
                        uv = cam_points[selected].long()
                        egocar = cam.egocar_mask.bool().to(self.device)
                        valid_mask[selected] &= ~egocar[uv[:, 1], uv[:, 0]]
                depth = depth[valid_mask]
                _cam_points = cam_points[valid_mask]
                depth_map = nearest_depth_map(
                    _cam_points, depth.squeeze(-1), cam.HEIGHT, cam.WIDTH
                ).to(self.device)
                lidar_depth_maps.append(depth_map)
                if is_test_only:
                    continue

                # used to filter out the lidar points that are visible from the camera
                visible_indices = torch.arange(
                    self.lidar_source.num_points, device=self.device
                )[lidar_infos["lidar_mask"]][valid_mask]
                
                self.lidar_source.visible_masks[visible_indices] = True
                
                # attribute the color of the nearest pixel to the lidar point
                points_color = cam.images[frame_idx][
                    _cam_points[:, 1].long(), _cam_points[:, 0].long()
                ]
                if points_color.dtype == torch.uint8:
                    points_color = points_color.float() / 255.0
                self.lidar_source.colors[visible_indices] = points_color

            cam.load_depth(
                torch.stack(lidar_depth_maps, dim=0).to(self.device).float()
            )
            
        if delete_out_of_view_points:
            self.lidar_source.delete_invisible_pts()
            
    def get_novel_render_traj(
        self,
        traj_types: List[str] = ["front_center_interp"],
        target_frames: int = 100
    ) -> Dict[str, torch.Tensor]:
        """
        Get multiple novel trajectories of the scene for rendering.
        
        Args:
            traj_types: List[str]
                A list of trajectory types to generate. Options for each type include:
                - "front_center_interp": Interpolate key frames from the front center camera
                - "s_curve": S-shaped trajectory using the front three cameras
                - "three_key_poses": Creates a trajectory using three key poses from different cameras
            target_frames: int
                The total number of frames for each novel trajectory
        
        Returns:
            Dict[str, torch.Tensor]: A dictionary where keys are trajectory types and values
            are the generated novel trajectories, each of shape (target_frames, 4, 4)
        """
        per_cam_poses = {}
        for cam_id in self.pixel_source.camera_list:
            per_cam_poses[cam_id] = self.pixel_source.camera_data[cam_id].cam_to_worlds
        
        novel_trajs = {}
        for traj_type in traj_types:
            novel_trajs[traj_type] = get_interp_novel_trajectories(
                self.type,
                self.scene_idx,
                per_cam_poses,
                traj_type,
                target_frames
            )
        
        return novel_trajs

    def prepare_novel_view_render_data(self, traj: torch.Tensor, **kwargs) -> list:
        """
        Prepare all necessary elements for novel view rendering.

        Args:
            traj (torch.Tensor): Novel view trajectory, shape (N, 4, 4)

        Returns:
            list: List of dicts, each containing elements required for rendering a single frame:
                - cam_infos: Camera information (extrinsics, intrinsics, image dimensions)
                - image_infos: Image-related information (indices, normalized time, viewdirs, etc.)
        """
        # Call the PixelSource's method
        return self.pixel_source.prepare_novel_view_render_data(self.type, traj, **kwargs)
