"""Chạy 4D-Humans (PHALP + HMR2) trên video từng camera để ước lượng SMPL của người trong ảnh.

File này chứa các lớp bọc PHALP của DriveStudio (``HMR2_4dhuman``) và ``run_4DHumans``: dựng video
từ ``images/*_<camera>.jpg``, chạy PHALP, trả track dự đoán theo camera. ``smpl/run.py`` gọi hàm này
sau bước chiếu box người, rồi ``postprocess.py`` ghép track dự đoán với box chiếu. Stage
``prep.smpl`` (``drive2sim/stages/prep/smpl.py``) chạy cả quy trình. Xem ARCHITECTURE mục 7.1.

drive2sim đổi so với DriveStudio: ngưỡng bỏ người nhỏ của PHALP (``PHALP_SMALL_W``,
``PHALP_SMALL_H``) và tên file kết quả của PHALP theo chỉ số camera (``phalp_results_file``).
"""

import os
import warnings
import logging
from glob import glob
from pathlib import Path
from typing import Optional, Tuple, List
from dataclasses import dataclass

import cv2
import hydra
import joblib
import numpy as np
import torch
from hydra.core.config_store import ConfigStore
from hydra.core.global_hydra import GlobalHydra

from phalp.configs.base import FullConfig, CACHE_DIR
from phalp.models.hmar.hmr import HMR2018Predictor
from phalp.trackers.PHALP import PHALP
from phalp.utils import get_pylogger
from hmr2.datasets.utils import expand_bbox_to_aspect_ratio

warnings.filterwarnings('ignore')

logger = logging.getLogger()

class HMR2Predictor(HMR2018Predictor):
    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        # Setup our new model
        from hmr2.models import download_models, load_hmr2

        # Download and load checkpoints
        download_models()
        model, _ = load_hmr2()

        self.model = model
        self.model.eval()

    def forward(self, x):
        hmar_out = self.hmar_old(x)
        batch = {
            'img': x[:,:3,:,:],
            'mask': (x[:,3,:,:]).clip(0,1),
        }
        model_out = self.model(batch)
        out = hmar_out | {
            'pose_smpl': model_out['pred_smpl_params'],
            'pred_cam': model_out['pred_cam'],
        }
        return out
    
class HMR2023TextureSampler(HMR2Predictor):
    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        # Model's all set up. Now, load tex_bmap and tex_fmap
        # Texture map atlas
        bmap = np.load(os.path.join(CACHE_DIR, 'phalp/3D/bmap_256.npy'))
        fmap = np.load(os.path.join(CACHE_DIR, 'phalp/3D/fmap_256.npy'))
        self.register_buffer('tex_bmap', torch.tensor(bmap, dtype=torch.float))
        self.register_buffer('tex_fmap', torch.tensor(fmap, dtype=torch.long))

        self.img_size = 256         #self.cfg.MODEL.IMAGE_SIZE
        self.focal_length = 5000.   #self.cfg.EXTRA.FOCAL_LENGTH

        import neural_renderer as nr
        self.neural_renderer = nr.Renderer(dist_coeffs=None, orig_size=self.img_size,
                                          image_size=self.img_size,
                                          light_intensity_ambient=1,
                                          light_intensity_directional=0,
                                          anti_aliasing=False)

    def forward(self, x):
        batch = {
            'img': x[:,:3,:,:],
            'mask': (x[:,3,:,:]).clip(0,1),
        }
        model_out = self.model(batch)

        # from hmr2.models.prohmr_texture import unproject_uvmap_to_mesh

        def unproject_uvmap_to_mesh(bmap, fmap, verts, faces):
            # bmap:  256,256,3
            # fmap:  256,256
            # verts: B,V,3
            # faces: F,3
            valid_mask = (fmap >= 0)

            fmap_flat = fmap[valid_mask]      # N
            bmap_flat = bmap[valid_mask,:]    # N,3

            face_vids = faces[fmap_flat, :]  # N,3
            face_verts = verts[:, face_vids, :] # B,N,3,3

            bs = face_verts.shape
            map_verts = torch.einsum('bnij,ni->bnj', face_verts, bmap_flat) # B,N,3

            return map_verts, valid_mask

        pred_verts = model_out['pred_vertices'] + model_out['pred_cam_t'].unsqueeze(1)
        device = pred_verts.device
        face_tensor = torch.tensor(self.smpl.faces.astype(np.int64), dtype=torch.long, device=device)
        map_verts, valid_mask = unproject_uvmap_to_mesh(self.tex_bmap, self.tex_fmap, pred_verts, face_tensor) # B,N,3

        # Project map_verts to image using K,R,t
        # map_verts_view = einsum('bij,bnj->bni', R, map_verts) + t # R=I t=0
        focal = self.focal_length / (self.img_size / 2)
        map_verts_proj = focal * map_verts[:, :, :2] / map_verts[:, :, 2:3] # B,N,2
        map_verts_depth = map_verts[:, :, 2] # B,N

        # Render Depth. Annoying but we need to create this
        K = torch.eye(3, device=device)
        K[0, 0] = K[1, 1] = self.focal_length
        K[1, 2] = K[0, 2] = self.img_size / 2  # Because the neural renderer only support squared images
        K = K.unsqueeze(0)
        R = torch.eye(3, device=device).unsqueeze(0)
        t = torch.zeros(3, device=device).unsqueeze(0)
        rend_depth = self.neural_renderer(pred_verts,
                                        face_tensor[None].expand(pred_verts.shape[0], -1, -1).int(),
                                        # textures=texture_atlas_rgb,
                                        mode='depth',
                                        K=K, R=R, t=t)

        rend_depth_at_proj = torch.nn.functional.grid_sample(rend_depth[:,None,:,:], map_verts_proj[:,None,:,:]) # B,1,1,N
        rend_depth_at_proj = rend_depth_at_proj.squeeze(1).squeeze(1) # B,N

        img_rgba = torch.cat([batch['img'], batch['mask'][:,None,:,:]], dim=1) # B,4,H,W
        img_rgba_at_proj = torch.nn.functional.grid_sample(img_rgba, map_verts_proj[:,None,:,:]) # B,4,1,N
        img_rgba_at_proj = img_rgba_at_proj.squeeze(2) # B,4,N

        visibility_mask = map_verts_depth <= (rend_depth_at_proj + 1e-4) # B,N
        img_rgba_at_proj[:,3,:][~visibility_mask] = 0

        # Paste image back onto square uv_image
        uv_image = torch.zeros((batch['img'].shape[0], 4, 256, 256), dtype=torch.float, device=device)
        uv_image[:, :, valid_mask] = img_rgba_at_proj

        out = {
            'uv_image':  uv_image,
            'uv_vector' : self.hmar_old.process_uv_image(uv_image),
            'pose_smpl': model_out['pred_smpl_params'],
            'pred_cam':  model_out['pred_cam'],
        }
        return out

class HMR2_4dhuman(PHALP):
    def __init__(self, cfg):
        super().__init__(cfg)

    def setup_hmr(self):
        self.HMAR = HMR2023TextureSampler(self.cfg)

    def get_detections(self, image, frame_name, t_, additional_data=None, measurments=None):
        (
            pred_bbox, pred_bbox, pred_masks, pred_scores, pred_classes, 
            ground_truth_track_id, ground_truth_annotations
        ) =  super().get_detections(image, frame_name, t_, additional_data, measurments)

        # Pad bounding boxes 
        pred_bbox_padded = expand_bbox_to_aspect_ratio(pred_bbox, self.cfg.expand_bbox_shape)

        return (
            pred_bbox, pred_bbox_padded, pred_masks, pred_scores, pred_classes,
            ground_truth_track_id, ground_truth_annotations
        )
    

@dataclass
class Human4DConfig(FullConfig):
    # override defaults if needed
    expand_bbox_shape: Optional[Tuple[int]] = (192,256)
    pass

# drive2sim: PHALP bỏ mọi detection hẹp hơn small_w hoặc thấp hơn small_h pixel (mặc định 50 và
# 100, chọn cho video quay người ở gần) trước khi theo dõi. Người đi bộ trong ảnh lái xe nhỏ hơn:
# đo bằng ViTDet (điểm > 0.8) trên Waymo segment-10072231702153043603, trung vị 24x67 (camera 2) và
# 40x96 (camera 4) pixel; KITTI-360 2013_05_28_drive_0002, trung vị 35x75 và 32x69. Chỉ 0-15%
# detection qua ngưỡng mặc định, mà track cần 5 khung liên tiếp (n_init) nên không track nào thành
# hình và smpl.pkl rỗng. Ngưỡng 20x40 giữ 71-100% detection, cỡ bộ lọc "too_small" của bước chiếu
# box (diện tích >= 0.09% ảnh).
PHALP_SMALL_W = 20
PHALP_SMALL_H = 40


def phalp_results_file(output_dir: str, cam_id: int) -> str:
    """Trả đường dẫn file kết quả PHALP ghi cho video của một camera.

    PHALP đặt tên file theo tên video nguồn (``<track_dataset>_<tên video>.pkl``, track_dataset
    mặc định ``demo``), mà video được đặt tên theo chỉ số camera (``raw_videos/<cam_id>.mp4``). Mã
    DriveStudio đọc theo thứ tự camera trong danh sách (``demo_{i}.pkl``), chỉ đúng khi danh sách là
    0, 1, 2, ...; với ``--cameras 2 4`` nó tìm ``demo_0.pkl`` không có.

    Args:
        output_dir: Thư mục ``phalp_output`` truyền cho PHALP (``cfg.video.output_dir``).
        cam_id: Chỉ số camera, cũng là tên video.

    Returns:
        Đường dẫn ``<output_dir>/results/demo_<cam_id>.pkl``.
    """
    return os.path.join(output_dir, "results", f"demo_{cam_id}.pkl")


cs = ConfigStore.instance()
cs.store(name="config", node=Human4DConfig)

def initialize_config(config_name="config"):
    hydra.initialize(version_base="1.2", config_path=".")
    cfg = hydra.compose(config_name=config_name)
    return cfg

def run_4DHumans(
    scene_dir: str, camera_list: List[int], save_temp: bool=True, verbose: bool=False, fps: int=12
) -> dict:
    """Chạy PHALP + HMR2 trên video của từng camera, trả track người dự đoán kèm SMPL.

    Mỗi camera: ghép ``images/*_<cam_id>.*`` thành ``humanpose/temp/raw_videos/<cam_id>.mp4``,
    chạy PHALP với ngưỡng người nhỏ ``PHALP_SMALL_W`` x ``PHALP_SMALL_H`` (thay mặc định 50 x 100
    của PHALP, xem chú thích ở hằng), rồi đọc file kết quả (``phalp_results_file``). Camera đã có
    ``phalp_output/cam_<cam_id>.pkl`` từ lần trước thì bỏ qua bước chạy.

    Args:
        scene_dir: Thư mục cảnh (dạng ``<data_root>/000``), có ``images/``.
        camera_list: Chỉ số các camera cần chạy, ví dụ ``[0, 1, 2]`` hoặc ``[2, 4]``.
        save_temp: Giữ video và đổi tên kết quả thành ``phalp_output/cam_<cam_id>.pkl``; ``False``
            thì xoá các file tạm.
        verbose: Giữ video PHALP có vẽ lưới SMPL.
        fps: Số khung mỗi giây của video ghép.

    Returns:
        Từ điển chỉ số camera → kết quả PHALP của camera đó (từ điển tên khung → ``tid``,
        ``bbox`` dạng ``[x, y, w, h]``, ``tracked_time``, ``smpl``, ``camera``...).
    """
    # make sure the scene directory exists
    assert os.path.exists(scene_dir), f"Scene directory {scene_dir} does not exist"
    images_dir = os.path.join(scene_dir, 'images')
    assert os.path.exists(images_dir), f"Images directory {images_dir} does not exist"
    temp_dir = os.path.join(scene_dir, 'humanpose', 'temp')
    
    # create a flag to check if the results already exist
    already_done = False

    for cam_id in camera_list:
        results_path = os.path.join(temp_dir, 'phalp_output', f'cam_{cam_id}.pkl')
        if os.path.exists(results_path):
            logger.info(f"Results for camera {cam_id} already exists at {results_path}")
            already_done = True
            continue
        
        cfg = initialize_config()
        cfg.phalp.small_w = PHALP_SMALL_W
        cfg.phalp.small_h = PHALP_SMALL_H
        
        cached_video_path = os.path.join(temp_dir, 'raw_videos', f'{cam_id}.mp4')
        if not os.path.exists(cached_video_path):
            logger.info(f"Cached video not found at {cached_video_path}, we will create it")
            os.makedirs(os.path.dirname(cached_video_path), exist_ok=True)
            
            image_paths = sorted(glob(os.path.join(images_dir, f"*_{cam_id}.*")))
            
            # create video
            height, width = cv2.imread(image_paths[0]).shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(cached_video_path, fourcc, fps, (width, height))
            for image_path in image_paths:
                frame = cv2.imread(image_path)
                out.write(frame)
            out.release()
        cfg.video.source = cached_video_path
        
        output_dir = os.path.join(temp_dir, 'phalp_output')
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        cfg.video.output_dir = output_dir

        phalp_tracker = HMR2_4dhuman(cfg)
        phalp_tracker.track()
        
        # reset global hydra
        GlobalHydra.instance().clear()
    
    # remove temporary or useless files
    dirs_to_remove = [
        os.path.join(temp_dir, 'phalp_output', '_DEMO'),
        os.path.join(temp_dir, 'phalp_output', '_TMP'),
        os.path.join(temp_dir, 'phalp_output', 'results_tracks')
    ]
    if not save_temp:
        # remove temporary files
        dirs_to_remove.append(os.path.join(temp_dir, 'raw_videos'))
    for d in dirs_to_remove:
        if os.path.exists(d):
            os.system(f"rm -rf {d}")
    
    if not verbose:
        # remove the video files generated by PHALP
        files_to_remove = [
            os.path.join(temp_dir, 'phalp_output', f'PHALP_{i}.mp4') for i in camera_list
        ]
        for f in files_to_remove:
            if os.path.exists(f):
                os.remove(f)
    
    # load those pickle files to return
    pred_tracks_allcam = {}
    output_dir = os.path.join(temp_dir, 'phalp_output')
    for cam_id in camera_list:
        if already_done:
            pred_tracks_allcam[cam_id] = joblib.load(
                os.path.join(output_dir, f'cam_{cam_id}.pkl')
            )
        else:
            pred_tracks_allcam[cam_id] = joblib.load(phalp_results_file(output_dir, cam_id))
    
    # move and rename saved pickle files if save_temp
    if save_temp and not already_done:
        for cam_id in camera_list:
            os.rename(
                phalp_results_file(output_dir, cam_id),
                os.path.join(temp_dir, 'phalp_output', f'cam_{cam_id}.pkl')
            )
    os.system(f"rm -rf {os.path.join(temp_dir, 'phalp_output', 'results')}")
    
    return pred_tracks_allcam