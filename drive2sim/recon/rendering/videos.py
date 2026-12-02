import time
from typing import Dict, List, Optional, Callable
from tqdm import tqdm, trange
import numpy as np
import os
import logging
import imageio
import json

import matplotlib

import torch
from torch import Tensor
from skimage.metrics import structural_similarity as ssim

from drive2sim.recon.rendering.image_metrics import compute_image_metrics, compute_psnr, get_numpy
from drive2sim.recon.data.base import SplitWrapper
from drive2sim.recon.rendering.color_match import (
    apply_color_affine,
    fit_color_affine,
    static_region_mask,
)
from drive2sim.recon.rendering.depth_metrics import compute_depth_metrics, mean_depth_metrics
from drive2sim.recon.trainers.base import BasicTrainer
from drive2sim.recon.utils.visualization import (
    to8b,
    depth_visualizer,
)

logger = logging.getLogger()

# drive2sim: error maps (rgb_error_maps) and their legend. Error is the mean absolute difference
# over RGB of the 8-bit render and ground truth; ERROR_MAP_MAX and above take the top colour of
# ERROR_MAP_CMAP. The scale is the same for every frame, camera and run so maps can be compared;
# pixels left out of the metrics (valid_masks: fisheye rim, ego car) are drawn in
# INVALID_PIXEL_GREY so they do not read as "no error".
ERROR_MAP_MAX = 0.25
ERROR_MAP_CMAP = "inferno"
INVALID_PIXEL_GREY = 0.35
# Range and curve of depth_visualizer (utils/visualization.py), written next to the videos for the
# legend.
DEPTH_RANGE_M = (4.0, 120.0)
VIDEO_LAYOUT_SUFFIX = "_layout.json"


def error_map_image(rgb: np.ndarray, gt: np.ndarray, valid: Optional[np.ndarray]) -> np.ndarray:
    """drive2sim: colour error map (H, W, 3) in [0, 1] of one rendered image.

    Args:
        rgb: Rendered image (H, W, 3) in [0, 1].
        gt: Ground truth (H, W, 3) in [0, 1].
        valid: Boolean (H, W) of pixels used by the metrics, or None for all.
    """
    error = np.abs(rgb.astype(np.float32) - gt.astype(np.float32)).mean(-1)
    colours = matplotlib.colormaps[ERROR_MAP_CMAP](np.clip(error / ERROR_MAP_MAX, 0, 1))[..., :3]
    colours = colours.astype(np.float32)
    if valid is not None:
        colours[~valid] = INVALID_PIXEL_GREY
    return colours


def tile_boxes(layout: Callable, shapes: List[tuple], cam_names: List[str]) -> List[dict]:
    """drive2sim: where each camera lands in the tiled frame that ``layout`` builds.

    Lays out one probe image per camera (ones for that camera, zeros elsewhere) and takes the
    bounding box of the lit pixels, so any dataset layout works, including ones that resize tiles.

    Args:
        layout: Dataset layout function (``utils/visualization.get_layout``).
        shapes: ``(height, width)`` of each camera's image, in ``cam_names`` order.
        cam_names: Camera names in the order passed to ``layout``.

    Returns:
        ``[{"name", "x", "y", "width", "height"}]`` in pixels of the tiled frame, for cameras
        that appear in it.
    """
    boxes = []
    for index, name in enumerate(cam_names):
        probes = [
            np.full((h, w, 3), 1.0 if j == index else 0.0, dtype=np.float32)
            for j, (h, w) in enumerate(shapes)
        ]
        lit = layout(probes, cam_names)[..., 0] > 0.5
        if not lit.any():
            continue
        rows, cols = np.nonzero(lit.any(1))[0], np.nonzero(lit.any(0))[0]
        boxes.append(
            {
                "name": str(name),
                "x": int(cols[0]),
                "y": int(rows[0]),
                "width": int(cols[-1] - cols[0] + 1),
                "height": int(rows[-1] - rows[0] + 1),
            }
        )
    return boxes


def write_video_layout(
    save_pth: str, layout: Callable, frames: List[np.ndarray], cam_names: List[str], fps: int
) -> None:
    """drive2sim: write ``<video>_layout.json`` next to the separate videos of one render set.

    Studio reads it to crop one camera out of the tiled videos and to draw the legends; it holds
    the tiled frame size, each camera's box, fps and the error and depth scales.
    """
    tiled = layout(frames, cam_names)
    data = {
        "width": int(tiled.shape[1]),
        "height": int(tiled.shape[0]),
        "fps": fps,
        "cameras": tile_boxes(layout, [frame.shape[:2] for frame in frames], cam_names),
        "error_map": {"max": ERROR_MAP_MAX, "cmap": ERROR_MAP_CMAP, "invalid_grey": INVALID_PIXEL_GREY},
        "depth": {"min_m": DEPTH_RANGE_M[0], "max_m": DEPTH_RANGE_M[1], "curve": "log", "cmap": "turbo"},
    }
    path = os.path.splitext(save_pth)[0] + VIDEO_LAYOUT_SUFFIX
    with open(path, "w") as f:
        json.dump(data, f)


def non_zero_mean(x: Tensor) -> float:
    return sum(x) / len(x) if len(x) > 0 else -1


def color_matched_metrics(
    rgb: Tensor,
    gt: Tensor,
    valid: Optional[Tensor],
    lpips_fn: Callable[[Tensor, Tensor], Tensor],
) -> tuple:
    """drive2sim: PSNR and LPIPS of one image after fitting an affine colour map to the ground truth.

    A camera that never trained (R2 stereo check) has no learned colour correction, so its raw
    PSNR mixes exposure differences between the two cameras into the geometry error. Fitting one
    3x4 affine map per image on the valid pixels removes that part; PSNR and LPIPS are then
    measured with ``compute_image_metrics`` on the matched render. The matched image is not
    re-quantised to 8 bit: the input render already is, and the map is part of the metric.

    Args:
        rgb: Rendered image, (H, W, 3) in [0, 1].
        gt: Ground-truth image, (H, W, 3) in [0, 1].
        valid: Boolean mask (H, W), or None.
        lpips_fn: LPIPS module taking two (1, 3, H, W) tensors.

    Returns:
        (psnr_cc, lpips_cc) as floats, or (None, None) when the colour fit is degenerate (flat
        image, too few valid pixels) so the image is left out of the colour-matched averages.
    """
    valid_numpy = None if valid is None else get_numpy(valid).astype(bool)
    affine = fit_color_affine(get_numpy(rgb), get_numpy(gt), valid_numpy)
    if affine is None:
        return None, None
    matched = torch.from_numpy(apply_color_affine(get_numpy(rgb), affine))
    matched = matched.to(device=rgb.device, dtype=rgb.dtype)
    values = compute_image_metrics(matched, gt, valid, lpips_fn)
    if values is None:
        return None, None
    return values[0], values[2]


def static_psnr(
    rgb: Tensor,
    gt: Tensor,
    valid: Optional[Tensor],
    sky: Optional[Tensor],
    dynamic: Optional[Tensor],
) -> Optional[float]:
    """drive2sim: PSNR over the static background (valid, not sky, outside dynamic objects).

    Same mask as the export-gap check (R3) uses for the original and the ``.ply`` render, so the
    two PSNRs are comparable pixel for pixel. A missing mask excludes nothing (a scene without
    boxes has no dynamic mask).

    Args:
        rgb: Rendered image, (H, W, 3) in [0, 1].
        gt: Ground-truth image, (H, W, 3) in [0, 1].
        valid: Valid-pixel mask (H, W), or None.
        sky: Sky mask (H, W), or None.
        dynamic: Dynamic-object mask (H, W), or None.

    Returns:
        PSNR in dB, or None when no static pixel is left.
    """
    mask = static_region_mask(
        tuple(rgb.shape[:2]),
        None if valid is None else get_numpy(valid),
        None if sky is None else get_numpy(sky),
        None if dynamic is None else get_numpy(dynamic),
    )
    if not mask.any():
        return None
    mask_tensor = torch.from_numpy(mask).to(rgb.device)
    return float(compute_psnr(rgb[mask_tensor], gt[mask_tensor]))


def render_images(
    trainer: BasicTrainer,
    dataset: SplitWrapper,
    compute_metrics: bool = False,
    compute_error_map: bool = False,
    vis_indices: Optional[List[int]] = None,
    save_video_kwargs: Optional[Dict] = None,
    retain_images: bool = True,
) -> Dict:
    """Vẽ ảnh của split và tổng hợp metric, với lựa chọn giữ ảnh hoặc chỉ lấy số đo.

    Đánh giá giữa các bước train đặt ``retain_images=False`` để không giữ cả clip trong RAM.
    Chế độ mặc định vẫn trả ảnh; xuất video vẫn ghi từng timestamp. Xem SPEC mục 9.

    Args:
        trainer: Model đã nạp, được chuyển sang chế độ đánh giá trước khi render.
        dataset: Split chứa các cặp khung và camera cần vẽ.
        compute_metrics: Có tính metric so với ảnh thật hay không.
        compute_error_map: Có tạo bản đồ sai số để hiển thị hay không.
        vis_indices: Chỉ số ảnh cần vẽ; None là toàn bộ split.
        save_video_kwargs: Tham số ghi video theo timestamp; None là không ghi video.
        retain_images: Giữ ảnh trong kết quả khi không ghi video; False chỉ giữ metric.

    Returns:
        Từ điển metric, metadata và ảnh nếu được giữ, cùng thông tin tốc độ render.
    """
    trainer.set_eval()
    render_results = render(
        dataset,
        trainer=trainer,
        compute_metrics=compute_metrics,
        compute_error_map=compute_error_map,
        vis_indices=vis_indices,
        save_video_kwargs=save_video_kwargs,
        retain_images=retain_images,
    )
    if compute_metrics:
        num_samples = len(dataset) if vis_indices is None else len(vis_indices)
        logger.info(f"Eval over {num_samples} images:")
        logger.info(f"\t Full Image  PSNR: {render_results['psnr']:.4f}")
        logger.info(f"\t Full Image  SSIM: {render_results['ssim']:.4f}")
        logger.info(f"\t Full Image LPIPS: {render_results['lpips']:.4f}")
        logger.info(f"\t     Non-Sky PSNR: {render_results['occupied_psnr']:.4f}")
        logger.info(f"\t     Non-Sky SSIM: {render_results['occupied_ssim']:.4f}")
        logger.info(f"\tDynamic-Only PSNR: {render_results['masked_psnr']:.4f}")
        logger.info(f"\tDynamic-Only SSIM: {render_results['masked_ssim']:.4f}")
        logger.info(f"\t  Human-Only PSNR: {render_results['human_psnr']:.4f}")
        logger.info(f"\t  Human-Only SSIM: {render_results['human_ssim']:.4f}")
        logger.info(f"\tVehicle-Only PSNR: {render_results['vehicle_psnr']:.4f}")
        logger.info(f"\tVehicle-Only SSIM: {render_results['vehicle_ssim']:.4f}")

    return render_results


def render(
    dataset: SplitWrapper,
    trainer: Optional[BasicTrainer] = None,
    compute_metrics: bool = False,
    compute_error_map: bool = False,
    vis_indices: Optional[List[int]] = None,
    save_video_kwargs: Optional[Dict] = None,
    retain_images: bool = True,
) -> Dict:
    """Vẽ từng ảnh, đo metric rồi giữ hoặc giải phóng các mảng hiển thị.

    Hàm dùng chung cho đánh giá và xuất video. Khi chỉ cần metric, giải phóng buffer sau mỗi
    ảnh để bộ nhớ ảnh không tăng theo chiều dài split. Video giữ đủ camera một timestamp
    trước khi ghi và giải phóng như cũ. Xem ARCHITECTURE mục 2.17, CONTRACTS mục 6.3.

    Args:
        dataset: Split cung cấp ảnh thật và tham số camera.
        trainer: Model dùng để render và tính LPIPS; nơi gọi phải truyền model đã nạp.
        compute_metrics: Có đo metric ảnh, vùng và độ sâu hay không.
        compute_error_map: Có tạo ảnh minh hoạ sai số hay không.
        vis_indices: Chỉ số ảnh cần vẽ; None là toàn bộ split.
        save_video_kwargs: Tham số ghi video; None là không ghi video.
        retain_images: Có giữ ảnh trong kết quả khi không xuất video hay không.

    Returns:
        Từ điển metric và danh sách ảnh còn được giữ sau vòng render.
    """
    # rgbs
    rgbs, gt_rgbs, rgb_sky_blend, rgb_sky = [], [], [], []
    Background_rgbs, RigidNodes_rgbs, DeformableNodes_rgbs, SMPLNodes_rgbs, Dynamic_rgbs = [], [], [], [], []
    error_maps = []

    # depths
    depths, lidar_on_images = [], []
    Background_depths, RigidNodes_depths, DeformableNodes_depths, SMPLNodes_depths, Dynamic_depths = [], [], [], [], []

    # sky
    opacities, sky_masks = [], []
    Background_opacities, RigidNodes_opacities, DeformableNodes_opacities, SMPLNodes_opacities, Dynamic_opacities = [], [], [], [], []
    
    # drive2sim: render speed, timing only the model forward pass (no metrics, no video writing);
    # the first frames are skipped because CUDA kernels are still being compiled and cached.
    fps_warmup, fps_frames, fps_seconds, fps_size = 3, 0, 0.0, None

    # misc
    cam_names, cam_ids = [], []
    stream_writers, vis_frame_dict = {}, {}
    frame_buffers = [
        rgbs, gt_rgbs, rgb_sky_blend, rgb_sky,
        Background_rgbs, RigidNodes_rgbs, DeformableNodes_rgbs, SMPLNodes_rgbs,
        Dynamic_rgbs, error_maps, depths, lidar_on_images, Background_depths,
        RigidNodes_depths, DeformableNodes_depths, SMPLNodes_depths,
        Dynamic_depths, opacities, sky_masks, Background_opacities,
        RigidNodes_opacities, DeformableNodes_opacities, SMPLNodes_opacities,
        Dynamic_opacities, cam_names, cam_ids,
    ]

    if compute_metrics:
        psnrs, ssim_scores, lpipss = [], [], []
        # drive2sim: per-camera lists, keyed by the DriveStudio camera index (cam_id), which
        # train.drivestudio sets to the camera's position in manifest.yaml.
        per_camera_metrics: Dict[str, Dict[str, List[float]]] = {}
        masked_psnrs, masked_ssims = [], []
        human_psnrs, human_ssims = [], []
        vehicle_psnrs, vehicle_ssims = [], []
        occupied_psnrs, occupied_ssims = [], []
        # drive2sim: one record per measured test image (position, metrics, depth vs LiDAR), for
        # the benchmark's per-distance analysis; eval.py writes them to frames_test_*.jsonl.
        frame_records: List[Dict] = []
        depth_frames: List[Dict[str, float]] = []

    with torch.no_grad():
        indices = vis_indices if vis_indices is not None else range(len(dataset))
        camera_downscale = trainer._get_downscale_factor()
        for frame_idx, i in enumerate(tqdm(indices, desc=f"rendering {dataset.split}", dynamic_ncols=True)):
            # get image and camera infos
            image_infos, cam_infos = dataset.get_image(i, camera_downscale)
            for k, v in image_infos.items():
                if isinstance(v, Tensor):
                    image_infos[k] = v.cuda(non_blocking=True)
            for k, v in cam_infos.items():
                if isinstance(v, Tensor):
                    cam_infos[k] = v.cuda(non_blocking=True)
            # render the image
            torch.cuda.synchronize()
            forward_started = time.perf_counter()
            results = trainer(image_infos, cam_infos)
            torch.cuda.synchronize()
            if frame_idx >= fps_warmup:
                fps_frames += 1
                fps_seconds += time.perf_counter() - forward_started
                fps_size = (int(cam_infos["width"]), int(cam_infos["height"]))
            
            # ------------- clip rgb ------------- #
            for k, v in results.items():
                if isinstance(v, Tensor) and "rgb" in k:
                    results[k] = v.clamp(0., 1.)
            
            # ------------- cam names ------------- #
            cam_names.append(cam_infos["cam_name"])
            cam_ids.append(
                cam_infos["cam_id"].flatten()[0].cpu().numpy()
            )

            # ------------- rgb ------------- #
            rgb = results["rgb"]
            if compute_metrics:
                # drive2sim: metrics are measured on 8-bit images (SPEC section 9): the ground truth
                # is already 8-bit, so quantise the render the same way before comparing.
                rgb = torch.round(rgb * 255.0) / 255.0
            if "valid_masks" in image_infos:
                valid = image_infos["valid_masks"].bool()
                rgb = rgb * valid[..., None]
                if "pixels" in image_infos:
                    image_infos["pixels"] = image_infos["pixels"] * valid[..., None]
            rgbs.append(get_numpy(rgb))
            if "pixels" in image_infos:
                gt_rgbs.append(get_numpy(image_infos["pixels"]))
                
            green_background = torch.tensor([0.0, 177, 64]) / 255.0
            green_background = green_background.to(rgb.device)
            if "Background_rgb" in results:
                Background_rgb = results["Background_rgb"] * results[
                    "Background_opacity"
                ] + green_background * (1 - results["Background_opacity"])
                Background_rgbs.append(get_numpy(Background_rgb))
            if "RigidNodes_rgb" in results:
                RigidNodes_rgb = results["RigidNodes_rgb"] * results[
                    "RigidNodes_opacity"
                ] + green_background * (1 - results["RigidNodes_opacity"])
                RigidNodes_rgbs.append(get_numpy(RigidNodes_rgb))
            if "DeformableNodes_rgb" in results:
                DeformableNodes_rgb = results["DeformableNodes_rgb"] * results[
                    "DeformableNodes_opacity"
                ] + green_background * (1 - results["DeformableNodes_opacity"])
                DeformableNodes_rgbs.append(get_numpy(DeformableNodes_rgb))
            if "SMPLNodes_rgb" in results:
                SMPLNodes_rgb = results["SMPLNodes_rgb"] * results[
                    "SMPLNodes_opacity"
                ] + green_background * (1 - results["SMPLNodes_opacity"])
                SMPLNodes_rgbs.append(get_numpy(SMPLNodes_rgb))
            if "Dynamic_rgb" in results:
                Dynamic_rgb = results["Dynamic_rgb"] * results[
                    "Dynamic_opacity"
                ] + green_background * (1 - results["Dynamic_opacity"])
                Dynamic_rgbs.append(get_numpy(Dynamic_rgb))
            if compute_error_map:
                # drive2sim: fixed colour scale for every frame and run, invalid pixels in grey
                # (error_map_image); DriveStudio rescaled each frame to its own min and max.
                error_maps.append(
                    error_map_image(
                        get_numpy(rgb),
                        get_numpy(image_infos["pixels"]),
                        get_numpy(image_infos["valid_masks"]).astype(bool)
                        if "valid_masks" in image_infos
                        else None,
                    )
                )
            if "rgb_sky_blend" in results:
                rgb_sky_blend.append(get_numpy(results["rgb_sky_blend"]))
            if "rgb_sky" in results:
                rgb_sky.append(get_numpy(results["rgb_sky"]))
            # ------------- depth ------------- #
            if "depth" in results:
                depth = results["depth"]
                depths.append(get_numpy(depth))
            # ------------- mask ------------- #
            if "opacity" in results:
                opacities.append(get_numpy(results["opacity"]))
            if results.get("Background_depth") is not None:
                Background_depths.append(get_numpy(results["Background_depth"]))
                Background_opacities.append(get_numpy(results["Background_opacity"]))
            if results.get("RigidNodes_depth") is not None:
                RigidNodes_depths.append(get_numpy(results["RigidNodes_depth"]))
                RigidNodes_opacities.append(get_numpy(results["RigidNodes_opacity"]))
            if results.get("DeformableNodes_depth") is not None:
                DeformableNodes_depths.append(get_numpy(results["DeformableNodes_depth"]))
                DeformableNodes_opacities.append(get_numpy(results["DeformableNodes_opacity"]))
            if results.get("SMPLNodes_depth") is not None:
                SMPLNodes_depths.append(get_numpy(results["SMPLNodes_depth"]))
                SMPLNodes_opacities.append(get_numpy(results["SMPLNodes_opacity"]))
            if results.get("Dynamic_depth") is not None:
                Dynamic_depths.append(get_numpy(results["Dynamic_depth"]))
                Dynamic_opacities.append(get_numpy(results["Dynamic_opacity"]))
            if "sky_masks" in image_infos:
                sky_masks.append(get_numpy(image_infos["sky_masks"]))
                
            # ------------- lidar ------------- #
            if "lidar_depth_map" in image_infos:
                depth_map = image_infos["lidar_depth_map"]
                depth_img = depth_map.cpu().numpy()
                depth_img = depth_visualizer(depth_img, depth_img > 0)
                mask = (depth_map.unsqueeze(-1) > 0).cpu().numpy()
                lidar_on_image = image_infos["pixels"].cpu().numpy() * (1 - mask) + depth_img * mask
                lidar_on_images.append(lidar_on_image)

            if compute_metrics:
                metric_values = compute_image_metrics(
                    rgb, image_infos["pixels"], image_infos.get("valid_masks"), trainer.lpips
                )
                if metric_values is None:
                    logger.warning(f"Frame {i}: no valid pixel, skipped in metrics")
                else:
                    psnr, ssim_score, lpips = metric_values
                    logger.info(f"Frame {i}: PSNR {psnr:.4f}, SSIM {ssim_score:.4f}")
                    psnrs.append(psnr)
                    ssim_scores.append(float(ssim_score))
                    lpipss.append(lpips)
                    camera_metrics = per_camera_metrics.setdefault(
                        str(cam_infos["cam_id"].flatten()[0].item()),
                        {"psnr": [], "ssim": [], "lpips": []},
                    )
                    camera_metrics["psnr"].append(psnr)
                    camera_metrics["ssim"].append(float(ssim_score))
                    camera_metrics["lpips"].append(lpips)
                    depth_values = None
                    if "depth" in results and "lidar_depth_map" in image_infos:
                        depth_valid = image_infos.get("valid_masks")
                        depth_values = compute_depth_metrics(
                            get_numpy(results["depth"]),
                            get_numpy(image_infos["lidar_depth_map"]),
                            None if depth_valid is None else get_numpy(depth_valid).astype(bool),
                        )
                    if depth_values is not None:
                        depth_frames.append(depth_values)
                    # drive2sim: metrics read by eval.standard protocol 0.5 (R2) and eval.ply (R3);
                    # None when the colour fit is degenerate or no static pixel is left.
                    psnr_cc, lpips_cc = color_matched_metrics(
                        rgb, image_infos["pixels"], image_infos.get("valid_masks"), trainer.lpips
                    )
                    psnr_static = static_psnr(
                        rgb,
                        image_infos["pixels"],
                        image_infos.get("valid_masks"),
                        image_infos.get("sky_masks"),
                        image_infos.get("dynamic_masks"),
                    )
                    frame_records.append({
                        "frame_index": int(image_infos["frame_idx"].flatten()[0]),
                        "camera_index": int(cam_infos["cam_id"].flatten()[0]),
                        "time": (
                            float(image_infos["normed_time"].flatten()[0])
                            if "normed_time" in image_infos else None
                        ),
                        "position": cam_infos["camera_to_world"][:3, 3].cpu().tolist(),
                        "psnr": psnr,
                        "ssim": float(ssim_score),
                        "lpips": lpips,
                        "psnr_cc": psnr_cc,
                        "lpips_cc": lpips_cc,
                        "psnr_static": psnr_static,
                        "depth": depth_values,
                    })
                
                if "sky_masks" in image_infos:
                    occupied_mask = ~get_numpy(image_infos["sky_masks"]).astype(bool)
                    if "valid_masks" in image_infos:
                        occupied_mask &= get_numpy(image_infos["valid_masks"]).astype(bool)
                    if occupied_mask.sum() > 0:
                        occupied_psnrs.append(
                            compute_psnr(
                                rgb[occupied_mask], image_infos["pixels"][occupied_mask]
                            )
                        )
                        occupied_ssims.append(
                            ssim(
                                get_numpy(rgb),
                                get_numpy(image_infos["pixels"]),
                                data_range=1.0,
                                channel_axis=-1,
                                full=True,
                            )[1][occupied_mask].mean()
                        )

                if "dynamic_masks" in image_infos:
                    dynamic_mask = get_numpy(image_infos["dynamic_masks"]).astype(bool)
                    if "valid_masks" in image_infos:
                        dynamic_mask &= get_numpy(image_infos["valid_masks"]).astype(bool)
                    if dynamic_mask.sum() > 0:
                        masked_psnrs.append(
                            compute_psnr(
                                rgb[dynamic_mask], image_infos["pixels"][dynamic_mask]
                            )
                        )
                        masked_ssims.append(
                            ssim(
                                get_numpy(rgb),
                                get_numpy(image_infos["pixels"]),
                                data_range=1.0,
                                channel_axis=-1,
                                full=True,
                            )[1][dynamic_mask].mean()
                        )
                
                if "human_masks" in image_infos:
                    human_mask = get_numpy(image_infos["human_masks"]).astype(bool)
                    if "valid_masks" in image_infos:
                        human_mask &= get_numpy(image_infos["valid_masks"]).astype(bool)
                    if human_mask.sum() > 0:
                        human_psnrs.append(
                            compute_psnr(
                                rgb[human_mask], image_infos["pixels"][human_mask]
                            )
                        )
                        human_ssims.append(
                            ssim(
                                get_numpy(rgb),
                                get_numpy(image_infos["pixels"]),
                                data_range=1.0,
                                channel_axis=-1,
                                full=True,
                            )[1][human_mask].mean()
                        )
                
                if "vehicle_masks" in image_infos:
                    vehicle_mask = get_numpy(image_infos["vehicle_masks"]).astype(bool)
                    if "valid_masks" in image_infos:
                        vehicle_mask &= get_numpy(image_infos["valid_masks"]).astype(bool)
                    if vehicle_mask.sum() > 0:
                        vehicle_psnrs.append(
                            compute_psnr(
                                rgb[vehicle_mask], image_infos["pixels"][vehicle_mask]
                            )
                        )
                        vehicle_ssims.append(
                            ssim(
                                get_numpy(rgb),
                                get_numpy(image_infos["pixels"]),
                                data_range=1.0,
                                channel_axis=-1,
                                full=True,
                            )[1][vehicle_mask].mean()
                        )

            if save_video_kwargs is not None and (
                (frame_idx + 1) % save_video_kwargs["num_cams"] == 0
            ):
                frame_results = {
                    "rgbs": rgbs,
                    "gt_rgbs": gt_rgbs,
                    "rgb_sky_blend": rgb_sky_blend,
                    "rgb_sky": rgb_sky,
                    "Background_rgbs": Background_rgbs,
                    "RigidNodes_rgbs": RigidNodes_rgbs,
                    "DeformableNodes_rgbs": DeformableNodes_rgbs,
                    "SMPLNodes_rgbs": SMPLNodes_rgbs,
                    "Dynamic_rgbs": Dynamic_rgbs,
                    "rgb_error_maps": error_maps,
                    "depths": depths,
                    "lidar_on_images": lidar_on_images,
                    "opacities": opacities,
                    "gt_sky_masks": sky_masks,
                    "Background_depths": Background_depths,
                    "RigidNodes_depths": RigidNodes_depths,
                    "DeformableNodes_depths": DeformableNodes_depths,
                    "SMPLNodes_depths": SMPLNodes_depths,
                    "Dynamic_depths": Dynamic_depths,
                    "Background_opacities": Background_opacities,
                    "RigidNodes_opacities": RigidNodes_opacities,
                    "DeformableNodes_opacities": DeformableNodes_opacities,
                    "SMPLNodes_opacities": SMPLNodes_opacities,
                    "Dynamic_opacities": Dynamic_opacities,
                    "cam_names": cam_names,
                    "cam_ids": cam_ids,
                }
                vis_frame_dict.update(save_videos(
                    frame_results,
                    writers=stream_writers,
                    frame_idx=frame_idx // save_video_kwargs["num_cams"],
                    **save_video_kwargs,
                ))
                for buffer in frame_buffers:
                    buffer.clear()

            # Đánh giá giữa chừng chỉ cần số đo, không giữ ảnh của cả split trong RAM.
            if not retain_images and save_video_kwargs is None:
                for buffer in frame_buffers:
                    buffer.clear()

    if save_video_kwargs is not None:
        for writer in stream_writers.values():
            if hasattr(writer, "close"):
                writer.close()
        if save_video_kwargs.get("verbose", True):
            logger.info(f"saved video to {save_video_kwargs['save_pth']}")

    # messy aggregation...
    results_dict = {}
    if fps_frames > 0 and fps_seconds > 0:
        results_dict["render_fps"] = fps_frames / fps_seconds
        results_dict["render_width"], results_dict["render_height"] = fps_size
    results_dict["psnr"] = non_zero_mean(psnrs) if compute_metrics else -1
    results_dict["ssim"] = non_zero_mean(ssim_scores) if compute_metrics else -1
    results_dict["lpips"] = non_zero_mean(lpipss) if compute_metrics else -1
    if compute_metrics:
        results_dict["per_camera"] = {
            camera: {name: non_zero_mean(values) for name, values in lists.items()}
            for camera, lists in sorted(per_camera_metrics.items())
        }
    if compute_metrics:
        results_dict["frames"] = frame_records
        results_dict["depth"] = mean_depth_metrics(depth_frames)
    results_dict["occupied_psnr"] = non_zero_mean(occupied_psnrs) if compute_metrics else -1
    results_dict["occupied_ssim"] = non_zero_mean(occupied_ssims) if compute_metrics else -1
    results_dict["masked_psnr"] = non_zero_mean(masked_psnrs) if compute_metrics else -1
    results_dict["masked_ssim"] = non_zero_mean(masked_ssims) if compute_metrics else -1
    results_dict["human_psnr"] = non_zero_mean(human_psnrs) if compute_metrics else -1
    results_dict["human_ssim"] = non_zero_mean(human_ssims) if compute_metrics else -1
    results_dict["vehicle_psnr"] = non_zero_mean(vehicle_psnrs) if compute_metrics else -1
    results_dict["vehicle_ssim"] = non_zero_mean(vehicle_ssims) if compute_metrics else -1
    results_dict["rgbs"] = rgbs
    if len(depths) > 0:
        results_dict["depths"] = depths
    results_dict["cam_names"] = cam_names
    results_dict["cam_ids"] = cam_ids
    if len(opacities) > 0:
        results_dict["opacities"] = opacities
    if len(gt_rgbs) > 0:
        results_dict["gt_rgbs"] = gt_rgbs
    if len(error_maps) > 0:
        results_dict["rgb_error_maps"] = error_maps
    if len(rgb_sky_blend) > 0:
        results_dict["rgb_sky_blend"] = rgb_sky_blend
    if len(rgb_sky) > 0:
        results_dict["rgb_sky"] = rgb_sky
    if len(sky_masks) > 0:
        results_dict["gt_sky_masks"] = sky_masks
    if len(lidar_on_images) > 0:
        results_dict["lidar_on_images"] = lidar_on_images
    if len(Background_rgbs) > 0:
        results_dict["Background_rgbs"] = Background_rgbs
    if len(RigidNodes_rgbs) > 0:
        results_dict["RigidNodes_rgbs"] = RigidNodes_rgbs
    if len(DeformableNodes_rgbs) > 0:
        results_dict["DeformableNodes_rgbs"] = DeformableNodes_rgbs
    if len(SMPLNodes_rgbs) > 0:
        results_dict["SMPLNodes_rgbs"] = SMPLNodes_rgbs
    if len(Dynamic_rgbs) > 0:
        results_dict["Dynamic_rgbs"] = Dynamic_rgbs
    if len(Background_depths) > 0:
        results_dict["Background_depths"] = Background_depths
    if len(RigidNodes_depths) > 0:
        results_dict["RigidNodes_depths"] = RigidNodes_depths
    if len(DeformableNodes_depths) > 0:
        results_dict["DeformableNodes_depths"] = DeformableNodes_depths
    if len(SMPLNodes_depths) > 0:
        results_dict["SMPLNodes_depths"] = SMPLNodes_depths
    if len(Dynamic_depths) > 0:
        results_dict["Dynamic_depths"] = Dynamic_depths
    if len(Background_opacities) > 0:
        results_dict["Background_opacities"] = Background_opacities
    if len(RigidNodes_opacities) > 0:
        results_dict["RigidNodes_opacities"] = RigidNodes_opacities
    if len(DeformableNodes_opacities) > 0:
        results_dict["DeformableNodes_opacities"] = DeformableNodes_opacities
    if len(SMPLNodes_opacities) > 0:
        results_dict["SMPLNodes_opacities"] = SMPLNodes_opacities
    if len(Dynamic_opacities) > 0:
        results_dict["Dynamic_opacities"] = Dynamic_opacities
    if save_video_kwargs is not None:
        results_dict["vis_frame_dict"] = vis_frame_dict
    return results_dict


def save_videos(
    render_results: Dict[str, List[Tensor]],
    save_pth: str,
    layout: Callable,
    num_timestamps: int,
    keys: List[str] = ["gt_rgbs", "rgbs", "depths"],
    num_cams: int = 3,
    save_seperate_video: bool = False,
    save_images: bool = False,
    fps: int = 10,
    verbose: bool = True,
    writers: Optional[Dict] = None,
    frame_idx: int = 0,
):  
    if writers is not None:
        return_frame_dict = {}
        merged_list = []
        for key in keys:
            if "mask" in key:
                result_key = key.replace("mask", "opacities")
            else:
                result_key = key
            if result_key not in render_results or len(render_results[result_key]) == 0:
                continue
            frames = render_results[result_key]
            if key == "gt_sky_masks" or "mask" in key:
                frames = [np.stack([frame, frame, frame], axis=-1) for frame in frames]
            elif "depth" in key:
                opacity_key = key.replace("depths", "opacities")
                if opacity_key not in render_results:
                    continue
                frames = [
                    depth_visualizer(frame, opacity)
                    for frame, opacity in zip(frames, render_results[opacity_key])
                ]
            frame = to8b(layout(frames, render_results["cam_names"]))
            if save_seperate_video and frame_idx == 0 and "layout_written" not in writers:
                # drive2sim: camera boxes in the tiled frame, for Studio's video player
                writers["layout_written"] = True
                write_video_layout(save_pth, layout, frames, render_results["cam_names"], fps)
            if save_seperate_video:
                output_key = key
                output_path = save_pth.replace(".mp4", f"_{key}.mp4")
                output_path = output_path.replace(".png", f"_{key}.png")
                if output_key not in writers:
                    # Nhiều tiến trình ffmpeg chạy song song (save_seperate_video=True) với
                    # rc-lookahead mặc định của x264 chiếm >3 GiB RAM cho 9 luồng 2880x1536; giới
                    # hạn số luồng và lookahead giữ chất lượng CRF mặc định mà giảm ~1 GiB RAM.
                    writers[output_key] = imageio.get_writer(
                        output_path,
                        mode="I",
                        fps=fps,
                        output_params=[
                            "-threads",
                            "1",
                            "-x264-params",
                            "threads=1:lookahead-threads=1:rc-lookahead=1:ref=1:bframes=0",
                        ],
                    ) if num_timestamps > 1 else imageio.get_writer(output_path, mode="I")
                writers[output_key].append_data(frame)
                if frame_idx == num_timestamps // 2:
                    return_frame_dict[key] = frame
            else:
                merged_list.append(frame)
        if not save_seperate_video:
            frame = np.concatenate(merged_list, axis=0)
            if "concatenated_frame" not in writers:
                writers["concatenated_frame"] = imageio.get_writer(
                    save_pth, mode="I", fps=fps
                ) if num_timestamps > 1 else imageio.get_writer(save_pth, mode="I")
            writers["concatenated_frame"].append_data(frame)
            if frame_idx == num_timestamps // 2:
                return_frame_dict["concatenated_frame"] = frame
        return return_frame_dict

    if save_seperate_video:
        return_frame = save_seperate_videos(
            render_results,
            save_pth,
            layout,
            num_timestamps=num_timestamps,
            keys=keys,
            num_cams=num_cams,
            save_images=save_images,
            fps=fps,
            verbose=verbose,
        )
    else:
        return_frame = save_concatenated_videos(
            render_results,
            save_pth,
            layout,
            num_timestamps=num_timestamps,
            keys=keys,
            num_cams=num_cams,
            save_images=save_images,
            fps=fps,
            verbose=verbose,
        )
    return return_frame


def render_novel_views(trainer, render_data: list, save_path: str, fps: int = 30) -> None:
    """
    Perform rendering and save the result as a video.
    
    Args:
        trainer: Trainer object containing the rendering method
        render_data (list): List of dicts, each containing elements required for rendering a single frame
        save_path (str): Path to save the output video
        fps (int): Frames per second for the output video
    """
    trainer.set_eval()  
    
    writer = imageio.get_writer(save_path, mode='I', fps=fps)
    
    with torch.no_grad():
        for frame_data in render_data:
            # Move data to GPU
            for key, value in frame_data["cam_infos"].items():
                if isinstance(value, Tensor):
                    frame_data["cam_infos"][key] = value.to(trainer.device, non_blocking=True)
            for key, value in frame_data["image_infos"].items():
                if isinstance(value, Tensor):
                    frame_data["image_infos"][key] = value.to(trainer.device, non_blocking=True)
            
            # Perform rendering
            outputs = trainer(
                image_infos=frame_data["image_infos"],
                camera_infos=frame_data["cam_infos"],
                novel_view=True
            )
            
            # Extract RGB image and mask
            rgb = outputs["rgb"].cpu().numpy().clip(
                min=1.e-6, max=1-1.e-6
            )
            
            # Convert to uint8 and write to video
            if "egocar_masks" in frame_data["image_infos"]:
                rgb *= 1 - frame_data["image_infos"]["egocar_masks"].cpu().numpy()[..., None]
            rgb_uint8 = (rgb * 255).astype(np.uint8)
            writer.append_data(rgb_uint8)
    
    writer.close()
    print(f"Video saved to {save_path}")


def save_concatenated_videos(
    render_results: Dict[str, List[Tensor]],
    save_pth: str,
    layout: Callable,
    num_timestamps: int,
    keys: List[str] = ["gt_rgbs", "rgbs", "depths"],
    num_cams: int = 3,
    save_images: bool = False,
    fps: int = 10,
    verbose: bool = True,
):
    if num_timestamps == 1:  # it's an image
        writer = imageio.get_writer(save_pth, mode="I")
        return_frame_id = 0
    else:
        return_frame_id = num_timestamps // 2
        writer = imageio.get_writer(save_pth, mode="I", fps=fps)
    for i in trange(num_timestamps, desc="saving video", dynamic_ncols=True):
        merged_list = []
        cam_names = render_results["cam_names"][i * num_cams : (i + 1) * num_cams]
        for key in keys:
            # skip if the key is not in render_results
            if "mask" in key:
                new_key = key.replace("mask", "opacities")
                if new_key not in render_results or len(render_results[new_key]) == 0:
                    continue
                frames = render_results[new_key][i * num_cams : (i + 1) * num_cams]
            else:
                if key not in render_results or len(render_results[key]) == 0:
                    continue
                frames = render_results[key][i * num_cams : (i + 1) * num_cams]
            # convert to rgb if necessary
            if key == "gt_sky_masks":
                frames = [np.stack([frame, frame, frame], axis=-1) for frame in frames]
            elif "mask" in key:
                frames = [
                    np.stack([frame, frame, frame], axis=-1) for frame in frames
                ]
            elif "depth" in key:
                try:
                    opacities = render_results[key.replace("depths", "opacities")][
                        i * num_cams : (i + 1) * num_cams
                    ]
                except:
                    if "median" in key:
                        opacities = render_results[
                            key.replace("median_depths", "opacities")
                        ][i * num_cams : (i + 1) * num_cams]
                    else:
                        continue
                frames = [
                    depth_visualizer(frame, opacity)
                    for frame, opacity in zip(frames, opacities)
                ]
            tiled_img = layout(frames, cam_names)
            # frames = np.concatenate(frames, axis=1)
            merged_list.append(tiled_img)
        merged_frame = to8b(np.concatenate(merged_list, axis=0))
        if i == return_frame_id:
            return_frame = merged_frame
        writer.append_data(merged_frame)
    writer.close()
    if verbose:
        logger.info(f"saved video to {save_pth}")
    del render_results
    return {"concatenated_frame": return_frame}


def save_seperate_videos(
    render_results: Dict[str, List[Tensor]],
    save_pth: str,
    layout: Callable,
    num_timestamps: int,
    keys: List[str] = ["gt_rgbs", "rgbs", "depths"],
    num_cams: int = 3,
    fps: int = 10,
    verbose: bool = False,
    save_images: bool = False,
):
    return_frame_id = num_timestamps // 2
    return_frame_dict = {}
    for key in keys:
        tmp_save_pth = save_pth.replace(".mp4", f"_{key}.mp4")
        tmp_save_pth = tmp_save_pth.replace(".png", f"_{key}.png")
        if num_timestamps == 1:  # it's an image
            writer = imageio.get_writer(tmp_save_pth, mode="I")
        else:
            writer = imageio.get_writer(tmp_save_pth, mode="I", fps=fps)
        if "mask" not in key:
            if key not in render_results or len(render_results[key]) == 0:
                continue
        for i in range(num_timestamps):
            cam_names = render_results["cam_names"][i * num_cams : (i + 1) * num_cams]
            # skip if the key is not in render_results
            if "mask" in key:
                new_key = key.replace("mask", "opacities")
                if new_key not in render_results or len(render_results[new_key]) == 0:
                    continue
                frames = render_results[new_key][i * num_cams : (i + 1) * num_cams]
            else:
                if key not in render_results or len(render_results[key]) == 0:
                    continue
                frames = render_results[key][i * num_cams : (i + 1) * num_cams]
            # convert to rgb if necessary
            if key == "gt_sky_masks":
                frames = [np.stack([frame, frame, frame], axis=-1) for frame in frames]
            elif "mask" in key:
                frames = [
                    np.stack([frame, frame, frame], axis=-1) for frame in frames
                ]
            elif "depth" in key:
                try:
                    opacities = render_results[key.replace("depths", "opacities")][
                        i * num_cams : (i + 1) * num_cams
                    ]
                except:
                    if "median" in key:
                        opacities = render_results[
                            key.replace("median_depths", "opacities")
                        ][i * num_cams : (i + 1) * num_cams]
                    else:
                        continue
                frames = [
                    depth_visualizer(frame, opacity)
                    for frame, opacity in zip(frames, opacities)
                ]
            tiled_img = layout(frames, cam_names)
            if save_images:
                if i == 0:
                    os.makedirs(tmp_save_pth.replace(".mp4", ""), exist_ok=True)
                for j, frame in enumerate(frames):
                    imageio.imwrite(
                        tmp_save_pth.replace(".mp4", f"/{i:03d}_{j:03d}.png"),
                        to8b(frame),
                    )
            # frames = to8b(np.concatenate(frames, axis=1))
            frames = to8b(tiled_img)
            writer.append_data(frames)
            if i == return_frame_id:
                return_frame_dict[key] = frames
        # close the writer
        writer.close()
        del writer
        if verbose:
            logger.info(f"saved video to {tmp_save_pth}")
    del render_results
    return return_frame_dict