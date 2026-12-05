"""Làm lệch calibration camera có kiểm soát, cho sensitivity analysis (ARCHITECTURE mục 2.17).

# drive2sim: module mới, không có trong DriveStudio gốc.

Mỗi camera được chọn nhận một phép lệch cố định ``Δ`` trong hệ của chính camera: quay một góc
``rot_deg`` quanh một trục ngẫu nhiên và dời ``trans_m`` mét theo một hướng ngẫu nhiên. Pose mọi
khung đổi thành ``c2w · Δ``: giống lỗi extrinsic thật (cố định theo thời gian, khác nhau giữa các
camera). Trục và hướng lấy từ ``numpy.random.default_rng([seed, chỉ số camera])`` nên cùng tham
số luôn cho cùng phép lệch, ở lúc train, đánh giá, xem và render L2.

Áp lên pose mà loader đã nạp (``camera_data[i].cam_to_worlds``, và ``cam_to_worlds_start``,
``cam_to_worlds_end`` nếu loader có cho rolling shutter), trước khi chiếu LiDAR lên ảnh, nên một
chỗ dùng cho mọi dataset và dữ liệu chuẩn trên đĩa không đổi.

Config (``data.pixel_source``, do ``train.drivestudio`` đặt; vắng hoặc bằng 0 là không lệch):
``calib_rot_deg``, ``calib_trans_m``, ``calib_cameras`` (chỉ số camera như
``data.pixel_source.cameras``; vắng là mọi camera), ``calib_seed``.

File này chứa ``perturbation``, ``apply_calib_perturb``.
"""

import math
from collections.abc import Iterable, Mapping
from typing import Any, Optional

import numpy as np
import torch

POSE_ATTRIBUTES = ("cam_to_worlds", "cam_to_worlds_start", "cam_to_worlds_end")


def perturbation(rot_deg: float, trans_m: float, seed: int, camera_index: int) -> np.ndarray:
    """Ma trận lệch 4×4 ``Δ`` (hệ camera) của một camera.

    Args:
        rot_deg: Góc quay, độ (``>= 0``).
        trans_m: Độ dời, mét (``>= 0``).
        seed: Seed chung của run.
        camera_index: Chỉ số camera (khác camera thì khác trục, hướng).

    Returns:
        Ma trận ``float64`` 4×4 SE(3); đơn vị khi cả hai bằng 0.
    """
    rng = np.random.default_rng([int(seed), int(camera_index)])
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    angle = math.radians(float(rot_deg))
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    rotation = np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
    delta = np.eye(4)
    delta[:3, :3] = rotation
    delta[:3, 3] = float(trans_m) * direction
    return delta


def apply_calib_perturb(pixel_source: Any, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Áp phép lệch lên pose của các camera được chọn trong ``pixel_source``.

    Args:
        pixel_source: Pixel source đã nạp (có ``camera_data``: chỉ số → dữ liệu camera).
        cfg: ``data.pixel_source`` của config.

    Returns:
        Mỗi camera đã lệch một dict ``{"camera", "rot_deg", "trans_m", "delta"}`` (để ghi log);
        rỗng khi không lệch.

    Raises:
        ValueError: Nếu ``calib_cameras`` có chỉ số không nằm trong các camera đã nạp, hoặc góc,
            độ dời âm.
    """
    rot_deg = float(cfg.get("calib_rot_deg", 0.0) or 0.0)
    trans_m = float(cfg.get("calib_trans_m", 0.0) or 0.0)
    if rot_deg < 0 or trans_m < 0:
        raise ValueError(f"calib_rot_deg, calib_trans_m phải >= 0, nhận {rot_deg}, {trans_m}")
    if rot_deg == 0 and trans_m == 0:
        return []
    seed = int(cfg.get("calib_seed", 0) or 0)
    loaded = list(pixel_source.camera_data.keys())
    chosen: Optional[Iterable[Any]] = cfg.get("calib_cameras")
    cameras = loaded if chosen is None else [int(c) for c in chosen]
    unknown = [c for c in cameras if c not in pixel_source.camera_data]
    if unknown:
        raise ValueError(f"calib_cameras có camera không nạp: {unknown}; camera đã nạp: {loaded}")
    applied = []
    for camera in cameras:
        data = pixel_source.camera_data[camera]
        delta_np = perturbation(rot_deg, trans_m, seed, camera)
        for name in POSE_ATTRIBUTES:
            poses = getattr(data, name, None)
            if isinstance(poses, torch.Tensor):
                delta = torch.as_tensor(delta_np, dtype=poses.dtype, device=poses.device)
                setattr(data, name, poses @ delta)
        applied.append(
            {"camera": camera, "rot_deg": rot_deg, "trans_m": trans_m, "delta": delta_np.tolist()}
        )
    return applied
