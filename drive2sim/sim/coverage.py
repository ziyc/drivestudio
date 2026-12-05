"""Đo phần ảnh render mà cảnh Gaussian không phủ (vùng "trống"), cho từng lần ``render.novel``.

File này chứa:
- ``pinhole_K``: ma trận nội của camera pinhole từ ``CameraSpec`` (``fx..cy`` hoặc ``fov_deg``).
- ``ground_mask``: pixel có tia cắt mặt phẳng đường trong vòng ``GROUND_RANGE_M`` mét.
- ``frame_coverage``: số đo một khung từ ảnh alpha (độ phủ của splat) và mặt nạ mặt đường.
- ``summarize``: gộp các khung thành ``NovelCoverage`` để ghi vào ``novel.json``.

"Trống" là alpha < 0,5: pixel đó chủ yếu là trời (hoặc đen), mô hình sinh phải vẽ thêm. "Mỏng" là
alpha < 0,9: splat phủ một phần, thường nhoè. Đo trên mặt đất trong 40 m như con số "53,1 % mặt
đất trong 40 m là predicted" của dashsplat. ``drive2sim.sim.render_video`` gọi file này; chỉ cần
numpy. Xem ARCHITECTURE mục 2.20, CONTRACTS mục 8.1.
"""

import math
from collections.abc import Sequence
from typing import Any, Optional

import numpy as np

from drive2sim.core.schema import NovelCoverage

GROUND_RANGE_M = 40.0
HOLE_ALPHA = 0.5
THIN_ALPHA = 0.9


def pinhole_K(intrinsics: dict[str, Any], width: int, height: int) -> Optional[np.ndarray]:
    """Ma trận nội 3×3 của camera pinhole, như ``prepare_virtual_camera`` dựng.

    Args:
        intrinsics: ``CameraSpec.intrinsics`` (``fx, fy, cx, cy`` hoặc ``fov_deg`` ngang).
        width: Chiều rộng ảnh, pixel.
        height: Chiều cao ảnh, pixel.

    Returns:
        Ma trận ``float64[3, 3]``, hoặc ``None`` nếu không đủ thông tin.
    """
    if all(key in intrinsics for key in ("fx", "fy", "cx", "cy")):
        fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
        cx, cy = float(intrinsics["cx"]), float(intrinsics["cy"])
    elif "fov_deg" in intrinsics:
        fx = fy = width / (2 * math.tan(math.radians(float(intrinsics["fov_deg"])) / 2))
        cx, cy = width / 2, height / 2
    else:
        return None
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def ground_mask(
    T_camera_world: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    ground_height: float,
    up: np.ndarray,
    max_range_m: float = GROUND_RANGE_M,
) -> np.ndarray:
    """Pixel có tia cắt mặt phẳng đường (độ cao ``ground_height`` theo ``up``) trong tầm.

    Args:
        T_camera_world: Pose camera → world 4×4.
        K: Ma trận nội pinhole 3×3.
        width: Chiều rộng ảnh, pixel.
        height: Chiều cao ảnh, pixel.
        ground_height: Độ cao mặt đường theo trục ``up``.
        up: Trục lên đơn vị của world.
        max_range_m: Khoảng cách ngang tối đa tính từ camera, mét.

    Returns:
        Mảng ``bool[H, W]``.
    """
    ys, xs = np.mgrid[0:height, 0:width]
    rays = (
        np.stack(
            [(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones(xs.shape)], -1
        )
        @ np.asarray(T_camera_world, dtype=np.float64)[:3, :3].T
    )
    down = rays @ up
    above = float(np.asarray(T_camera_world)[:3, 3] @ up - ground_height)
    hits = down < -1e-6
    t = np.where(hits, above / np.where(hits, -down, 1.0), 0.0)
    offset = rays * t[..., None]
    horizontal = np.linalg.norm(offset - (offset @ up)[..., None] * up, axis=-1)
    return hits & (above > 0) & (horizontal < max_range_m)


def frame_coverage(alpha: np.ndarray, ground: Optional[np.ndarray]) -> dict[str, float]:
    """Số đo một khung.

    Args:
        alpha: Độ phủ của splat ``float[H, W]`` trong ``[0, 1]``.
        ground: Mặt nạ mặt đất ``bool[H, W]`` hoặc ``None`` (camera không phải pinhole).

    Returns:
        ``image_hole_frac`` và, khi có ``ground`` không rỗng, ``ground_hole_frac``,
        ``ground_thin_frac`` (tỉ lệ trên số pixel mặt đất).
    """
    alpha = np.asarray(alpha, dtype=np.float32)
    row = {"image_hole_frac": float((alpha < HOLE_ALPHA).mean())}
    if ground is not None and ground.any():
        total = float(ground.sum())
        row["ground_hole_frac"] = float((ground & (alpha < HOLE_ALPHA)).sum() / total)
        row["ground_thin_frac"] = float((ground & (alpha < THIN_ALPHA)).sum() / total)
    return row


def summarize(
    rows: Sequence[dict[str, float]], estimated_road: bool, assumed_height: bool
) -> NovelCoverage:
    """Gộp số đo các khung thành ``NovelCoverage``.

    Args:
        rows: Kết quả ``frame_coverage`` của các khung.
        estimated_road: Đã ước lượng được độ cao mặt đường (có số đo mặt đất).
        assumed_height: Độ cao mặt đường dùng giá trị giả định (camera cao 1,6 m).

    Returns:
        ``NovelCoverage`` với trung bình và phân vị 90 của từng số đo.
    """

    def stats(key: str) -> tuple[Optional[float], Optional[float]]:
        values = [row[key] for row in rows if key in row]
        if not values:
            return None, None
        return round(float(np.mean(values)), 4), round(float(np.percentile(values, 90)), 4)

    image_mean, image_p90 = stats("image_hole_frac")
    hole_mean, hole_p90 = stats("ground_hole_frac")
    thin_mean, thin_p90 = stats("ground_thin_frac")
    return NovelCoverage(
        frames=len(rows),
        image_hole_frac=image_mean or 0.0,
        image_hole_frac_p90=image_p90 or 0.0,
        ground_hole_frac=hole_mean,
        ground_hole_frac_p90=hole_p90,
        ground_thin_frac=thin_mean,
        ground_thin_frac_p90=thin_p90,
        ground_range_m=GROUND_RANGE_M if estimated_road else None,
        assumed_road_height=assumed_height,
    )
