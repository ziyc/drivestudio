"""Đánh giá quỹ đạo ước lượng so với pose GT: ATE và RPE.

Hai chế độ:
- ``sim3``: căn chỉnh Sim(3) (Umeyama/Horn, có scale) — đo hình dạng quỹ đạo, bỏ qua sai số scale.
- ``se3``: căn chỉnh SE(3) (không scale) — đo cả scale metric đã chọn (chiều cao camera / LiDAR).

ATE là RMSE vị trí sau căn chỉnh. RPE tính trên cặp khung cách nhau ``delta``: sai số tịnh tiến
tương đối (m, sau khi nhân scale căn chỉnh) và sai số quay (độ). Ghép khung theo thứ tự (cùng số
khung) hoặc theo ``frame_keys`` nếu cả hai file có.

File này chứa ``trajectory_errors``, ``evaluate_files``.
"""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from drive2sim.ingest.readers.poses import ParsedPoses, parse_pose_directory, parse_pose_file
from drive2sim.slam.geometry import (
    align_sim3,
    invert_rigid,
    mat_mul4,
    median,
    norm,
    rotation_angle_deg,
)

Mat4 = list[list[float]]


def _rmse(values: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values)) if values else float("nan")


def _stats(values: Sequence[float]) -> dict[str, float]:
    return {
        "rmse": _rmse(values),
        "mean": sum(values) / len(values) if values else float("nan"),
        "median": median(values) if values else float("nan"),
        "max": max(values) if values else float("nan"),
    }


def trajectory_errors(
    est: Sequence[Sequence[Sequence[float]]],
    gt: Sequence[Sequence[Sequence[float]]],
    delta: int = 1,
) -> dict[str, object]:
    """Tính ATE/RPE giữa hai dãy pose (thế giới ← ego) cùng thứ tự khung.

    Args:
        est: Pose ước lượng 4×4.
        gt: Pose GT 4×4, cùng số phần tử với ``est``.
        delta: Khoảng cách khung cho RPE.

    Returns:
        ``{"num_frames", "gt_path_length_m", "sim3": {...}, "se3": {...}}``; mỗi chế độ có
        ``scale`` (Sim(3)), ``ate_m`` (rmse/mean/median/max), ``rpe_trans_m``, ``rpe_rot_deg``, và
        ``scale_error_pct`` (chênh scale ước lượng so với GT, chỉ ở ``sim3``).

    Raises:
        ValueError: Nếu hai dãy khác độ dài hoặc < 3 khung.
    """
    if delta < 1 or delta >= len(est):
        raise ValueError("delta phải trong [1, số khung - 1]")
    if len(est) != len(gt):
        raise ValueError(f"số khung khác nhau: ước lượng {len(est)}, GT {len(gt)}")
    if len(est) < 3:
        raise ValueError("cần ≥ 3 khung để đánh giá")
    est_c = [[p[0][3], p[1][3], p[2][3]] for p in est]
    gt_c = [[p[0][3], p[1][3], p[2][3]] for p in gt]
    path = sum(norm([gt_c[i][k] - gt_c[i - 1][k] for k in range(3)]) for i in range(1, len(gt)))
    out: dict[str, object] = {"num_frames": len(est), "gt_path_length_m": path, "delta": delta}
    for mode, with_scale in (("sim3", True), ("se3", False)):
        sim = align_sim3(est_c, gt_c, with_scale=with_scale)
        aligned = [sim.apply(c) for c in est_c]
        ate = [norm([aligned[i][k] - gt_c[i][k] for k in range(3)]) for i in range(len(gt))]
        rpe_t: list[float] = []
        rpe_r: list[float] = []
        for i in range(len(gt) - delta):
            j = i + delta
            rel_e = mat_mul4(invert_rigid(est[i]), est[j])
            rel_g = mat_mul4(invert_rigid(gt[i]), gt[j])
            t_e = [sim.scale * rel_e[k][3] for k in range(3)]
            t_g = [rel_g[k][3] for k in range(3)]
            rpe_t.append(norm([t_e[k] - t_g[k] for k in range(3)]))
            err = mat_mul4(invert_rigid(rel_g), rel_e)
            rpe_r.append(rotation_angle_deg(err))
        entry: dict[str, object] = {
            "scale": sim.scale,
            "ate_m": _stats(ate),
            "rpe_trans_m": _stats(rpe_t),
            "rpe_rot_deg": _stats(rpe_r),
        }
        if with_scale:
            # Scale Sim(3) = 1 nghĩa là scale metric khớp GT; lệch bao nhiêu % là sai số scale.
            entry["scale_error_pct"] = (1.0 / sim.scale - 1.0) * 100.0 if sim.scale else None
        out[mode] = entry
    return out


def _load(path: Path) -> ParsedPoses:
    parsed = parse_pose_directory(path) if path.is_dir() else parse_pose_file(path)
    if parsed is None:
        raise ValueError(f"không đọc được pose ở {path}")
    if parsed.error:
        raise ValueError(f"{path}: {parsed.error}")
    return parsed


def _relative_to_first(poses: Sequence[Mat4]) -> list[Mat4]:
    inv0 = invert_rigid(poses[0])
    return [mat_mul4(inv0, p) for p in poses]


def evaluate_files(
    est_path: Path, gt_path: Path, delta: int = 1, max_frames: Optional[int] = None
) -> dict[str, object]:
    """Đọc hai file/thư mục pose rồi tính ATE/RPE.

    Hai quỹ đạo được đưa về hệ của khung đầu (``T_0⁻¹ · T_i``) trước khi đánh giá, nên chế độ
    ``se3`` so được quỹ đạo khung-0-đơn-vị của ``init.slam`` với GT ở hệ thế giới bất kỳ.

    Args:
        est_path: Pose ước lượng (ví dụ ``poses.txt`` của ``init.slam``).
        gt_path: Pose GT (file hoặc thư mục ma trận mỗi khung).
        delta: Khoảng cách khung cho RPE.
        max_frames: Chỉ xét ``max_frames`` khung đầu (khi GT dài hơn).

    Returns:
        Kết quả ``trajectory_errors`` kèm ``est_path``, ``gt_path``, ``matched_by``.
    """
    est = _load(Path(est_path))
    gt = _load(Path(gt_path))
    est_poses, gt_poses = list(est.poses), list(gt.poses)
    matched_by = "order"
    if est.frame_keys and gt.frame_keys:
        gt_map = {k.lstrip("0") or "0": p for k, p in zip(gt.frame_keys, gt.poses)}
        pairs = [
            (p, gt_map[k.lstrip("0") or "0"])
            for k, p in zip(est.frame_keys, est.poses)
            if (k.lstrip("0") or "0") in gt_map
        ]
        if len(pairs) < 3:
            raise ValueError("ít hơn 3 frame_keys chung; không ghép theo thứ tự ngầm")
        est_poses, gt_poses = [a for a, _ in pairs], [b for _, b in pairs]
        matched_by = "frame_keys"
    n = min(len(est_poses), len(gt_poses))
    if max_frames:
        n = min(n, max_frames)
    if matched_by == "order" and len(est_poses) != len(gt_poses) and not max_frames:
        raise ValueError(
            f"số khung khác nhau ({len(est_poses)} vs {len(gt_poses)}); dùng --max-frames"
        )
    result = trajectory_errors(
        _relative_to_first(est_poses[:n]), _relative_to_first(gt_poses[:n]), delta=delta
    )
    result.update({"est_path": str(est_path), "gt_path": str(gt_path), "matched_by": matched_by})
    return result
