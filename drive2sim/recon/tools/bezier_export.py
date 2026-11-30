"""Đọc vật động BezierGS (``BezierNodes``) từ state checkpoint cho các tool xuất và kiểm tra.

``BezierNodes`` (``recon/models/nodes/bezier.py``) không lưu vị trí Gaussian mà lưu đường Bézier:
vị trí ở thời điểm ``t`` là tâm vật cộng độ lệch của từng Gaussian, cả hai tính theo tham số ``u``
của vật. File này tính lại vị trí đó bằng numpy (không cần PyTorch hay GPU) và dùng cho:

- ``export_ply.py``: đặt vật động vào ``scene.ply`` ở một khung (``means_at``).
- ``export_preview.py``: gói xem trước chỉ phát được vật cứng (một file Gaussian trong hệ vật
  và pose 4×4 theo khung, CONTRACTS mục 7). ``actor_tracks`` khớp một pose cứng cho mỗi vật ở
  mỗi khung (Kabsch có trọng số opacity) và ghi sai số còn lại, vì Gaussian của BezierGS có thể
  chạy lệch nhau (vật không hoàn toàn cứng).
- ``check_bezier_motion.py``: ``trajectory_check`` so chuyển động đã học với box của dataset
  (hướng, độ lớn bước, sai số vị trí).

Hàm nhận ``state`` là dict tên → mảng numpy (state của node ``BezierNodes`` trong checkpoint, đã
đổi tensor sang numpy). Các khoá dùng: ``_control_points [N, K, 3]``, ``point_ids [N, 1]``,
``traj_control_points [I, K, 3]``, ``time_control_points [I, K, 1]``, ``exist_range [I, 2]``,
``instances_fv [F, I]``, ``_opacities [N, 1]`` (logit), và nếu có ``normalized_timestamps [F]``,
``instances_trans [F, I, 3]`` (tâm box world, chỉ checkpoint từ bản này trở đi mới có).
"""

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

TRACK_PREFIX = "bezier_"
MIN_BOX_STEP_M = 0.05  # bước box ngắn hơn thì bỏ khi so hướng (box đứng yên hoặc rung)


def bernstein(ts: np.ndarray, order: int) -> np.ndarray:
    """Hệ số Bernstein ``C(n, k) · t^k · (1 − t)^(n − k)``, giống ``bezier_math.bernstein``.

    Args:
        ts: Tham số, shape ``[T, 1]``.
        order: Bậc Bézier ``n``.

    Returns:
        Mảng ``[T, n + 1]``.
    """
    ks = np.arange(order + 1)
    coeffs = np.array([math.comb(order, int(k)) for k in ks], dtype=float)
    return coeffs * ts**ks * (1 - ts) ** (order - ks)


def timestamps(state: dict) -> np.ndarray:
    """Thời gian chuẩn hoá ``[0, 1]`` của các khung.

    Checkpoint cũ (trước khi ``BezierNodes`` lưu ``normalized_timestamps``) không có khoá này; khi
    đó dùng các khung cách đều, đúng với cảnh chụp đều nhịp (Waymo 10 Hz), và ghi cảnh báo.

    Args:
        state: State của ``BezierNodes``.

    Returns:
        Mảng ``[F]``.
    """
    if "normalized_timestamps" in state:
        return np.asarray(state["normalized_timestamps"], dtype=float).reshape(-1)
    num_frames = np.asarray(state["instances_fv"]).shape[0]
    logger.warning(
        "checkpoint BezierNodes không có normalized_timestamps; dùng %d khung cách đều", num_frames
    )
    return np.linspace(0.0, 1.0, num_frames)


def _order(state: dict) -> int:
    return np.asarray(state["_control_points"]).shape[1] - 1


def means_at(state: dict, time: float) -> tuple[np.ndarray, np.ndarray]:
    """Vị trí world và độ hiện của mọi Gaussian ở thời điểm ``time``, như ``BezierNodes.means_at``.

    Args:
        state: State của ``BezierNodes``.
        time: Thời gian chuẩn hoá của khung.

    Returns:
        ``(means [N, 3], valid [N] bool)``; ``valid`` đúng khi ``time`` nằm trong khoảng xuất hiện
        ``exist_range`` của vật chứa Gaussian.
    """
    order = _order(state)
    time_cp = np.asarray(state["time_control_points"], dtype=float)  # [I, K, 1]
    u = (bernstein(np.array([[time]]), order) @ time_cp)[:, 0, 0]  # [I]
    basis = bernstein(u[:, None], order)  # [I, K]
    ids = np.asarray(state["point_ids"]).reshape(-1).astype(int)
    control_points = np.asarray(state["_control_points"], dtype=float)
    offsets = np.einsum("nk,nkd->nd", basis[ids], control_points)
    centers = np.einsum("ik,ikd->id", basis, np.asarray(state["traj_control_points"], dtype=float))
    exist = np.asarray(state["exist_range"], dtype=float)
    in_range = (exist[:, 0] <= time) & (time <= exist[:, 1])
    return offsets + centers[ids], in_range[ids]


def rigid_fit(
    src: np.ndarray, dst: np.ndarray, weights: Optional[np.ndarray] = None
) -> tuple[np.ndarray, np.ndarray]:
    """Phép quay và dịch tốt nhất đưa ``src`` về ``dst`` (Kabsch có trọng số).

    Ít hơn 3 điểm thì không xác định được phép quay: trả phép dịch giữa hai trọng tâm.

    Args:
        src: Điểm nguồn ``[n, 3]``.
        dst: Điểm đích ``[n, 3]``, cùng thứ tự.
        weights: Trọng số ``[n]``; ``None`` là bằng nhau.

    Returns:
        ``(R [3, 3], t [3])`` sao cho ``dst ≈ src @ R.T + t``.
    """
    w = np.ones(len(src)) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    src_center = w @ src
    dst_center = w @ dst
    if len(src) < 3:
        return np.eye(3), dst_center - src_center
    cov = (src - src_center).T @ ((dst - dst_center) * w[:, None])
    u, _, vt = np.linalg.svd(cov)
    sign = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    return rotation, dst_center - rotation @ src_center


@dataclass
class ActorTracks:
    """Vật BezierGS đổi sang vật cứng cho gói xem trước.

    Attributes:
        track_ids: ``bezier_<chỉ số vật>``, theo thứ tự vật trong node.
        local_means: Vị trí từng Gaussian trong hệ của vật chứa nó, ``[N, 3]``. Hệ vật là hệ world
            dịch về trọng tâm (theo opacity) của vật ở khung đầu tiên vật xuất hiện, nên pose ở
            khung đó là phép dịch thuần, quaternion của Gaussian giữ nguyên.
        poses: ``poses[f][k]``: ma trận 4×4 (16 số theo hàng) đưa điểm từ hệ vật ``k`` sang world ở
            khung ``f``, ``None`` khi vật không hiện.
        rigid_residual: Sai số RMS (mét, trọng số opacity) lớn nhất qua các khung giữa vị trí
            BezierGS thật và vị trí theo pose cứng, mỗi vật một số.
    """

    track_ids: list[str]
    local_means: np.ndarray
    poses: list[list[Optional[list[float]]]]
    rigid_residual: list[float]


def _weights(state: dict, min_opacity: float) -> np.ndarray:
    """Opacity của từng Gaussian; Gaussian dưới ``min_opacity`` có trọng số 0."""
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(state["_opacities"], dtype=float).reshape(-1)))
    return np.where(opacity > min_opacity, opacity, 0.0)


def actor_tracks(state: dict, min_opacity: float) -> ActorTracks:
    """Khớp một pose cứng cho mỗi vật ở mỗi khung vật hiện.

    Args:
        state: State của ``BezierNodes``.
        min_opacity: Gaussian mờ hơn mức này không tham gia khớp pose (như ngưỡng lọc khi xuất).

    Returns:
        ``ActorTracks``. Vật không có Gaussian nào đủ đục thì mọi pose là ``None``.
    """
    times = timestamps(state)
    ids = np.asarray(state["point_ids"]).reshape(-1).astype(int)
    num_actors = np.asarray(state["traj_control_points"]).shape[0]
    weights = _weights(state, min_opacity)
    frame_means = [means_at(state, float(t)) for t in times]
    local = np.zeros((len(ids), 3))
    poses: list[list[Optional[list[float]]]] = [[None] * num_actors for _ in times]
    residuals: list[float] = []
    for actor in range(num_actors):
        own = ids == actor
        w = weights[own]
        frames = [f for f, (_, valid) in enumerate(frame_means) if own.any() and valid[own][0]]
        if not frames or w.sum() <= 0:
            residuals.append(0.0)
            continue
        first = frame_means[frames[0]][0][own]
        local[own] = first - (w / w.sum()) @ first
        worst = 0.0
        for frame in frames:
            world = frame_means[frame][0][own]
            rotation, translation = rigid_fit(local[own], world, w)
            matrix = np.eye(4)
            matrix[:3, :3], matrix[:3, 3] = rotation, translation
            poses[frame][actor] = matrix.reshape(-1).tolist()
            error = np.linalg.norm(local[own] @ rotation.T + translation - world, axis=-1)
            worst = max(worst, float(np.sqrt((w * error**2).sum() / w.sum())))
        residuals.append(worst)
    track_ids = [f"{TRACK_PREFIX}{k:04d}" for k in range(num_actors)]
    return ActorTracks(track_ids, local, poses, residuals)


def _summary(values: list[float], reducer: Callable[[list[float]], float]) -> Optional[float]:
    return float(reducer(values)) if values else None


def trajectory_check(state: dict, min_opacity: float = 0.005) -> list[dict]:
    """So chuyển động đã học của từng vật với tâm box của dataset ở các khung có box.

    Chuyển động đã học là trọng tâm (theo opacity) của các Gaussian của vật, lấy từ pose cứng của
    ``actor_tracks``. Vì độ lệch Gaussian không có tâm ở 0 (độ lệch là ``R_t · p`` của điểm LiDAR),
    tool so độ dời kể từ khung box đầu, không so vị trí tuyệt đối.

    Args:
        state: State của ``BezierNodes``, phải có ``instances_trans``.
        min_opacity: Ngưỡng opacity như ``actor_tracks``.

    Returns:
        Mỗi vật một dict: ``track_id``; ``box_frames`` (số khung có box); ``box_steps`` (số cặp
        khung box liên tiếp mà box dời ít nhất ``MIN_BOX_STEP_M``); ``heading_cos_mean``,
        ``heading_cos_min`` (cosin giữa bước dời đã học và bước dời box, 1 là cùng hướng);
        ``speed_ratio_median`` (độ dài bước đã học / bước box); ``position_error_mean_m``,
        ``position_error_max_m`` (sai lệch độ dời kể từ khung box đầu); ``rigid_residual_m``.
        Giá trị không tính được (vật không có bước hay khung hợp lệ) là ``None``.

    Raises:
        ValueError: Nếu state không có ``instances_trans`` (checkpoint train trước bản này).
    """
    if "instances_trans" not in state:
        raise ValueError(
            "checkpoint BezierNodes không có instances_trans (tâm box theo khung); train lại bằng "
            "bản code hiện tại để kiểm được chuyển động"
        )
    box = np.asarray(state["instances_trans"], dtype=float)  # [F, I, 3]
    fv = np.asarray(state["instances_fv"]).astype(bool)  # [F, I]
    tracks = actor_tracks(state, min_opacity)
    report = []
    for actor, track_id in enumerate(tracks.track_ids):
        frames = [f for f in np.where(fv[:, actor])[0] if tracks.poses[f][actor] is not None]
        learned = {f: np.asarray(tracks.poses[f][actor]).reshape(4, 4)[:3, 3] for f in frames}
        cosines, ratios, errors = [], [], []
        if frames:
            start = frames[0]
            for frame in frames:
                moved = learned[frame] - learned[start]
                errors.append(
                    float(np.linalg.norm(moved - (box[frame, actor] - box[start, actor])))
                )
            for prev, cur in zip(frames[:-1], frames[1:]):
                box_step = box[cur, actor] - box[prev, actor]
                step = learned[cur] - learned[prev]
                box_len = float(np.linalg.norm(box_step))
                if box_len < MIN_BOX_STEP_M:
                    continue
                step_len = float(np.linalg.norm(step))
                cosines.append(float(step @ box_step) / (box_len * step_len) if step_len else 0.0)
                ratios.append(step_len / box_len)
        report.append(
            {
                "track_id": track_id,
                "box_frames": int(fv[:, actor].sum()),
                "box_steps": len(cosines),
                "heading_cos_mean": _summary(cosines, np.mean),
                "heading_cos_min": _summary(cosines, np.min),
                "speed_ratio_median": _summary(ratios, np.median),
                "position_error_mean_m": _summary(errors, np.mean),
                "position_error_max_m": _summary(errors, np.max),
                "rigid_residual_m": tracks.rigid_residual[actor],
            }
        )
    return report
