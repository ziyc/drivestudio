"""Toán hình học thuần Python cho bước ước lượng pose (G1 ``init.slam``).

Môi trường nhẹ của Studio không có numpy, nên mọi phép tính hậu xử lý (căn chỉnh quỹ đạo, nội
suy pose, mặt phẳng mặt đất, scale metric) viết bằng list thuần. Kích thước dữ liệu nhỏ (vài trăm
pose, vài nghìn điểm mẫu) nên tốc độ đủ dùng.

File này chứa:
- ``jacobi_eigh``: trị riêng / vector riêng của ma trận đối xứng nhỏ.
- ``rot_to_quat``, ``quat_to_rot``, ``slerp``, ``interpolate_poses``: quay và nội suy pose.
- ``align_sim3``: căn chỉnh Horn/Umeyama hai tập điểm (có hoặc không có scale).
- ``fit_plane_ransac``: mặt phẳng mặt đất từ đám điểm thưa.
- ``scale_from_camera_height``, ``scale_from_depth_ratios``: scale metric cho quỹ đạo SfM.
"""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

Vec3 = list[float]
Mat3 = list[list[float]]
Mat4 = list[list[float]]


def median(values: Sequence[float]) -> float:
    """Trung vị của dãy số không rỗng."""
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        raise ValueError("dãy rỗng")
    mid = n // 2
    return ordered[mid] if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Tích vô hướng."""
    return sum(x * y for x, y in zip(a, b))


def sub(a: Sequence[float], b: Sequence[float]) -> Vec3:
    """Hiệu hai vector."""
    return [x - y for x, y in zip(a, b)]


def cross(a: Sequence[float], b: Sequence[float]) -> Vec3:
    """Tích có hướng 3D."""
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def norm(a: Sequence[float]) -> float:
    """Độ dài vector."""
    return math.sqrt(dot(a, a))


def mat_vec(m: Sequence[Sequence[float]], v: Sequence[float]) -> Vec3:
    """Nhân ma trận 3×3 (hoặc khối 3×3 của 4×4) với vector 3."""
    return [m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] for i in range(3)]


def mat_mul4(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Mat4:
    """Nhân hai ma trận 4×4."""
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def invert_rigid(m: Sequence[Sequence[float]]) -> Mat4:
    """Nghịch đảo ma trận cứng 4×4 ``[R|t]``."""
    rt = [[m[j][i] for j in range(3)] for i in range(3)]
    t = [-(rt[i][0] * m[0][3] + rt[i][1] * m[1][3] + rt[i][2] * m[2][3]) for i in range(3)]
    return [rt[0] + [t[0]], rt[1] + [t[1]], rt[2] + [t[2]], [0.0, 0.0, 0.0, 1.0]]


def make_pose(rot: Sequence[Sequence[float]], trans: Sequence[float]) -> Mat4:
    """Ghép ``R`` 3×3 và ``t`` thành ma trận 4×4."""
    return [
        [float(rot[i][0]), float(rot[i][1]), float(rot[i][2]), float(trans[i])] for i in range(3)
    ] + [[0.0, 0.0, 0.0, 1.0]]


def jacobi_eigh(matrix: Sequence[Sequence[float]], max_sweeps: int = 60) -> tuple[list, list]:
    """Phân rã trị riêng ma trận đối xứng bằng phương pháp Jacobi.

    Args:
        matrix: Ma trận đối xứng ``n×n`` (n nhỏ, ví dụ 3 hoặc 4).
        max_sweeps: Số vòng quét tối đa.

    Returns:
        ``(eigenvalues, eigenvectors)`` sắp tăng dần; ``eigenvectors[k]`` là vector riêng thứ k.
    """
    n = len(matrix)
    a = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < 1e-22:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-300:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    order = sorted(range(n), key=lambda i: a[i][i])
    values = [a[i][i] for i in order]
    vectors = [[v[k][i] for k in range(n)] for i in order]
    return values, vectors


def quat_to_rot(q: Sequence[float]) -> Mat3:
    """Quaternion ``(w, x, y, z)`` → ma trận quay 3×3."""
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]


def rot_to_quat(r: Sequence[Sequence[float]]) -> list[float]:
    """Ma trận quay 3×3 → quaternion ``(w, x, y, z)`` với ``w ≥ 0``."""
    tr = r[0][0] + r[1][1] + r[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s]
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2
        q = [(r[2][1] - r[1][2]) / s, 0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s]
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2
        q = [(r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s]
    else:
        s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2
        q = [(r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s]
    if q[0] < 0:
        q = [-v for v in q]
    n = norm(q)
    return [v / n for v in q]


def rotation_angle_deg(r: Sequence[Sequence[float]]) -> float:
    """Góc quay (độ) của ma trận quay 3×3."""
    c = max(-1.0, min(1.0, (r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0))
    return math.degrees(math.acos(c))


def slerp(q0: Sequence[float], q1: Sequence[float], t: float) -> list[float]:
    """Nội suy cầu hai quaternion ``(w, x, y, z)``."""
    d = dot(q0, q1)
    if d < 0:
        q1 = [-v for v in q1]
        d = -d
    if d > 0.9995:
        out = [a + t * (b - a) for a, b in zip(q0, q1)]
    else:
        theta = math.acos(d)
        s0 = math.sin((1 - t) * theta) / math.sin(theta)
        s1 = math.sin(t * theta) / math.sin(theta)
        out = [s0 * a + s1 * b for a, b in zip(q0, q1)]
    n = norm(out)
    return [v / n for v in out]


def interpolate_poses(poses: Sequence[Optional[Mat4]]) -> tuple[list[Mat4], list[int]]:
    """Điền pose thiếu bằng nội suy; giữ pose gần nhất ở hai đầu.

    Args:
        poses: Dãy pose 4×4 theo khung, ``None`` ở khung chưa đăng ký.

    Returns:
        ``(poses_đủ, chỉ_số_khung_đã_điền)``.

    Raises:
        ValueError: Nếu không có pose nào.
    """
    known = [i for i, p in enumerate(poses) if p is not None]
    if not known:
        raise ValueError("không có khung nào có pose")
    filled: list[Mat4] = []
    missing: list[int] = []
    for i, pose in enumerate(poses):
        if pose is not None:
            filled.append([list(row) for row in pose])
            continue
        missing.append(i)
        before = [k for k in known if k < i]
        after = [k for k in known if k > i]
        if not before or not after:
            src = poses[before[-1] if before else after[0]]
            filled.append([list(row) for row in src])  # type: ignore[union-attr]
            continue
        a, b = before[-1], after[0]
        t = (i - a) / (b - a)
        pa, pb = poses[a], poses[b]
        q = slerp(rot_to_quat(pa), rot_to_quat(pb), t)  # type: ignore[arg-type]
        trans = [pa[k][3] + t * (pb[k][3] - pa[k][3]) for k in range(3)]  # type: ignore[index]
        filled.append(make_pose(quat_to_rot(q), trans))
    return filled, missing


@dataclass(frozen=True)
class Similarity:
    """Biến đổi tương tự ``x' = s · R · x + t``."""

    scale: float
    rotation: Mat3
    translation: Vec3

    def apply(self, point: Sequence[float]) -> Vec3:
        """Áp biến đổi lên một điểm."""
        rp = mat_vec(self.rotation, point)
        return [self.scale * rp[i] + self.translation[i] for i in range(3)]


def align_sim3(
    src: Sequence[Sequence[float]], dst: Sequence[Sequence[float]], with_scale: bool = True
) -> Similarity:
    """Tìm ``(s, R, t)`` cực tiểu ``Σ‖dst_i − (s R src_i + t)‖²`` (Horn 1987, quaternion).

    Args:
        src: Điểm nguồn (ví dụ tâm camera ước lượng).
        dst: Điểm đích cùng thứ tự (ví dụ tâm camera GT).
        with_scale: ``False`` thì giữ ``s = 1`` (căn chỉnh SE(3)).

    Raises:
        ValueError: Nếu ít hơn 3 cặp điểm hoặc hai dãy khác độ dài.
    """
    if len(src) != len(dst) or len(src) < 3:
        raise ValueError("cần ≥ 3 cặp điểm cùng số lượng")
    n = len(src)
    mu_s = [sum(p[k] for p in src) / n for k in range(3)]
    mu_d = [sum(p[k] for p in dst) / n for k in range(3)]
    a = [sub(p, mu_s) for p in src]
    b = [sub(p, mu_d) for p in dst]
    s_mat = [[sum(a[i][r] * b[i][c] for i in range(n)) for c in range(3)] for r in range(3)]
    sxx, sxy, sxz = s_mat[0]
    syx, syy, syz = s_mat[1]
    szx, szy, szz = s_mat[2]
    n_mat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]
    _, vecs = jacobi_eigh(n_mat)
    rot = quat_to_rot(vecs[-1])
    scale = 1.0
    if with_scale:
        denom = sum(dot(p, p) for p in a)
        if denom <= 0:
            raise ValueError("các điểm nguồn trùng nhau")
        scale = sum(dot(b[i], mat_vec(rot, a[i])) for i in range(n)) / denom
    rm = mat_vec(rot, mu_s)
    trans = [mu_d[k] - scale * rm[k] for k in range(3)]
    return Similarity(scale, rot, trans)


@dataclass(frozen=True)
class Plane:
    """Mặt phẳng ``n·x + d = 0`` với ``‖n‖ = 1``."""

    normal: Vec3
    offset: float
    inliers: int

    def signed_distance(self, point: Sequence[float]) -> float:
        """Khoảng cách có dấu từ điểm tới mặt phẳng."""
        return dot(self.normal, point) + self.offset


def _plane_from_points(points: Sequence[Sequence[float]]) -> tuple[Vec3, float]:
    """Mặt phẳng bình phương tối thiểu: pháp tuyến = vector riêng nhỏ nhất của hiệp phương sai."""
    n = len(points)
    mu = [sum(p[k] for p in points) / n for k in range(3)]
    cov = [
        [sum((p[r] - mu[r]) * (p[c] - mu[c]) for p in points) for c in range(3)] for r in range(3)
    ]
    _, vecs = jacobi_eigh(cov)
    normal = vecs[0]
    length = norm(normal)
    normal = [v / length for v in normal]
    return normal, -dot(normal, mu)


def fit_plane_ransac(
    points: Sequence[Sequence[float]],
    threshold: float,
    iterations: int = 300,
    seed: int = 0,
    up_hint: Optional[Sequence[float]] = None,
    max_tilt_deg: float = 30.0,
) -> Optional[Plane]:
    """Tìm mặt phẳng nhiều inlier nhất bằng RANSAC rồi tinh chỉnh bằng bình phương tối thiểu.

    Args:
        points: Đám điểm 3D.
        threshold: Ngưỡng khoảng cách inlier (cùng đơn vị với điểm).
        iterations: Số lần thử.
        seed: Hạt giống ngẫu nhiên (kết quả lặp lại được).
        up_hint: Hướng lên ước lượng; nếu có, chỉ nhận mặt phẳng lệch ≤ ``max_tilt_deg``.
        max_tilt_deg: Góc lệch tối đa giữa pháp tuyến và ``up_hint``.

    Returns:
        ``Plane`` (pháp tuyến cùng chiều ``up_hint`` nếu có) hoặc ``None`` khi < 3 điểm.
    """
    if len(points) < 3:
        return None
    rng = random.Random(seed)
    cos_tilt = math.cos(math.radians(max_tilt_deg))
    best: Optional[tuple[Vec3, float]] = None
    best_count = 0
    for _ in range(iterations):
        p0, p1, p2 = rng.sample(list(points), 3)
        normal = cross(sub(p1, p0), sub(p2, p0))
        length = norm(normal)
        if length < 1e-12:
            continue
        normal = [v / length for v in normal]
        if up_hint is not None and abs(dot(normal, up_hint)) < cos_tilt * norm(up_hint):
            continue
        offset = -dot(normal, p0)
        count = sum(1 for p in points if abs(dot(normal, p) + offset) < threshold)
        if count > best_count:
            best, best_count = (normal, offset), count
    if best is None:
        return None
    inliers = [p for p in points if abs(dot(best[0], p) + best[1]) < threshold]
    normal, offset = _plane_from_points(inliers) if len(inliers) >= 3 else best
    if up_hint is not None and dot(normal, up_hint) < 0:
        normal, offset = [-v for v in normal], -offset
    return Plane(normal, offset, len(inliers))


# Chiều cao camera mặc định theo loại xe (m), dùng khi người dùng không đo.
DEFAULT_CAMERA_HEIGHT_M: dict[str, float] = {
    "car": 1.65,
    "suv": 1.8,
    "van": 2.0,
    "truck": 2.6,
    "bus": 3.0,
}


def scale_from_camera_height(
    cam_to_world: Sequence[Sequence[Sequence[float]]],
    points: Sequence[Sequence[float]],
    camera_height_m: float,
    seed: int = 0,
) -> dict[str, object]:
    """Ước lượng scale metric từ chiều cao camera so với mặt đường.

    Hướng lên khởi tạo bằng trung bình trục −y camera (OpenCV, y hướng xuống) trên thế giới. Lấy
    các điểm thưa nằm dưới camera (cao độ tương đối âm, gần quỹ đạo theo phương ngang), RANSAC mặt
    phẳng với pháp tuyến gần hướng lên, rồi ``scale = h / trung_vị(khoảng_cách tâm camera → mặt
    phẳng)``.

    Args:
        cam_to_world: Pose camera → thế giới (hệ SfM, chưa có scale).
        points: Điểm thưa 3D (hệ SfM).
        camera_height_m: Chiều cao camera so với mặt đất (m).
        seed: Hạt giống RANSAC.

    Returns:
        Dict ``{"ok", "scale", "sfm_height", "ground_inliers", "candidates", "reason"}``.
    """
    centers = [[p[0][3], p[1][3], p[2][3]] for p in cam_to_world]
    up = [0.0, 0.0, 0.0]
    for pose in cam_to_world:
        for k in range(3):
            up[k] -= pose[k][1]
    up_len = norm(up)
    if up_len < 1e-9 or len(centers) < 2:
        return {"ok": False, "scale": None, "reason": "không xác định được hướng lên"}
    up = [v / up_len for v in up]
    steps = [norm(sub(centers[i], centers[i - 1])) for i in range(1, len(centers))]
    step = median(steps) if steps else 0.0
    path_len = sum(steps)
    if path_len <= 1e-9:
        return {"ok": False, "scale": None, "reason": "camera gần như đứng yên"}
    # Bán kính ngang: vài lần bước khung, đủ phủ mặt đường trước camera.
    radius = max(10.0 * step, 0.05 * path_len)
    candidates: list[Vec3] = []
    for pt in points:
        best_h: Optional[float] = None
        for c in centers[:: max(1, len(centers) // 50)]:
            d = sub(pt, c)
            h = dot(d, up)
            lateral = norm([d[k] - h * up[k] for k in range(3)])
            if lateral < radius and h < 0:
                best_h = h if best_h is None else max(best_h, h)
        if best_h is not None:
            candidates.append(list(pt))
    if len(candidates) < 20:
        return {
            "ok": False,
            "scale": None,
            "candidates": len(candidates),
            "reason": "quá ít điểm thưa dưới camera để dựng mặt đường",
        }
    rough = [-dot(sub(p, centers[0]), up) for p in candidates]
    threshold = max(0.02 * median([abs(v) for v in rough]), 1e-6)
    plane = fit_plane_ransac(candidates, threshold, seed=seed, up_hint=up)
    if plane is None or plane.inliers < 15:
        return {
            "ok": False,
            "scale": None,
            "candidates": len(candidates),
            "reason": "không tìm được mặt phẳng mặt đường",
        }
    heights = [plane.signed_distance(c) for c in centers]
    sfm_height = median(heights)
    if sfm_height <= 0:
        return {"ok": False, "scale": None, "reason": "mặt phẳng tìm được nằm trên camera"}
    return {
        "ok": True,
        "scale": camera_height_m / sfm_height,
        "sfm_height": sfm_height,
        "ground_inliers": plane.inliers,
        "candidates": len(candidates),
        "ground_normal": plane.normal,
        "reason": None,
    }


def scale_from_depth_ratios(ratios: Sequence[float], min_pairs: int = 50) -> dict[str, object]:
    """Scale metric từ tỉ số ``độ_sâu_LiDAR / độ_sâu_SfM`` tại các keypoint.

    Dùng trung vị sau khi bỏ 10 % hai đầu (chống ngoại lai do vật động, biên vật thể).

    Returns:
        Dict ``{"ok", "scale", "pairs", "spread", "reason"}``; ``spread`` là độ lệch tương đối giữa
        phân vị 25 và 75.
    """
    vals = sorted(r for r in ratios if r > 0 and math.isfinite(r))
    if len(vals) < min_pairs:
        return {
            "ok": False,
            "scale": None,
            "pairs": len(vals),
            "reason": f"chỉ có {len(vals)} cặp độ sâu LiDAR/SfM (cần ≥ {min_pairs})",
        }
    cut = len(vals) // 10
    core = vals[cut : len(vals) - cut] or vals
    scale = median(core)
    q1, q3 = vals[len(vals) // 4], vals[(3 * len(vals)) // 4]
    return {
        "ok": True,
        "scale": scale,
        "pairs": len(vals),
        "spread": (q3 - q1) / scale if scale else None,
        "reason": None,
    }
