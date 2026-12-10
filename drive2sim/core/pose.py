"""Chuyển đổi giữa ma trận 4×4 SE(3), ma trận quay 3×3 và quaternion ``(w, x, y, z)``.

File này chứa:
- ``quat_to_matrix``: đổi quaternion ``(w, x, y, z)`` sang ma trận quay 3×3.
- ``matrix_to_quat``: đổi ma trận quay 3×3 sang quaternion đơn vị ``(w, x, y, z)``.
- ``transform_to_matrix``: đổi ``Transform`` (hoặc dict ``{translation, rotation_wxyz}``) sang
  ma trận 4×4 SE(3).
- ``matrix_to_transform``: đổi ma trận 4×4 SE(3) sang ``Transform``.

Được dùng bởi ``drive2sim/sim/trajectory.py`` (đọc/ghi ``trajectory.json``) và
``drive2sim/sim/server/sensorsim.py`` (chuyển đổi pose cho gRPC). Quy ước quaternion theo thứ tự
``(w, x, y, z)`` và ``T_a_b`` đưa điểm từ hệ ``a`` sang hệ ``b`` (CONTRACTS mục 1).
"""

from collections.abc import Mapping
from typing import Any, Union

import numpy as np

from drive2sim.core.schema import Transform


def quat_to_matrix(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Đổi quaternion ``(w, x, y, z)`` sang ma trận quay 3×3, tự chuẩn hoá.

    Args:
        w: Thành phần vô hướng của quaternion.
        x: Thành phần trục x.
        y: Thành phần trục y.
        z: Thành phần trục z.

    Returns:
        Ma trận quay ``float64`` kích thước ``(3, 3)``.
    """
    norm = float(np.sqrt(w * w + x * x + y * y + z * z)) or 1.0
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat(r: np.ndarray) -> tuple[float, float, float, float]:
    """Đổi ma trận quay 3×3 sang quaternion đơn vị ``(w, x, y, z)``.

    Dùng thuật toán Shepperd theo đường chéo lớn nhất để tránh mất độ chính xác khi góc quay
    gần 180 độ.

    Args:
        r: Ma trận quay kích thước ``(3, 3)``.

    Returns:
        Bộ bốn số thực ``(w, x, y, z)`` có độ dài 1.
    """
    trace = float(np.trace(r))
    if trace > 0:
        s = float(np.sqrt(trace + 1.0)) * 2.0
        return (
            0.25 * s,
            float(r[2, 1] - r[1, 2]) / s,
            float(r[0, 2] - r[2, 0]) / s,
            float(r[1, 0] - r[0, 1]) / s,
        )
    i = int(np.argmax(np.diag(r)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = float(np.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k])) * 2.0
    q = [0.0, 0.0, 0.0]
    q[i] = 0.25 * s
    q[j] = float(r[j, i] + r[i, j]) / s
    q[k] = float(r[k, i] + r[i, k]) / s
    return float(r[k, j] - r[j, k]) / s, q[0], q[1], q[2]


def transform_to_matrix(transform: Union[Transform, Mapping[str, Any]]) -> np.ndarray:
    """Đổi ``Transform`` hoặc dict ``{translation, rotation_wxyz}`` sang ma trận 4×4 SE(3).

    Args:
        transform: Đối tượng ``Transform`` hoặc mapping chứa hai khoá ``translation`` và
            ``rotation_wxyz``.

    Returns:
        Ma trận ``float64`` kích thước ``(4, 4)``.
    """
    if isinstance(transform, Transform):
        translation = transform.translation
        w, x, y, z = transform.rotation_wxyz
    else:
        translation = transform["translation"]
        w, x, y, z = transform["rotation_wxyz"]
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = quat_to_matrix(float(w), float(x), float(y), float(z))
    matrix[:3, 3] = [float(translation[0]), float(translation[1]), float(translation[2])]
    return matrix


def matrix_to_transform(matrix: np.ndarray) -> Transform:
    """Đổi ma trận 4×4 SE(3) sang ``Transform`` (``{translation, rotation_wxyz}``).

    Args:
        matrix: Ma trận kích thước ``(4, 4)`` có khối ``[:3, :3]`` là ma trận quay.

    Returns:
        Đối tượng ``Transform`` đã chuẩn hoá.

    Raises:
        ValueError: Nếu ``matrix`` không có dạng ``(4, 4)``.
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"expected (4, 4) transform matrix, got {arr.shape}")
    w, x, y, z = matrix_to_quat(arr[:3, :3])
    return Transform(
        translation=(float(arr[0, 3]), float(arr[1, 3]), float(arr[2, 3])),
        rotation_wxyz=(float(w), float(x), float(y), float(z)),
    )
