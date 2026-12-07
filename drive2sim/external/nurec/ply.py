"""Đọc, ghi và đổi hệ toạ độ PLY Gaussian của Instant NuRec (cần numpy).

PLY của Instant NuRec nằm trong hệ world của clip NCore; viewer và so sánh của drive2sim cần hệ
``world`` của cảnh (CONTRACTS mục 2), nên stage ``export.nurec_ply`` đổi hệ bằng các hàm ở đây.

File này chứa:
- ``read_ply``, ``write_ply``: PLY nhị phân little-endian một phần tử ``vertex``.
- ``viewer_ply``: chỉ giữ cột chuẩn 3DGS, bỏ Gaussian có giá trị không hữu hạn.
- ``transform_ply``: đổi vị trí và hướng Gaussian theo một biến đổi cứng.
- ``ncore_to_world``: ma trận hệ world của clip NCore → hệ ``world`` của cảnh, từ pose camera.
"""

from pathlib import Path

import numpy as np

MAX_POSE_ERROR_M = 0.1
PLY_TYPES = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4"}
VIEWER_PROPERTIES = frozenset(
    ["x", "y", "z", "nx", "ny", "nz", "opacity"]
    + [f"f_dc_{i}" for i in range(3)]
    + [f"scale_{i}" for i in range(3)]
    + [f"rot_{i}" for i in range(4)]
)


def read_ply(path: Path) -> tuple[list[str], np.ndarray]:
    """Đọc PLY nhị phân little-endian một phần tử ``vertex``.

    Returns:
        ``(dòng header, mảng có cấu trúc theo thuộc tính)``.

    Raises:
        ValueError: Nếu không phải PLY nhị phân little-endian hay có thuộc tính lạ.
    """
    with path.open("rb") as stream:
        header = []
        while True:
            line = stream.readline().decode("ascii", "replace").rstrip("\n")
            header.append(line)
            if line == "end_header":
                break
            if not line and len(header) > 200:
                raise ValueError(f"{path.name}: thiếu end_header")
        if "format binary_little_endian 1.0" not in header:
            raise ValueError(f"{path.name}: chỉ đọc được PLY nhị phân little-endian")
        count, props = 0, []
        for line in header:
            parts = line.split()
            if parts[:2] == ["element", "vertex"]:
                count = int(parts[2])
            elif parts[:1] == ["property"]:
                if parts[1] not in PLY_TYPES:
                    raise ValueError(f"{path.name}: kiểu thuộc tính lạ {parts[1]}")
                props.append((parts[2], PLY_TYPES[parts[1]]))
        data = np.frombuffer(stream.read(), dtype=np.dtype(props), count=count)
    return header, data


def write_ply(path: Path, header: list[str], data: np.ndarray) -> None:
    """Ghi lại PLY với header cũ (số phần tử cập nhật theo ``data``)."""
    lines = [
        f"element vertex {len(data)}" if line.startswith("element vertex") else line
        for line in header
    ]
    with path.open("wb") as stream:
        stream.write(("\n".join(lines) + "\n").encode("ascii"))
        stream.write(np.ascontiguousarray(data).tobytes())


def viewer_ply(header: list[str], data: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Đổi PLY của Instant NuRec về dạng 3DGS chuẩn để viewer đọc được.

    PLY gốc có thêm ``red``, ``green``, ``blue``, ``alpha``, ``road_mask``, ``sky_mask``; Spark
    2.4.0 (trang Xem 3D) nạp đủ splat của file đó nhưng vẽ ra khung đen; bỏ các cột này thì
    vẽ đúng.

    Returns:
        ``(header, data)`` chỉ còn cột chuẩn 3DGS, không còn Gaussian nào có NaN hay vô cực.
    """
    keep = [
        name
        for name in data.dtype.names or ()
        if name in VIEWER_PROPERTIES or name.startswith("f_rest_")
    ]
    finite = np.ones(len(data), dtype=bool)
    for name in keep:
        finite &= np.isfinite(data[name])
    out = np.empty(int(finite.sum()), dtype=[(name, data.dtype[name]) for name in keep])
    for name in keep:
        out[name] = data[name][finite]
    header = [
        line for line in header if not line.startswith("property ") or line.split()[-1] in keep
    ]
    return header, out


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tích quaternion (w, x, y, z), ``a`` một quaternion, ``b`` mảng ``[N, 4]``."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=1,
    )


def _rotation_quat(rotation: np.ndarray) -> np.ndarray:
    """Quaternion (w, x, y, z) của ma trận xoay 3×3."""
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    quat = np.array(q, dtype=np.float64)
    return quat / np.linalg.norm(quat)


def transform_ply(data: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Đổi hệ toạ độ Gaussian theo phép biến đổi cứng 4×4: vị trí và hướng (``rot_*``).

    Chỉ hợp với Gaussian không có SH bậc cao (``f_rest_*``), như PLY của Instant NuRec; tỉ lệ,
    độ mờ, màu giữ nguyên.

    Raises:
        ValueError: Nếu ``transform`` không phải biến đổi cứng hoặc PLY có ``f_rest_*``.
    """
    rotation, translation = transform[:3, :3], transform[:3, 3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6):
        raise ValueError("phép đổi hệ phải là biến đổi cứng (ma trận xoay trực chuẩn)")
    names = data.dtype.names or ()
    if any(name.startswith("f_rest_") for name in names):
        raise ValueError("PLY có SH bậc cao (f_rest_*): chưa hỗ trợ xoay SH")
    out = data.copy()
    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
    moved = xyz @ rotation.T + translation
    for i, axis in enumerate(("x", "y", "z")):
        out[axis] = moved[:, i]
    if all(f"rot_{i}" in names for i in range(4)):
        quats = np.stack([data[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float64)
        rotated = _quat_mul(_rotation_quat(rotation), quats)
        for i in range(4):
            out[f"rot_{i}"] = rotated[:, i]
    return out


def ncore_to_world(camera_to_ncore: np.ndarray, camera_to_world: np.ndarray) -> np.ndarray:
    """Ma trận hệ world của clip NCore → hệ ``world`` của cảnh drive2sim.

    Tính từ pose thật của cùng một camera ở cùng các khung trong hai hệ, không giả định clip đặt
    world thế nào: ``prep.ncore`` 0.3.0 đổi world của clip từ nghiêng theo ``image_00`` sang phẳng
    theo trọng lực, và phép đổi hằng trước đây làm PLY xoay lệch khoảng 7°
    (hàng chục mét ở xa gốc).

    Args:
        camera_to_ncore: ``[N, 4, 4]``, camera → world của clip.
        camera_to_world: ``[N, 4, 4]``, camera → world của cảnh, cùng thứ tự khung.

    Returns:
        Ma trận cứng 4×4, lấy ở khung đầu.

    Raises:
        ValueError: Nếu phép đổi của khung đầu không khớp các khung còn lại (lệch trên
            ``MAX_POSE_ERROR_M``).
    """
    transform = camera_to_world[0] @ np.linalg.inv(camera_to_ncore[0])
    u, _, vt = np.linalg.svd(transform[:3, :3])
    transform[:3, :3] = u @ vt
    transform[:3, 3] = camera_to_world[0][:3, 3] - transform[:3, :3] @ camera_to_ncore[0][:3, 3]
    moved = transform @ camera_to_ncore
    error = np.linalg.norm(moved[:, :3, 3] - camera_to_world[:, :3, 3], axis=1).max()
    if error > MAX_POSE_ERROR_M:
        raise ValueError(f"pose camera của clip NCore và của cảnh lệch nhau tới {error:.2f} m")
    return transform
