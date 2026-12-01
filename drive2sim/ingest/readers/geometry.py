"""Phép toán SE(3), quaternion và quy đổi hệ trục toạ độ thuần Python cho tầng ingest.

File này dùng chung cho mọi reader (``calib``, ``poses``, ``colmap``, ``nerfstudio``), bước quét
tự động (``probe.py``) và converter cảnh chuẩn (``custom.py``). Mọi quy ước đầu ra đều theo hệ
OpenCV (+X phải, +Y xuống, +Z trước) và phép biến đổi ``T_a_b`` đưa điểm từ hệ ``a`` sang hệ
``b`` (CONTRACTS mục 1).
"""

import math
import re
from collections.abc import Sequence

Matrix4 = list[list[float]]
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")


def natural_sort_key(value: object) -> list[tuple[int, object]]:
    """Khoá sắp xếp tự nhiên theo số (``frame_2`` đứng trước ``frame_10``).

    Tách các đoạn chữ số thành ``(0, int)`` và đoạn chữ thành ``(1, str)`` để so sánh an toàn
    giữa mọi tên file mà không bao giờ gây ``TypeError``.
    """
    return [
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in _NATURAL_SPLIT_RE.split(str(value))
        if part
    ]


# Ma trận xoay đổi từ hệ trục OpenCV (+X phải, +Y xuống, +Z trước) sang hệ FLU/ROS
# (+X trước, +Y trái, +Z lên): v_flu = R_FLU_FROM_CV @ v_cv.
_R_FLU_FROM_CV: Matrix4 = [
    [0.0, 0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]
# Nghịch đảo của _R_FLU_FROM_CV: đưa vector từ hệ FLU sang hệ OpenCV.
_R_CV_FROM_FLU: Matrix4 = [
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]
# Đổi trục camera giữa OpenGL/Nerfstudio (+X phải, +Y lên, -Z trước) và OpenCV (+X phải, +Y xuống,
# +Z trước). Ma trận tự nghịch đảo (diag(1, -1, -1, 1)), định thức +1.
_R_CV_FROM_GL: Matrix4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def identity_se3() -> Matrix4:
    """Trả về ma trận đơn vị 4×4."""
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat_mul(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> Matrix4:
    """Nhân hai ma trận 4×4."""
    return [
        [sum(float(left[i][k]) * float(right[k][j]) for k in range(4)) for j in range(4)]
        for i in range(4)
    ]


def invert_se3(matrix: Sequence[Sequence[float]]) -> Matrix4:
    """Tính nghịch đảo ma trận biến đổi cứng SE(3) 4×4: ``[R^T | -R^T t]``."""
    rot = [[float(matrix[i][j]) for j in range(3)] for i in range(3)]
    trans = [float(matrix[i][3]) for i in range(3)]
    rot_t = [[rot[j][i] for j in range(3)] for i in range(3)]
    inv_t = [-sum(rot_t[i][k] * trans[k] for k in range(3)) for i in range(3)]
    return [
        [rot_t[0][0], rot_t[0][1], rot_t[0][2], inv_t[0]],
        [rot_t[1][0], rot_t[1][1], rot_t[1][2], inv_t[1]],
        [rot_t[2][0], rot_t[2][1], rot_t[2][2], inv_t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def is_se3(matrix: Sequence[Sequence[float]], tol: float = 5e-2) -> bool:
    """Kiểm tra ma trận 4×4 có phải phép biến đổi cứng SE(3) hữu hạn và trực chuẩn không."""
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
        return False
    for row in matrix:
        if any(not math.isfinite(float(v)) for v in row):
            return False
    expected_last = (0.0, 0.0, 0.0, 1.0)
    if any(abs(float(a) - b) > tol for a, b in zip(matrix[3], expected_last)):
        return False
    r = [[float(matrix[i][j]) for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(3):
            dot = sum(r[k][i] * r[k][j] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > tol:
                return False
    det = (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )
    return abs(det - 1.0) <= tol


def flat_to_matrix4(values: Sequence[float]) -> Matrix4:
    """Đổi danh sách 12 số (3×4) hoặc 16 số (4×4) sang ma trận 4×4."""
    if len(values) == 12:
        return [
            [float(values[0]), float(values[1]), float(values[2]), float(values[3])],
            [float(values[4]), float(values[5]), float(values[6]), float(values[7])],
            [float(values[8]), float(values[9]), float(values[10]), float(values[11])],
            [0.0, 0.0, 0.0, 1.0],
        ]
    if len(values) == 16:
        return [[float(values[i * 4 + j]) for j in range(4)] for i in range(4)]
    raise ValueError(f"cần 12 hoặc 16 phần tử cho ma trận SE(3), nhận {len(values)}")


def quat_to_matrix4(
    quat: Sequence[float],
    translation: Sequence[float],
    order: str = "wxyz",
) -> Matrix4:
    """Dựng ma trận SE(3) 4×4 từ quaternion đơn vị và vector tịnh tiến ``[tx, ty, tz]``.

    Args:
        quat: 4 số thực theo thứ tự ``wxyz`` (COLMAP, nuScenes) hoặc ``xyzw`` (ROS, TUM, SciPy).
        translation: 3 số thực ``[tx, ty, tz]``.
        order: ``"wxyz"`` hoặc ``"xyzw"``.

    Returns:
        Ma trận 4×4.

    Raises:
        ValueError: Nếu quaternion có chuẩn 0 hoặc ``order`` không hợp lệ.
    """
    if len(quat) != 4 or len(translation) != 3:
        raise ValueError("cần 4 phần tử quaternion và 3 phần tử translation")
    if order == "wxyz":
        w, x, y, z = (float(v) for v in quat)
    elif order == "xyzw":
        x, y, z, w = (float(v) for v in quat)
    else:
        raise ValueError(f"thứ tự quaternion không hỗ trợ: {order}")
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12 or not math.isfinite(norm):
        raise ValueError("quaternion có độ dài bằng 0 hoặc không hữu hạn")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    tx, ty, tz = (float(v) for v in translation)
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w), tx],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w), ty],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y), tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def convert_extrinsics(
    matrix: Sequence[Sequence[float]],
    direction: str = "cam_to_ego",
    convention: str = "opencv",
) -> Matrix4:
    """Quy đổi ma trận extrinsics bất kỳ về chuẩn ``camera_to_ego`` với camera hệ OpenCV.

    Args:
        matrix: Ma trận 4×4 gốc.
        direction: ``"cam_to_ego"`` (``cam → ego``) hoặc ``"ego_to_cam"`` (``ego → cam``, sẽ đảo).
        convention: Hệ trục camera gốc: ``"opencv"`` (giữ nguyên), ``"flu"`` (camera gắn theo
            FLU +X trước/+Y trái/+Z lên), hoặc ``"opengl"`` (Nerfstudio/Blender +Y lên/-Z trước).

    Returns:
        Ma trận ``camera_to_ego`` 4×4 với trục camera theo OpenCV.

    Raises:
        ValueError: Nếu ``direction`` hoặc ``convention`` không hợp lệ.
    """
    mat = [[float(matrix[i][j]) for j in range(4)] for i in range(4)]
    if direction == "ego_to_cam":
        mat = invert_se3(mat)
    elif direction != "cam_to_ego":
        raise ValueError(f"chiều extrinsics không hỗ trợ: {direction}")

    if convention == "opencv":
        return mat
    if convention == "flu":
        # Điểm trong hệ camera OpenCV đổi sang FLU (R_FLU_FROM_CV) rồi đưa sang ego bằng mat.
        return mat_mul(mat, _R_FLU_FROM_CV)
    if convention == "opengl":
        return mat_mul(mat, _R_CV_FROM_GL)
    raise ValueError(f"quy ước trục camera không hỗ trợ: {convention}")


def convert_pose_opengl_to_opencv(cam_to_world_gl: Sequence[Sequence[float]]) -> Matrix4:
    """Đổi pose ``cam → world`` từ quy ước camera OpenGL/Nerfstudio sang OpenCV."""
    return mat_mul(cam_to_world_gl, _R_CV_FROM_GL)


def convert_pose_flu_to_opencv(matrix: Sequence[Sequence[float]]) -> Matrix4:
    """Đổi pose hệ FLU sang hệ OpenCV bằng biến đổi đồng dạng ``R @ T @ R^T``."""
    return mat_mul(mat_mul(_R_CV_FROM_FLU, matrix), _R_FLU_FROM_CV)


def format_matrix4(matrix: Sequence[Sequence[float]]) -> str:
    """Định dạng ma trận 4×4 thành 4 dòng văn bản chuẩn cho ``extrinsics/`` và ``ego_pose/``."""
    return "".join(
        " ".join(f"{float(matrix[row][col]):.18e}" for col in range(4)) + "\n" for row in range(4)
    )
