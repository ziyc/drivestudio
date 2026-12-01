"""Đọc và nhận diện thông số camera (intrinsics và extrinsics) từ nhiều định dạng file.

Hỗ trợ:
- File văn bản ``.txt``: vector 4/8/9 số intrinsics, ma trận 3×3, ma trận SE(3) 3×4 hoặc 4×4,
  và định dạng khoá-giá trị kiểu KITTI (``K_00: ...``, ``P_rect_00: ...``).
- File ``.json``: ``ftheta`` JSON (NVIDIA/PhysicalAI), dict intrinsics/extrinsics kiểu nuScenes,
  ZOD, PHENIKAA, WoodScape hoặc ``scene_spec.json``.
- File ``.yaml`` / ``.yml``: OpenCV / ROS ``camera_info`` (``camera_matrix``,
  ``distortion_coefficients``, ``distortion_model``) và Kalibr.

Mỗi kết quả extrinsics ghi rõ chiều ma trận và quy ước trục có được nêu tường minh trong file hay
không (``direction_explicit``, ``convention_explicit``), để bước ``probe`` biết khi nào tự chạy 1
bước và khi nào cần hỏi xác nhận.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import yaml

from drive2sim.ingest.readers.geometry import (
    Matrix4,
    flat_to_matrix4,
    is_se3,
    quat_to_matrix4,
)

CALIB_SUFFIXES: frozenset[str] = frozenset({".txt", ".json", ".yaml", ".yml"})
FTHETA_KEYS: tuple[str, ...] = (
    "resolution",
    "principal_point",
    "reference_poly",
    "pixeldist_to_angle_poly",
    "angle_to_pixeldist_poly",
    "max_angle",
    "linear_cde",
)
_CAM_TO_EGO_KEYS = (
    "camera_to_ego",
    "cam_to_ego",
    "cam2ego",
    "t_ego_cam",
    "sensor_to_ego",
    "sensor2ego",
    "cam_to_vehicle",
    "cam2vehicle",
    "camera_to_vehicle",
    "t_vehicle_cam",
    "cam_to_pose",
)
_EGO_TO_CAM_KEYS = (
    "ego_to_cam",
    "ego_to_camera",
    "ego2cam",
    "t_cam_ego",
    "vehicle_to_cam",
    "vehicle_to_camera",
    "vehicle2cam",
    "t_cam_vehicle",
)


@dataclass(frozen=True)
class ParsedIntrinsics:
    """Thông số nội tại camera đọc được từ một file."""

    camera_hint: Optional[str]
    model: str
    model_explicit: bool
    values: Union[list[float], dict[str, object]]
    resolution: Optional[tuple[int, int]] = None
    max_angle: Optional[float] = None


@dataclass(frozen=True)
class ParsedExtrinsics:
    """Thông số ngoại tại camera đọc được từ một file."""

    camera_hint: Optional[str]
    matrix: Matrix4
    direction: str  # "cam_to_ego" | "ego_to_cam"
    direction_explicit: bool
    convention: str  # "opencv" | "flu" | "opengl"
    convention_explicit: bool


def _try_floats(text: str) -> Optional[list[float]]:
    tokens = text.replace(",", " ").split()
    if not tokens:
        return None
    out: list[float] = []
    for token in tokens:
        try:
            value = float(token)
        except ValueError:
            return None
        if not math.isfinite(value):
            return None
        out.append(value)
    return out


def _as_matrix4(obj: object) -> Optional[Matrix4]:
    """Đổi list 4×4, 3×4, phẳng 12/16 số hoặc dict ``{rotation/quaternion, translation}``."""
    if isinstance(obj, dict):
        if "data" in obj and isinstance(obj["data"], list):
            return _as_matrix4(obj["data"])
        trans = obj.get("translation") or obj.get("t") or obj.get("tvec")
        rot = obj.get("rotation") or obj.get("R") or obj.get("r")
        quat = obj.get("quaternion") or obj.get("q") or obj.get("qvec")
        if isinstance(trans, list) and len(trans) == 3:
            if (
                isinstance(rot, list)
                and len(rot) == 4
                and all(isinstance(v, (int, float)) for v in rot)
            ):
                # nuScenes style: rotation là quaternion [w, x, y, z]
                try:
                    return quat_to_matrix4(rot, trans, order="wxyz")
                except ValueError:
                    return None
            if (
                isinstance(rot, list)
                and len(rot) == 3
                and all(isinstance(r, list) and len(r) == 3 for r in rot)
            ):
                mat = [
                    [float(rot[i][0]), float(rot[i][1]), float(rot[i][2]), float(trans[i])]
                    for i in range(3)
                ] + [[0.0, 0.0, 0.0, 1.0]]
                return mat if is_se3(mat) else None
            if (
                isinstance(rot, list)
                and len(rot) == 9
                and all(isinstance(v, (int, float)) for v in rot)
            ):
                mat = [
                    [
                        float(rot[i * 3]),
                        float(rot[i * 3 + 1]),
                        float(rot[i * 3 + 2]),
                        float(trans[i]),
                    ]
                    for i in range(3)
                ] + [[0.0, 0.0, 0.0, 1.0]]
                return mat if is_se3(mat) else None
            if isinstance(quat, list) and len(quat) == 4:
                order = str(obj.get("quaternion_order", "wxyz")).lower()
                if order not in ("wxyz", "xyzw"):
                    order = "wxyz"
                try:
                    return quat_to_matrix4(quat, trans, order=order)
                except ValueError:
                    return None
        return None
    if not isinstance(obj, list) or not obj:
        return None
    if all(isinstance(v, (int, float)) for v in obj):
        if len(obj) not in (12, 16):
            return None
        mat = flat_to_matrix4([float(v) for v in obj])
        return mat if is_se3(mat) else None
    if len(obj) in (3, 4) and all(isinstance(r, list) and len(r) == 4 for r in obj):
        rows = [[float(v) for v in r] for r in obj]
        if len(rows) == 3:
            rows.append([0.0, 0.0, 0.0, 1.0])
        return rows if is_se3(rows) else None
    return None


def _extract_3x3_k(obj: object) -> Optional[tuple[float, float, float, float]]:
    """Đọc ``(fx, fy, cx, cy)`` từ ma trận 3×3 (phẳng 9 số hoặc OpenCV ``{data: [...]}``)."""
    if isinstance(obj, dict) and isinstance(obj.get("data"), list):
        obj = obj["data"]
    if not isinstance(obj, list):
        return None
    flat: list[float]
    if len(obj) == 9 and all(isinstance(v, (int, float)) for v in obj):
        flat = [float(v) for v in obj]
    elif len(obj) == 3 and all(isinstance(r, list) and len(r) == 3 for r in obj):
        flat = [float(v) for r in obj for v in r]
    elif len(obj) == 12 and all(isinstance(v, (int, float)) for v in obj):
        # Ma trận chiếu P 3×4
        vals = [float(v) for v in obj]
        flat = [vals[0], vals[1], vals[2], vals[4], vals[5], vals[6], vals[8], vals[9], vals[10]]
    else:
        return None
    fx, s, cx, _, fy, cy, z0, z1, one = flat
    if not all(math.isfinite(v) for v in flat):
        return None
    if fx <= 0 or fy <= 0 or abs(z0) > 1e-3 or abs(z1) > 1e-3 or abs(one - 1.0) > 1e-3:
        return None
    if abs(s) > 10.0:
        return None
    return fx, fy, cx, cy


def _detect_convention(mapping: dict[str, object]) -> tuple[str, bool]:
    raw = mapping.get("convention") or mapping.get("coordinate_convention") or mapping.get("frame")
    if isinstance(raw, str):
        low = raw.strip().lower()
        if "flu" in low or "ros" in low:
            return "flu", True
        if "opengl" in low or "blender" in low or "nerfstudio" in low:
            return "opengl", True
        if "opencv" in low or "rdf" in low:
            return "opencv", True
    return "opencv", False


def _parse_intrinsics_dict(
    data: dict[str, object], camera_hint: Optional[str]
) -> Optional[ParsedIntrinsics]:
    """Đọc thông số nội tại từ một dict JSON/YAML (F-theta, OpenCV/ROS YAML hoặc generic)."""
    if all(key in data for key in FTHETA_KEYS):
        res_raw = data.get("resolution")
        resolution = (
            (int(res_raw[0]), int(res_raw[1]))
            if isinstance(res_raw, list) and len(res_raw) == 2
            else None
        )
        max_angle = (
            float(data["max_angle"]) if isinstance(data.get("max_angle"), (int, float)) else None
        )
        return ParsedIntrinsics(
            camera_hint=camera_hint,
            model="ftheta",
            model_explicit=True,
            values=dict(data),
            resolution=resolution,
            max_angle=max_angle,
        )

    resolution: Optional[tuple[int, int]] = None
    if isinstance(data.get("image_width"), (int, float)) and isinstance(
        data.get("image_height"), (int, float)
    ):
        resolution = (int(data["image_width"]), int(data["image_height"]))
    elif isinstance(data.get("w"), (int, float)) and isinstance(data.get("h"), (int, float)):
        resolution = (int(data["w"]), int(data["h"]))
    elif isinstance(data.get("resolution"), list) and len(data["resolution"]) == 2:
        resolution = (int(data["resolution"][0]), int(data["resolution"][1]))

    k_params: Optional[tuple[float, float, float, float]] = None
    for key in ("camera_matrix", "K", "k", "intrinsic", "camera_intrinsic", "intrinsics"):
        if key in data:
            k_params = _extract_3x3_k(data[key])
            if k_params is not None:
                break
    if k_params is None:
        fx = data.get("fx") or data.get("fl_x")
        fy = data.get("fy") or data.get("fl_y") or fx
        cx = data.get("cx")
        cy = data.get("cy")
        if all(isinstance(v, (int, float)) for v in (fx, fy, cx, cy)):
            if float(fx) > 0 and float(fy) > 0:  # type: ignore[arg-type]
                k_params = (float(fx), float(fy), float(cx), float(cy))  # type: ignore[arg-type]

    if k_params is None:
        return None

    fx, fy, cx, cy = k_params
    dist_raw = (
        data.get("distortion_coefficients")
        or data.get("distortion")
        or data.get("dist_coeffs")
        or data.get("D")
        or data.get("d")
    )
    if isinstance(dist_raw, dict) and isinstance(dist_raw.get("data"), list):
        dist_raw = dist_raw["data"]
    dist: list[float] = (
        [float(v) for v in dist_raw if isinstance(v, (int, float))]
        if isinstance(dist_raw, list)
        else []
    )
    if not dist and any(k in data for k in ("k1", "k2", "p1", "p2", "k3", "k4")):
        if "k4" in data or "equidistant" in str(data.get("camera_model", "")).lower():
            dist = [float(data.get(k, 0.0)) for k in ("k1", "k2", "k3", "k4")]
        else:
            dist = [float(data.get(k, 0.0)) for k in ("k1", "k2", "p1", "p2", "k3")]

    raw_model = str(
        data.get("model")
        or data.get("camera_model")
        or data.get("distortion_model")
        or data.get("model_type")
        or ""
    ).lower()
    if any(word in raw_model for word in ("fisheye", "equidistant", "kannala")):
        d4 = (dist + [0.0] * 4)[:4]
        return ParsedIntrinsics(
            camera_hint=camera_hint,
            model="opencv_fisheye",
            model_explicit=True,
            values=[fx, fy, cx, cy, *d4],
            resolution=resolution,
        )
    if "ideal" in raw_model:
        return ParsedIntrinsics(
            camera_hint=camera_hint,
            model="ideal_pinhole",
            model_explicit=True,
            values=[fx, fy, cx, cy],
            resolution=resolution,
        )
    if any(word in raw_model for word in ("pinhole", "plumb_bob", "radtan", "opencv")):
        d5 = (dist + [0.0] * 5)[:5]
        return ParsedIntrinsics(
            camera_hint=camera_hint,
            model="opencv_pinhole",
            model_explicit=True,
            values=[fx, fy, cx, cy, *d5],
            resolution=resolution,
        )
    # Không có nhãn mô hình rõ: không có méo -> pinhole; đúng 4 số méo khác 0 -> cần xác nhận.
    if not dist or all(abs(v) < 1e-12 for v in dist):
        return ParsedIntrinsics(
            camera_hint=camera_hint,
            model="opencv_pinhole",
            model_explicit=True,
            values=[fx, fy, cx, cy, 0.0, 0.0, 0.0, 0.0, 0.0],
            resolution=resolution,
        )
    if len(dist) == 4:
        return ParsedIntrinsics(
            camera_hint=camera_hint,
            model="opencv_pinhole",
            model_explicit=False,
            values=[fx, fy, cx, cy, dist[0], dist[1], dist[2], dist[3], 0.0],
            resolution=resolution,
        )
    d5 = (dist + [0.0] * 5)[:5]
    return ParsedIntrinsics(
        camera_hint=camera_hint,
        model="opencv_pinhole",
        model_explicit=True,
        values=[fx, fy, cx, cy, *d5],
        resolution=resolution,
    )


def _parse_extrinsics_dict(
    data: dict[str, object], camera_hint: Optional[str]
) -> Optional[ParsedExtrinsics]:
    """Đọc ma trận ngoại tại từ dict JSON/YAML, ghi nhận nhãn chiều và quy ước trục."""
    convention, conv_explicit = _detect_convention(data)
    lowered = {str(k).lower(): (k, v) for k, v in data.items()}
    for key in _CAM_TO_EGO_KEYS:
        if key in lowered:
            mat = _as_matrix4(lowered[key][1])
            if mat is not None:
                return ParsedExtrinsics(
                    camera_hint, mat, "cam_to_ego", True, convention, conv_explicit
                )
    for key in _EGO_TO_CAM_KEYS:
        if key in lowered:
            mat = _as_matrix4(lowered[key][1])
            if mat is not None:
                return ParsedExtrinsics(
                    camera_hint, mat, "ego_to_cam", True, convention, conv_explicit
                )
    for key in ("extrinsics", "extrinsic", "transform", "pose", "matrix"):
        if key in lowered:
            mat = _as_matrix4(lowered[key][1])
            if mat is not None:
                return ParsedExtrinsics(
                    camera_hint, mat, "cam_to_ego", False, convention, conv_explicit
                )
    mat = _as_matrix4(data)
    if mat is not None:
        return ParsedExtrinsics(camera_hint, mat, "cam_to_ego", False, convention, conv_explicit)
    return None


def parse_calib_file(
    path: Path,
) -> tuple[list[ParsedIntrinsics], list[ParsedExtrinsics]]:
    """Đọc một file calib (``.txt``, ``.json``, ``.yaml/.yml``) trả về intrinsics và extrinsics.

    Hàm không ném lỗi khi file không phải calib (trả về hai danh sách rỗng), để bước ``probe``
    phân loại an toàn mọi file trong thư mục người dùng.
    """
    suffix = path.suffix.lower()
    if suffix not in CALIB_SUFFIXES:
        return [], []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return [], []

    stem = path.stem
    lower_name = path.name.lower()
    if suffix in (".json", ".yaml", ".yml"):
        # OpenCV YAML bắt đầu bằng ``%YAML:1.0`` khiến PyYAML báo lỗi directive; bỏ dòng đó.
        cleaned = "\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith("%YAML")
        )
        try:
            payload = json.loads(text) if suffix == ".json" else yaml.safe_load(cleaned)
        except (ValueError, yaml.YAMLError):
            return [], []
        if not isinstance(payload, dict):
            return [], []

        intr_list: list[ParsedIntrinsics] = []
        ext_list: list[ParsedExtrinsics] = []

        # Thử đọc trực tiếp ở cấp gốc (file cho 1 camera).
        top_hint = str(payload.get("camera_name") or payload.get("camera_id") or stem)
        top_intr = _parse_intrinsics_dict(payload, top_hint)
        if top_intr is not None:
            intr_list.append(top_intr)
        top_ext = _parse_extrinsics_dict(payload, top_hint)
        if top_ext is not None:
            ext_list.append(top_ext)
        if intr_list or ext_list:
            return intr_list, ext_list

        # Thử dạng nhiều camera trong 1 file: {cam_name: {...}} hoặc {"cameras": {.../[...]}}
        container = payload.get("cameras") if "cameras" in payload else payload
        if isinstance(container, dict):
            for cam_name, entry in container.items():
                if not isinstance(entry, dict):
                    continue
                found_intr = _parse_intrinsics_dict(entry, str(cam_name))
                if found_intr is not None:
                    intr_list.append(found_intr)
                found_ext = _parse_extrinsics_dict(entry, str(cam_name))
                if found_ext is not None:
                    ext_list.append(found_ext)
        elif isinstance(container, list):
            for idx, entry in enumerate(container):
                if not isinstance(entry, dict):
                    continue
                hint = str(entry.get("camera_id") or entry.get("name") or f"cam_{idx}")
                found_intr = _parse_intrinsics_dict(entry, hint)
                if found_intr is not None:
                    intr_list.append(found_intr)
                found_ext = _parse_extrinsics_dict(entry, hint)
                if found_ext is not None:
                    ext_list.append(found_ext)
        return intr_list, ext_list

    # File .txt: thử dạng số phẳng trước (intrinsics 4/8/9 số, K 3×3, hoặc SE(3) 12/16 số)
    floats = _try_floats(text)
    if floats is not None:
        if len(floats) in (12, 16):
            mat = flat_to_matrix4(floats)
            if is_se3(mat):
                # Chấp nhận extrinsics khi độ dài vector tịnh tiến hợp lý (< 15 m, gắn trên xe)
                norm_t = math.sqrt(mat[0][3] ** 2 + mat[1][3] ** 2 + mat[2][3] ** 2)
                if norm_t < 15.0:
                    dir_explicit = any(
                        w in lower_name for w in ("cam_to_ego", "cam2ego", "ego_to_cam", "ego2cam")
                    )
                    direction = (
                        "ego_to_cam"
                        if ("ego_to_cam" in lower_name or "ego2cam" in lower_name)
                        else "cam_to_ego"
                    )
                    return [], [
                        ParsedExtrinsics(stem, mat, direction, dir_explicit, "opencv", False)
                    ]
        if len(floats) == 4 and floats[0] > 0 and floats[1] > 0:
            return [ParsedIntrinsics(stem, "ideal_pinhole", True, floats)], []
        if len(floats) == 8 and floats[0] > 0 and floats[1] > 0:
            return [ParsedIntrinsics(stem, "opencv_fisheye", True, floats)], []
        if len(floats) == 9:
            k_3x3 = _extract_3x3_k(floats)
            if k_3x3 is not None:
                fx, fy, cx, cy = k_3x3
                return [
                    ParsedIntrinsics(stem, "opencv_pinhole", True, [fx, fy, cx, cy, 0, 0, 0, 0, 0])
                ], []
            if floats[0] > 0 and floats[1] > 0:
                return [ParsedIntrinsics(stem, "opencv_pinhole", True, floats)], []
        return [], []

    # File .txt dạng khoá: giá trị (kiểu KITTI ``K_00: ...``, ``Tr_velo_to_cam: ...``)
    intr_list = []
    ext_list = []
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, raw_vals = line.split(":", 1)
        key = key.strip()
        vals = _try_floats(raw_vals)
        if not vals:
            continue
        low_key = key.lower()
        if len(vals) in (9, 12) and (low_key.startswith("k") or low_key.startswith("p_rect")):
            k_3x3 = _extract_3x3_k(vals)
            if k_3x3 is not None:
                fx, fy, cx, cy = k_3x3
                intr_list.append(
                    ParsedIntrinsics(key, "opencv_pinhole", True, [fx, fy, cx, cy, 0, 0, 0, 0, 0])
                )
        elif len(vals) in (12, 16):
            mat = flat_to_matrix4(vals)
            if is_se3(mat):
                direction = (
                    "ego_to_cam"
                    if ("ego_to_cam" in low_key or "velo_to_cam" in low_key)
                    else "cam_to_ego"
                )
                dir_explicit = any(
                    w in low_key for w in ("to_cam", "to_ego", "to_pose", "to_vehicle")
                )
                ext_list.append(
                    ParsedExtrinsics(key, mat, direction, dir_explicit, "opencv", False)
                )
    return intr_list, ext_list
