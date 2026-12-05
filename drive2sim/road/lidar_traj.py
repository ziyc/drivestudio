"""Backend ``lidar_traj`` của ``prep.road``: làn từ quỹ đạo xe, mặt đường từ đất LiDAR (numpy).

File này chứa:
- ``LidarTrajParams``: tham số của backend.
- ``ground_points``: tách điểm đất của một khung LiDAR (``z_ground`` + khớp mặt phẳng cục bộ).
- ``reference_stations``: trạm cách đều dọc quỹ đạo xe mình (vị trí, hướng, ``s``).
- ``project``: chiếu điểm world về toạ độ ``(trạm, s, d)`` của đường tham chiếu.
- ``surface_profile``: cao độ và mép trái, phải của mặt đường tại mỗi trạm (dừng ở bó vỉa).
- ``vehicle_tracks``: track xe từ ``instances/`` (điểm tâm box theo khung, đang chạy hay đứng).
- ``lane_layout``: gom độ lệch ngang của quỹ đạo thành làn, ước lượng bề rộng, xếp làn thuận,
  ngược chiều theo luật đi bên phải hoặc trái.
- ``build_road``: chạy hết các bước, trả ``RoadFile`` (chưa kiểm xodr).

Toạ độ ở hệ ``world`` của cảnh. Đọc cảm biến qua ``CanonicalSensorReader`` (đường dẫn, pose,
bố cục cột, ``estimate_ground_z``); điểm đọc bằng ``numpy.fromfile`` cho nhanh. Chạy được khi chỉ
có quỹ đạo xe (không LiDAR, không track): khi đó mặt đường để trống và làn ngược chiều là giả định.
Xem docs/drive2sim/PHASE3_PLAN.md mục 2.
"""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from drive2sim.core.schema import (
    SCHEMA_VERSIONS,
    Manifest,
    RoadFile,
    RoadLane,
    RoadProvenance,
    RoadQuality,
    RoadStation,
)
from drive2sim.core.sensors import CanonicalSensorReader

ProgressFn = Callable[[float, str], None]

# Chuỗi con (chữ thường) trong ``class_name`` của xe chạy trên làn xe; người, xe đạp bị bỏ.
VEHICLE_WORDS = ("car", "truck", "bus", "van", "vehicle", "trailer", "tram", "motorcycle")
EXCLUDE_WORDS = ("pedestrian", "person", "bicycle", "cyclist", "rider")
MOVING_M = 1.0  # tâm box dời ít hơn chừng này trên cả track: đứng yên (như carla_scene)


class LidarTrajParams(BaseModel):
    """Tham số của backend ``lidar_traj``.

    Attributes:
        step: Khoảng cách giữa hai trạm của đường tham chiếu (m).
        frame_stride: Dùng một khung LiDAR mỗi ``frame_stride`` khung.
        max_range: Bán kính ngang lớn nhất khi lấy điểm đất (m).
        ground_tolerance: Điểm cách mặt phẳng đất dưới mức này là đất (m).
        curb_height: Mặt đường dừng khi cao độ lệch quá mức này so với tâm đường (m).
        corridor: Nửa bề rộng hành lang xét mặt đường và track (m).
        default_lane_width: Bề rộng làn khi không đo được từ dữ liệu (m).
        driving_side: Luật đi bên phải (``right``) hay trái (``left``).
        assume_opposite_lane: Thêm một làn ngược chiều giả định khi không thấy xe ngược chiều.
    """

    model_config = ConfigDict(extra="forbid")
    step: float = Field(default=2.0, gt=0.2, le=10.0)
    frame_stride: int = Field(default=1, ge=1)
    max_range: float = Field(default=30.0, gt=3.0)
    ground_tolerance: float = Field(default=0.15, gt=0.0)
    curb_height: float = Field(default=0.08, gt=0.0)
    corridor: float = Field(default=15.0, gt=2.0)
    default_lane_width: float = Field(default=3.5, ge=2.0, le=5.0)
    driving_side: Literal["right", "left"] = "right"
    assume_opposite_lane: bool = False


def ground_points(
    points: np.ndarray, z_ground: float, max_range: float, tolerance: float
) -> np.ndarray:
    """Điểm đất của một khung (hệ cảm biến).

    Lấy điểm trong vòng 2 m – ``max_range`` có ``|z - z_ground| < 0.3``, khớp mặt phẳng
    ``z = a x + b y + c`` bằng bình phương tối thiểu (hai vòng bỏ điểm lệch), rồi giữ mọi điểm
    trong vòng đó cách mặt phẳng dưới ``tolerance``.

    Args:
        points: Điểm ``[N, 3]``.
        z_ground: Cao độ đất ước lượng (``estimate_ground_z``).
        max_range: Bán kính ngang lớn nhất (m).
        tolerance: Ngưỡng cách mặt phẳng (m).

    Returns:
        Điểm đất ``[M, 3]`` (có thể rỗng).
    """
    r = np.hypot(points[:, 0], points[:, 1])
    ring = points[(r >= 2.0) & (r <= max_range)]
    cand = ring[np.abs(ring[:, 2] - z_ground) < 0.3]
    if len(cand) < 50:
        return np.zeros((0, 3))
    keep = cand
    coef = np.array([0.0, 0.0, z_ground])
    for _ in range(2):
        a = np.column_stack([keep[:, 0], keep[:, 1], np.ones(len(keep))])
        coef, *_ = np.linalg.lstsq(a, keep[:, 2], rcond=None)
        resid = np.abs(cand @ np.array([coef[0], coef[1], 0.0]) + coef[2] - cand[:, 2])
        keep = cand[resid < max(tolerance, 0.1)]
        if len(keep) < 50:
            return np.zeros((0, 3))
    resid = np.abs(ring[:, 0] * coef[0] + ring[:, 1] * coef[1] + coef[2] - ring[:, 2])
    return ring[resid < tolerance]


def resample(points: np.ndarray, step: float) -> np.ndarray:
    """Điểm cách đều ``step`` dọc quỹ đạo, bỏ chỗ đứng yên, làm mượt trượt 5 điểm.

    Raises:
        ValueError: Quỹ đạo ngắn hơn ``step``.
    """
    seg = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-3])
    points = points[keep]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))])
    if len(points) < 2 or s[-1] < step:
        raise ValueError("quỹ đạo xe quá ngắn để dựng đường")
    targets = np.arange(0.0, s[-1], step)
    if s[-1] - targets[-1] > 0.25 * step:
        targets = np.append(targets, s[-1])
    out = np.stack([np.interp(targets, s, points[:, k]) for k in range(3)], 1)
    if len(out) >= 5:
        kernel = np.ones(5) / 5
        for k in range(3):
            smooth = np.convolve(np.pad(out[:, k], 2, mode="edge"), kernel, mode="valid")
            out[2:-2, k] = smooth[2:-2]
    return out


@dataclass
class Stations:
    """Trạm của đường tham chiếu.

    Attributes:
        xyz: Vị trí ``[K, 3]`` (z là cao độ quỹ đạo xe, chưa phải mặt đường).
        heading: Hướng ``[K]`` (rad).
        s: Khoảng cách dọc ``[K]`` (m).
    """

    xyz: np.ndarray
    heading: np.ndarray
    s: np.ndarray

    @property
    def tangent(self) -> np.ndarray:
        """Trả vectơ tiếp tuyến đơn vị tại mỗi trạm."""
        return np.column_stack([np.cos(self.heading), np.sin(self.heading)])

    @property
    def normal(self) -> np.ndarray:
        """Pháp tuyến hướng sang trái."""
        return np.column_stack([-np.sin(self.heading), np.cos(self.heading)])


def reference_stations(path_xyz: np.ndarray, step: float) -> Stations:
    """Trạm cách đều ``step`` dọc quỹ đạo ``path_xyz`` ``[F, 3]``."""
    pts = resample(path_xyz, step)
    d = np.gradient(pts[:, :2], axis=0)
    heading = np.arctan2(d[:, 1], d[:, 0])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))])
    return Stations(pts, heading, s)


def project(stations: Stations, xy: np.ndarray, chunk: int = 50000) -> tuple[np.ndarray, ...]:
    """Chiếu điểm ``[N, 2]`` về đường tham chiếu.

    Returns:
        ``(idx, s, d, inside)``: trạm gần nhất, toạ độ dọc, độ lệch ngang (dương sang trái), và
        cờ điểm nằm trong khoảng ``s`` của đường (không vượt quá hai đầu).
    """
    n = len(xy)
    idx = np.zeros(n, dtype=np.int64)
    for start in range(0, n, chunk):
        part = xy[start : start + chunk]
        dist = ((part[:, None, :] - stations.xyz[None, :, :2]) ** 2).sum(-1)
        idx[start : start + chunk] = dist.argmin(1)
    rel = xy - stations.xyz[idx, :2]
    along = (rel * stations.tangent[idx]).sum(1)
    d = (rel * stations.normal[idx]).sum(1)
    s = stations.s[idx] + along
    step = float(np.median(np.diff(stations.s))) if len(stations.s) > 1 else 1.0
    inside = (s >= -0.5 * step) & (s <= stations.s[-1] + 0.5 * step) & (np.abs(along) <= step)
    return idx, s, d, inside


def surface_profile(
    stations: Stations,
    ground_world: np.ndarray,
    corridor: float,
    curb_height: float,
    bin_m: float = 0.5,
    min_count: int = 3,
) -> tuple[np.ndarray, list[Optional[float]], list[Optional[float]], np.ndarray]:
    """Cao độ và mép mặt đường tại mỗi trạm từ điểm đất world ``[N, 3]``.

    Cao độ trạm là trung vị z của điểm đất cách đường tham chiếu dưới 2 m (thiếu thì nội suy từ
    trạm lân cận, không trạm nào có thì giữ z quỹ đạo). Mép: quét các ô ``bin_m`` từ d = 0 ra
    mỗi phía; ô tốt khi có ít nhất ``min_count`` điểm và trung vị z lệch cao độ trạm dưới
    ``curb_height``; dừng khi gặp hai ô không tốt liên tiếp. Ô sát d = 0 có thể trống (xe che).

    Returns:
        ``(z, left, right, counts)``: cao độ ``[K]``, mép trái, phải (m, ``None`` nếu không có
        ô tốt), số điểm đất mỗi trạm ``[K]``.
    """
    k = len(stations.s)
    z = stations.xyz[:, 2].copy()
    counts = np.zeros(k, dtype=np.int64)
    left: list[Optional[float]] = [None] * k
    right: list[Optional[float]] = [None] * k
    if len(ground_world) == 0:
        return z, left, right, counts
    idx, _, d, inside = project(stations, ground_world[:, :2])
    sel = inside & (np.abs(d) <= corridor)
    idx, d, gz = idx[sel], d[sel], ground_world[sel, 2]
    counts = np.bincount(idx, minlength=k)
    centre = np.full(k, np.nan)
    order = np.argsort(idx, kind="stable")
    idx, d, gz = idx[order], d[order], gz[order]
    bounds = np.searchsorted(idx, np.arange(k + 1))
    for i in range(k):
        di, zi = d[bounds[i] : bounds[i + 1]], gz[bounds[i] : bounds[i + 1]]
        near = np.abs(di) < 2.0
        if near.sum() >= min_count:
            centre[i] = float(np.median(zi[near]))
    good = ~np.isnan(centre)
    if good.any():
        z = np.interp(np.arange(k), np.flatnonzero(good), centre[good])
        if k >= 5:
            padded = np.pad(z, 2, mode="edge")
            z = np.array([np.median(padded[i : i + 5]) for i in range(k)])
    nbins = int(math.ceil(corridor / bin_m))
    for i in range(k):
        di, zi = d[bounds[i] : bounds[i + 1]], gz[bounds[i] : bounds[i + 1]]
        for sign, out in ((1.0, left), (-1.0, right)):
            side = di * sign
            mask = side >= 0
            b = np.floor(side[mask] / bin_m).astype(np.int64)
            zs = zi[mask]
            edge: Optional[float] = None
            bad = 0
            for j in range(nbins):
                in_bin = zs[b == j]
                ok = (
                    len(in_bin) >= min_count and abs(float(np.median(in_bin)) - z[i]) < curb_height
                )
                if ok:
                    edge, bad = (j + 1) * bin_m, 0
                elif j >= 2:  # hai ô đầu có thể bị thân xe che
                    bad += 1
                    if bad >= 2:
                        break
            out[i] = edge
    return z, left, right, counts


@dataclass
class VehicleTrack:
    """Một track xe từ ``instances/``.

    Attributes:
        track_id: Id vật.
        class_name: Lớp gốc.
        frames: Chỉ số khung có box.
        xyz: Tâm box ``[n, 3]`` hệ world.
        moving: Tâm dời ít nhất ``MOVING_M`` trên cả track.
    """

    track_id: str
    class_name: str
    frames: list[int]
    xyz: np.ndarray
    moving: bool


def vehicle_tracks(instances_dir: Optional[Path]) -> list[VehicleTrack]:
    """Track xe (bỏ người, xe đạp) từ ``instances_info.json``; thư mục thiếu thì rỗng."""
    if instances_dir is None:
        return []
    path = Path(instances_dir) / "instances_info.json"
    if not path.is_file():
        return []
    info = json.loads(path.read_text(encoding="utf-8"))
    tracks: list[VehicleTrack] = []
    for key, value in info.items():
        name = str(value.get("class_name", ""))
        low = name.lower()
        if any(w in low for w in EXCLUDE_WORDS) or not any(w in low for w in VEHICLE_WORDS):
            continue
        ann = value.get("frame_annotations", {})
        frames = [int(f) for f in ann.get("frame_idx", [])]
        poses = ann.get("obj_to_world", [])
        if not frames or len(poses) != len(frames):
            continue
        xyz = np.array([[p[0][3], p[1][3], p[2][3]] for p in poses], dtype=np.float64)
        order = np.argsort(frames)
        xyz, frames = xyz[order], [frames[i] for i in order]
        moving = bool(np.linalg.norm(xyz - xyz[0], axis=1).max() >= MOVING_M)
        tracks.append(VehicleTrack(str(key), name, frames, xyz, moving))
    return tracks


@dataclass
class LaneSample:
    """Điểm quỹ đạo đã chiếu: độ lệch ngang và chiều so với đường tham chiếu."""

    d: np.ndarray
    forward: np.ndarray  # bool
    s: np.ndarray = field(default_factory=lambda: np.zeros(0))


def track_samples(stations: Stations, tracks: list[VehicleTrack], corridor: float) -> LaneSample:
    """Điểm của track xe đang chạy nằm trong đoạn đường, kèm chiều chạy.

    Chiều lấy từ hướng dời giữa hai box liền kề so với hướng đường tại trạm gần nhất; điểm có
    hướng lệch quá 60 độ (xe cắt ngang) bị bỏ.
    """
    ds, fw, ss = [], [], []
    for track in tracks:
        if not track.moving or len(track.xyz) < 2:
            continue
        motion = np.gradient(track.xyz[:, :2], axis=0)
        speed = np.linalg.norm(motion, axis=1)
        idx, s, d, inside = project(stations, track.xyz[:, :2])
        cosang = (motion * stations.tangent[idx]).sum(1) / np.maximum(speed, 1e-9)
        ok = inside & (np.abs(d) <= corridor) & (speed > 0.05) & (np.abs(cosang) >= 0.5)
        ds.append(d[ok])
        fw.append(cosang[ok] > 0)
        ss.append(s[ok])
    if not ds:
        return LaneSample(np.zeros(0), np.zeros(0, dtype=bool))
    return LaneSample(np.concatenate(ds), np.concatenate(fw), np.concatenate(ss))


@dataclass
class Layout:
    """Xếp làn tìm được.

    Attributes:
        width: Bề rộng làn (m).
        width_source: ``data`` hoặc ``default``.
        lane_offset: Vị trí đường tim so với đường tham chiếu (m, dương sang trái).
        lanes: ``(id, offset tâm, direction, source, support)`` của các làn xe chạy.
        rejected: Số cụm bị bỏ vì ngược luật đi (ví dụ xe ngược chiều ở phía làn thuận).
    """

    width: float
    width_source: str
    lane_offset: float
    lanes: list[tuple[int, float, str, str, int]]
    rejected: int = 0


def _clusters(values: np.ndarray, gap: float, min_support: int) -> list[tuple[float, int]]:
    """Gom giá trị 1D đã sắp: tách ở khoảng hở lớn hơn ``gap``; trả ``(trung vị, số điểm)``."""
    if len(values) == 0:
        return []
    v = np.sort(values)
    cuts = np.flatnonzero(np.diff(v) > gap) + 1
    out = []
    for part in np.split(v, cuts):
        if len(part) >= min_support:
            out.append((float(np.median(part)), len(part)))
    return out


def lane_layout(
    samples: LaneSample,
    ego_points: int,
    default_width: float,
    driving_side: str = "right",
    assume_opposite: bool = False,
    min_support: int = 3,
) -> Layout:
    """Xếp làn từ độ lệch ngang của quỹ đạo (xe mình ở d = 0, cùng chiều).

    Gom cụm theo d cho từng chiều; bề rộng làn là trung vị khoảng cách giữa hai cụm kề nhau
    (mọi chiều) nằm trong 2,7–4,3 m, không có thì ``default_width``. Mỗi cụm vào ô
    ``k = round(d / w)``. Đi bên phải: các ô thuận chiều nằm bên phải đường tim, ngược chiều bên
    trái (đi bên trái thì đảo). Cụm ngược chiều nằm phía làn thuận bị bỏ. Ô trống xen giữa được
    lấp và đánh dấu ``assumed``.

    Args:
        samples: Điểm track đã chiếu.
        ego_points: Số điểm quỹ đạo xe mình (độ tin của làn xe mình).
        default_width: Bề rộng mặc định (m).
        driving_side: ``right`` hoặc ``left``.
        assume_opposite: Thêm một làn ngược chiều giả định nếu không thấy.
        min_support: Số điểm tối thiểu của một cụm.

    Returns:
        ``Layout``.
    """
    fwd = _clusters(samples.d[samples.forward], 1.2, min_support)
    bwd = _clusters(samples.d[~samples.forward], 1.2, min_support)
    # cụm thuận chiều sát xe mình là làn xe mình
    fwd = [c for c in fwd if abs(c[0]) > 1.2] + [(0.0, ego_points)]
    centres = sorted([c[0] for c in fwd] + [c[0] for c in bwd])
    gaps = [b - a for a, b in zip(centres, centres[1:]) if 2.7 <= b - a <= 4.3]
    width = float(np.median(gaps)) if gaps else default_width
    source = "data" if gaps else "default"
    sign = 1 if driving_side == "right" else -1  # chiều trục "về phía làn ngược"
    slots: dict[int, tuple[str, int]] = {}
    for centre, support, direction in [(c, n, "forward") for c, n in fwd] + [
        (c, n, "backward") for c, n in bwd
    ]:
        k = int(round(centre / width)) * sign
        if k == 0 and direction == "backward":
            continue  # Track nhiễu ngược chiều không được xoá bằng chứng quỹ đạo ego.
        if k in slots and slots[k][1] >= support:
            continue
        slots[k] = (direction, support)
    forward_k = [k for k, (dr, _) in slots.items() if dr == "forward"]
    max_f, min_f = max(forward_k), min(forward_k)
    backward_k = sorted(k for k, (dr, _) in slots.items() if dr == "backward" and k > max_f)
    rejected = sum(1 for k, (dr, _) in slots.items() if dr == "backward" and k <= max_f)
    lanes: list[tuple[int, float, str, str, int]] = []
    # làn thuận: id -1 sát đường tim (ô max_f) tới -(max_f - min_f + 1)
    for n, k in enumerate(range(max_f, min_f - 1, -1), start=1):
        obs = slots.get(k)
        observed = obs is not None and obs[0] == "forward"
        lanes.append(
            (
                -n,
                k * width * sign,
                "forward",
                "observed" if observed else "assumed",
                obs[1] if observed else 0,
            )
        )
    top = backward_k[-1] if backward_k else (max_f + 1 if assume_opposite else max_f)
    for n, k in enumerate(range(max_f + 1, top + 1), start=1):
        obs = slots.get(k)
        observed = obs is not None and obs[0] == "backward"
        lanes.append(
            (
                n,
                k * width * sign,
                "backward",
                "observed" if observed else "assumed",
                obs[1] if observed else 0,
            )
        )
    lane_offset = (max_f + 0.5) * width * sign
    if driving_side == "left":
        # đi bên trái: làn thuận chiều đường tham chiếu nằm bên trái đường tim (id dương)
        lanes = [(-lid, off, dr, src, sup) for lid, off, dr, src, sup in lanes]
    return Layout(width, source, lane_offset, lanes, rejected)


def _ego_path(reader: CanonicalSensorReader) -> np.ndarray:
    """Vị trí xe mình ``[F, 3]`` từ pose LiDAR/ego, không có thì từ camera đầu tiên."""
    frames = range(reader.frame_count())
    if reader.lidar_pose_source() != "none":
        return np.array([np.asarray(reader.read_lidar_pose(f))[:3, 3] for f in frames])
    camera = reader.manifest.cameras[0].camera_id
    return np.array([np.asarray(reader.read_camera(f, camera).T_cam_world)[:3, 3] for f in frames])


def build_road(
    scene_id: str,
    scene_dir: Path,
    manifest: Manifest,
    instances_dir: Optional[Path],
    instances_source: str,
    params: LidarTrajParams,
    version: str,
    progress: Optional[ProgressFn] = None,
    depth_dir: Optional[Path] = None,
) -> RoadFile:
    """Dựng lớp đường của một cảnh.

    Args:
        scene_id: Định danh cảnh.
        scene_dir: Thư mục cảnh.
        manifest: Manifest của cảnh.
        instances_dir: Thư mục chứa ``instances_info.json`` (``None``: không có track).
        instances_source: ``artifact``, ``scene`` hoặc ``none`` (ghi vào provenance).
        params: Tham số.
        version: Phiên bản stage.
        progress: Hàm báo tiến độ ``(phần, thông điệp)``.
        depth_dir: Artifact depth metric hệ canonical_world khi cảnh không có LiDAR.

    Returns:
        ``RoadFile`` chưa có ``validation``.
    """
    report = progress or (lambda f, m: None)
    reader = CanonicalSensorReader(scene_dir, manifest)
    path = _ego_path(reader)
    ground_parts: list[np.ndarray] = []
    ego_ground_z = path[:, 2].copy()
    columns = 0
    frames_used = 0
    has_lidar = manifest.available.lidar and reader.lidar_path(0) is not None
    total = reader.frame_count()
    if has_lidar:
        for f in range(0, total, params.frame_stride):
            lidar = reader.lidar_path(f)
            if lidar is None:
                continue
            frame = reader.read_lidar(f)
            pts = np.asarray(frame.points_xyz, dtype=np.float64).reshape(-1, 3)
            columns = columns or frame.columns_detected
            zg = frame.z_ground
            ground = ground_points(pts, zg, params.max_range, params.ground_tolerance)
            pose = np.asarray(frame.T_sensor_world, dtype=np.float64)
            ego_ground_z[f] = (pose @ np.array([0.0, 0.0, zg, 1.0]))[2]
            if len(ground):
                if len(ground) > 30000:
                    ground = ground[:: len(ground) // 30000 + 1]
                ground_parts.append(ground @ pose[:3, :3].T + pose[:3, 3])
            frames_used += 1
            report(0.7 * (f + 1) / total, f"tách mặt đất khung {f + 1}/{total}")
    if not has_lidar and depth_dir is not None:
        metadata = json.loads((depth_dir / "depth_index.json").read_text(encoding="utf-8"))
        if metadata.get("backend") == "fake":
            raise ValueError("fake depth cannot support a road surface")
        if metadata.get("coordinate_system") != "canonical_world":
            raise ValueError("road depth must use canonical_world coordinates")
        if metadata.get("depth_convention") != "optical_z_m":
            raise ValueError("road depth must be metric optical_z_m")
        with np.load(depth_dir / "points_init.npz", allow_pickle=False) as archive:
            points = np.asarray(archive["points"], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("depth points must be finite Nx3")
        # Điểm sâu có cả vật đứng: chỉ giữ dải thấp cục bộ làm ứng viên đất.
        preliminary = reference_stations(path, params.step)
        indices, _, lateral, inside = project(preliminary, points[:, :2])
        valid = inside & (np.abs(lateral) < params.corridor)
        points, indices = points[valid], indices[valid]
        ground_parts = []
        for index in range(len(preliminary.s)):
            local = points[indices == index]
            if len(local) < 20:
                continue
            floor = float(np.quantile(local[:, 2], 0.15))
            ground_parts.append(local[np.abs(local[:, 2] - floor) < params.ground_tolerance])
    path_ground = path.copy()
    path_ground[:, 2] = ego_ground_z
    stations = reference_stations(path_ground, params.step)
    ground_world = np.concatenate(ground_parts) if ground_parts else np.zeros((0, 3))
    report(0.75, "dựng mặt đường")
    z, left, right, counts = surface_profile(
        stations, ground_world, params.corridor, params.curb_height
    )
    stations.xyz[:, 2] = z

    report(0.85, "tìm làn từ quỹ đạo")
    tracks = vehicle_tracks(instances_dir)
    moving = [t for t in tracks if t.moving]
    samples = track_samples(stations, tracks, params.corridor)
    layout = lane_layout(
        samples,
        len(path),
        params.default_lane_width,
        params.driving_side,
        params.assume_opposite_lane,
    )

    w = layout.width
    driving_offsets = [off for _, off, _, _, _ in layout.lanes]
    lanes: list[RoadLane] = []
    normal = stations.normal

    def centreline(offset: float) -> list[tuple[float, float, float]]:
        xy = stations.xyz[:, :2] + normal * offset
        return [(float(a), float(b), float(c)) for (a, b), c in zip(xy, stations.xyz[:, 2])]

    for lid, off, direction, src, support in layout.lanes:
        lanes.append(
            RoadLane(
                id=lid,
                kind="driving",
                direction=direction,
                offset=round(off, 4),
                width=round(w, 4),
                source=src,
                support=support,
                centerline=centreline(off),
            )
        )
    lefts = [v for v in left if v is not None]
    rights = [v for v in right if v is not None]
    lane_left = max(driving_offsets) + w / 2
    lane_right = min(driving_offsets) - w / 2
    for edges, sign in ((lefts, 1.0), (rights, -1.0)):
        if not edges:
            continue
        edge = float(np.median(edges))
        width = edge - (lane_left if sign > 0 else -lane_right)
        width = min(width, 3.0)
        if width < 0.3:
            continue
        side = [lane for lane in lanes if lane.id * sign > 0]
        lid = int(sign) * (max((abs(la.id) for la in side), default=0) + 1)
        off = (lane_left + width / 2) if sign > 0 else (lane_right - width / 2)
        dr = side[-1].direction if side else ("backward" if sign > 0 else "forward")
        lanes.append(
            RoadLane(
                id=lid,
                kind="shoulder",
                direction=dr,
                offset=round(off, 4),
                width=round(width, 4),
                source="surface",
                centerline=centreline(off),
            )
        )
    lanes.sort(key=lambda la: -la.id)

    # chất lượng
    ref = [
        RoadStation(
            s=round(float(stations.s[i]), 4), x=float(stations.xyz[i, 0]),
            y=float(stations.xyz[i, 1]), z=float(stations.xyz[i, 2]),
            heading=float(stations.heading[i]),
            left=left[i], right=right[i], ground_points=int(counts[i]),
        )
        for i in range(len(stations.s))
    ]  # fmt: skip
    ego_idx, _, _, _ = project(stations, path[:, :2])
    both = [left[i] is not None and right[i] is not None for i in range(len(ref))]
    ego_in = [
        left[i] is not None and right[i] is not None and left[i] >= 0.5 and right[i] >= 0.5
        for i in ego_idx
    ]
    quality = RoadQuality(
        length_m=round(float(stations.s[-1]), 2),
        driving_lanes=len(layout.lanes),
        forward_lanes=sum(1 for la in layout.lanes if la[2] == "forward"),
        backward_lanes=sum(1 for la in layout.lanes if la[2] == "backward"),
        lane_width_m=round(w, 3),
        lane_width_source=layout.width_source,  # type: ignore[arg-type]
        ego_in_surface=round(sum(ego_in) / len(ego_in), 4) if has_lidar else None,
        surface_coverage=round(sum(both) / len(both), 4) if has_lidar else None,
        track_points=int(len(samples.d)),
        surface_width_m=(
            round(float(np.median([a + b for a, b in zip(left, right) if a and b])), 2)
            if any(a and b for a, b in zip(left, right))
            else None
        ),
    )
    if len(samples.d):
        in_any = np.zeros(len(samples.d), dtype=bool)
        in_same = np.zeros(len(samples.d), dtype=bool)
        for lane in lanes:
            if lane.kind != "driving":
                continue
            hit = np.abs(samples.d - lane.offset) <= lane.width / 2
            in_any |= hit
            in_same |= hit & (samples.forward == (lane.direction == "forward"))
        quality.track_in_lane = round(float(in_any.mean()), 4)
        quality.track_in_same_direction_lane = round(float(in_same.mean()), 4)
    provenance = RoadProvenance(
        backend="lidar_traj",
        geometry_source="lidar" if has_lidar else ("depth" if depth_dir else "trajectory"),
        version=version,
        params=params.model_dump(mode="json"),
        frames_used=frames_used,
        pose_source=reader.lidar_pose_source(),
        lidar_columns=columns,
        instances_source=instances_source if tracks else "none",  # type: ignore[arg-type]
        tracks_used=len(moving),
    )
    report(0.95, "ghi đường")
    return RoadFile(
        schema_version=SCHEMA_VERSIONS["road"],
        scene_id=scene_id,
        driving_side=params.driving_side,
        reference_line=ref,
        lane_offset=round(layout.lane_offset, 4),
        lanes=lanes,
        provenance=provenance,
        quality=quality,
    )
