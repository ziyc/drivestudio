"""Tracker 3D tham lam cho nhãn tự động (không phải SimpleTrack upstream).

Mỗi khung: dự đoán vị trí mọi track đang sống bằng vận tốc không đổi, ghép tham lam các cặp
(track, box) **cùng lớp** theo khoảng cách tâm trên mặt đất (BEV) tăng dần nếu nhỏ hơn ngưỡng
của lớp; box không ghép được mở track mới; track quá ``max_age`` khung không có box thì đóng.
Track có ít hơn ``min_hits`` box bị bỏ (thường là phát hiện nhầm). Khoảng hụt ngắn (≤ ``max_age``)
được nội suy tuyến tính để vật liên tục khi train. Yaw được lật ``pi`` khi lệch quá 90° so với
khung trước (detector hay nhầm đầu/đuôi xe).

Ngưỡng ghép tham chiếu 10 Hz được nhân theo khoảng cách khung thực.

File này chứa ``TrackerConfig``, ``track_detections``.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional

from drive2sim.autolabel.detection import Detection, wrap_angle

DEFAULT_GATES = {
    "car": 3.0,
    "truck": 3.5,
    "bus": 3.5,
    "trailer": 3.5,
    "construction_vehicle": 3.0,
    "pedestrian": 1.2,
    "motorcycle": 2.5,
    "bicycle": 2.0,
    "barrier": 1.0,
    "traffic_cone": 1.0,
}
REFERENCE_INTERVAL_US = 100_000


@dataclass(frozen=True)
class TrackerConfig:
    """Tham số tracker.

    Attributes:
        gates: Ngưỡng ghép theo lớp (m, ở 10 Hz).
        min_hits: Số box tối thiểu của một track được giữ.
        max_age: Số khung tối đa một track sống khi không có box.
        velocity_smoothing: Trọng số vận tốc mới khi cập nhật (0–1).
    """

    gates: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_GATES))
    min_hits: int = 3
    max_age: int = 3
    velocity_smoothing: float = 0.5


@dataclass
class _Track:
    track_id: int
    class_name: str
    boxes: list[Detection]
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def last(self) -> Detection:
        return self.boxes[-1]

    def predict(self, frame: int) -> tuple[float, float, float]:
        dt = frame - self.last.frame
        c = self.last.center
        return (
            c[0] + self.velocity[0] * dt,
            c[1] + self.velocity[1] * dt,
            c[2] + self.velocity[2] * dt,
        )


def gate_scale(timestamps_us: Optional[Sequence[int]]) -> float:
    """Hệ số nhân ngưỡng theo khoảng cách khung trung vị so với 10 Hz (không nhỏ hơn 1)."""
    if not timestamps_us or len(timestamps_us) < 2:
        return 1.0
    gaps = sorted(b - a for a, b in zip(timestamps_us, timestamps_us[1:]))
    return max(1.0, gaps[len(gaps) // 2] / REFERENCE_INTERVAL_US)


def _aligned_yaw(previous: float, yaw: float) -> float:
    diff = wrap_angle(yaw - previous)
    if abs(diff) > math.pi / 2:
        yaw = wrap_angle(yaw + math.pi)
    return yaw


def _interpolate(a: Detection, b: Detection, frame: int, track_id: str) -> Detection:
    w = (frame - a.frame) / (b.frame - a.frame)
    center = tuple(a.center[i] + (b.center[i] - a.center[i]) * w for i in range(3))
    size = tuple(a.size[i] + (b.size[i] - a.size[i]) * w for i in range(3))
    yaw = wrap_angle(a.yaw + wrap_angle(b.yaw - a.yaw) * w)
    return Detection(
        frame,
        a.class_name,
        min(a.score, b.score),
        center,  # type: ignore[arg-type]
        size,  # type: ignore[arg-type]
        yaw,
        track_id,
    )


def track_detections(
    detections: Sequence[Detection],
    config: Optional[TrackerConfig] = None,
    timestamps_us: Optional[Sequence[int]] = None,
) -> tuple[list[Detection], dict[str, object]]:
    """Nối box từng khung thành track, trả box đã gắn ``track_id`` (``trk_<số>``).

    Args:
        detections: Box của mọi khung (lớp chuẩn, world).
        config: Tham số; mặc định ``TrackerConfig()``.
        timestamps_us: Mốc thời gian các khung để chỉnh ngưỡng theo tần số.

    Returns:
        ``(boxes, stats)``: box đã gắn ID (cả box nội suy), sắp theo khung; ``stats`` có số track
        giữ/bỏ và số box nội suy.
    """
    cfg = config or TrackerConfig()
    scale = gate_scale(timestamps_us)
    by_frame: dict[int, list[Detection]] = {}
    for det in detections:
        by_frame.setdefault(det.frame, []).append(det)

    active: list[_Track] = []
    finished: list[_Track] = []
    next_id = 0
    for frame in sorted(by_frame):
        still: list[_Track] = []
        for trk in active:
            (still if frame - trk.last.frame <= cfg.max_age + 1 else finished).append(trk)
        active = still
        dets = sorted(by_frame[frame], key=lambda d: -d.score)
        pairs: list[tuple[float, int, int]] = []
        for ti, trk in enumerate(active):
            pred = trk.predict(frame)
            gap = frame - trk.last.frame
            for di, det in enumerate(dets):
                if det.class_name != trk.class_name:
                    continue
                gate = cfg.gates.get(det.class_name, 2.0) * scale * max(1, gap) ** 0.5
                dist = math.hypot(det.center[0] - pred[0], det.center[1] - pred[1])
                if dist <= gate:
                    pairs.append((dist, ti, di))
        pairs.sort()
        used_t: set[int] = set()
        used_d: set[int] = set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            trk, det = active[ti], dets[di]
            gap = frame - trk.last.frame
            measured = tuple((det.center[i] - trk.last.center[i]) / gap for i in range(3))
            a = cfg.velocity_smoothing if len(trk.boxes) > 1 else 1.0
            trk.velocity = tuple(  # type: ignore[assignment]
                a * measured[i] + (1 - a) * trk.velocity[i] for i in range(3)
            )
            yaw = _aligned_yaw(trk.last.yaw, det.yaw)
            trk.boxes.append(
                Detection(det.frame, det.class_name, det.score, det.center, det.size, yaw)
            )
        for di, det in enumerate(dets):
            if di not in used_d:
                active.append(_Track(next_id, det.class_name, [det]))
                next_id += 1
    finished.extend(active)

    result: list[Detection] = []
    kept = dropped = interpolated = 0
    for trk in sorted(finished, key=lambda t: t.track_id):
        if len(trk.boxes) < cfg.min_hits:
            dropped += 1
            continue
        kept += 1
        name = f"trk_{trk.track_id:04d}"
        for a, b in zip(trk.boxes, trk.boxes[1:]):
            result.append(a.with_track(name))
            for f in range(a.frame + 1, b.frame):
                result.append(_interpolate(a, b, f, name))
                interpolated += 1
        result.append(trk.boxes[-1].with_track(name))
    result.sort(key=lambda d: (d.frame, d.track_id or ""))
    stats = {
        "tracks_kept": kept,
        "tracks_dropped_short": dropped,
        "boxes_interpolated": interpolated,
        "gate_scale": scale,
    }
    return result, stats
