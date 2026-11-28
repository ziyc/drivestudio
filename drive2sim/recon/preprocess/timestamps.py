"""Hàm thuần trích mốc thời gian khung (micro giây) cho 6 converter gốc của DriveStudio.

Tách riêng khỏi các script ``<dataset>/process.py`` để kiểm thử được mà không cần cài SDK của
từng dataset (``nuscenes-devkit``, ``waymo-open-dataset``, ``av2``, ``pandaset``, ``nuplan``,
``pykitti``). Mỗi script ``process.py`` re-export hàm ``frame_timestamps_us`` tương ứng và gọi
``write_timestamps`` khi ``"timestamps"`` có trong ``process_keys`` (CONTRACTS mục 2.1).
"""

# drive2sim: hỗ trợ ghi timestamps.txt (micro giây) cho 6 converter DriveStudio.

from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)


def write_timestamps(path: Union[str, Path], timestamps_us: Sequence[int]) -> None:
    """Ghi danh sách mốc thời gian (micro giây) ra ``timestamps.txt``, mỗi dòng một số nguyên."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(f"{int(ts)}\n" for ts in timestamps_us), encoding="utf-8")


def nuscenes_frame_timestamps_us(
    keyframe_timestamps: Sequence[int], interpolate_n: int = 0
) -> list[int]:
    """Mốc thời gian khung (µs) của nuScenes, hỗ trợ cả chế độ 2 Hz lẫn nội suy N khung."""
    keyframes = [int(t) for t in keyframe_timestamps]
    if not keyframes or interpolate_n <= 0:
        return keyframes
    result: list[int] = []
    for i in range(len(keyframes) - 1):
        start_time = keyframes[i]
        end_time = keyframes[i + 1]
        step = (end_time - start_time) / (interpolate_n + 1)
        result.append(start_time)
        for j in range(1, interpolate_n + 1):
            result.append(int(start_time + j * step))
    result.append(keyframes[-1])
    return result


def waymo_frame_timestamps_us(
    frames: Iterable[object], selected_locations: Optional[Sequence[str]] = None
) -> list[int]:
    """Mốc thời gian khung (µs) của Waymo từ ``frame.timestamp_micros`` theo đúng bộ lọc vị trí."""
    result: list[int] = []
    for frame in frames:
        if (
            selected_locations is not None
            and frame.context.stats.location not in selected_locations
        ):
            continue
        result.append(int(frame.timestamp_micros))
    return result


def argoverse_frame_timestamps_us(data_items: Iterable[object]) -> list[int]:
    """Mốc thời gian khung (µs) của Argoverse 2 từ ``datum.sweep.timestamp_ns`` (làm tròn)."""
    return [round(int(datum.sweep.timestamp_ns) / 1000) for datum in data_items]


def pandaset_frame_timestamps_us(scene_data: object) -> list[int]:
    """Mốc thời gian khung (µs) của PandaSet từ mốc LiDAR (giây → làm tròn sang µs)."""
    lidar = getattr(scene_data, "lidar", None)
    raw = getattr(lidar, "timestamps", None)
    if raw is None:
        raw = scene_data.timestamps
    return [round(float(seconds) * 1_000_000) for seconds in raw]


def nuplan_frame_timestamps_us(
    lidar_pcs: Sequence[object], lidar_idxs: Sequence[int], max_frame_limit: int
) -> list[int]:
    """Mốc thời gian khung (µs) của nuPlan từ ``lidar_pc.timestamp`` theo đúng ``lidar_idxs``."""
    result: list[int] = []
    for frame_idx, lidar_idx in enumerate(lidar_idxs):
        if frame_idx >= max_frame_limit:
            break
        result.append(int(lidar_pcs[lidar_idx].timestamp))
    return result


def kitti_frame_timestamps_us(kitti_data: object) -> list[int]:
    """Mốc thời gian khung (µs) của KITTI từ ``kitti_data.timestamps`` (epoch µs theo UTC)."""
    result: list[int] = []
    for dt in kitti_data.timestamps:
        if dt.tzinfo is None:
            utc_dt = dt.replace(tzinfo=timezone.utc)
        else:
            utc_dt = dt.astimezone(timezone.utc)
        delta = utc_dt - _EPOCH_UTC
        result.append((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds)
    return result
