"""Dựng ``scene.usdz`` cho CARLA từ gói xem trước (``export.preview``), không cần DriveStudio.

Đường ``--run --build-usdz`` (``carla_drivestudio.py``) nạp cả run để lấy quỹ đạo camera, ống
kính, mặt đường và box vật. Gói 0.3 mang đủ những thứ đó, nên file này dựng cùng ``scene.usdz``
chỉ từ các file của gói (CONTRACTS mục 7, ``docs/drive2sim/SIM_PACKAGE.md`` bước 2b):

- quỹ đạo rig: pose camera pinhole đầu tiên từng khung trong ``cameras.json`` (như
  ``front_camera`` của đường ``--run``), đổi sang trục FLU;
- ống kính: ``K`` khung đầu, ``model`` và ``distortion`` mà stage ghi vào ``cameras.json``;
- mốc thời gian: ``timeline.json``, không có thì mốc giả 10 Hz như renderer (CONTRACTS mục 8);
- độ cao rig so với mặt đường: đo từ tâm Gaussian trong ``background.spz``
  (``rig_height_from_points``, cùng cách với đường ``--run``);
- xe, người: ``boxes.json`` (cùng tensor ``instances_*`` mà ``run_tracks`` đọc);
- bản đồ: ``map_lanes.json`` nếu cảnh có HD map (CONTRACTS mục 2.3): ``map.xodr`` là mạng làn của
  bản đồ (``opendrive_lanes.py``) thay cho con đường một làn bám quỹ đạo.

File này chứa:
- ``package_parts``: mọi phần của ``scene.usdz`` (tham số cho ``carla_scene.write_usdz``).
- ``write_package_usdz``: dựng và ghi ``scene.usdz``, trả thống kê.

Server ``sensorsim --package <gói> --build-usdz`` gọi file này trước khi phục vụ. Chạy được trong
Python của CARLA: chỉ cần numpy.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np

from drive2sim.recon.tools.spz import read_spz
from drive2sim.sim import carla_scene
from drive2sim.sim.carla_drivestudio import (
    DEFAULT_RIG_HEIGHT,
    camera_entries,
    rig_height_from_points,
    track_label,
)
from drive2sim.sim.carla_scene import R_CAM_TO_FLU, Track
from drive2sim.sim.package_scene import actor_id_for_track
from drive2sim.sim.package_validation import validate_package
from drive2sim.sim.renderer import SYNTHETIC_STEP_US, CameraSpec

PREVIEW_FILE = "preview.json"
CAMERAS_FILE = "cameras.json"
MAP_FILE = "map_lanes.json"


def _camera_spec(camera: dict) -> CameraSpec:
    """``CameraSpec`` của một camera trong ``cameras.json`` của gói (``K`` khung đầu).

    Raises:
        ValueError: Nếu camera chưa có ``model`` (gói xuất trước khi stage ghi ống kính).
    """
    if "model" not in camera:
        raise ValueError(
            f"camera {camera.get('name')!r} của gói chưa có mô hình ống kính: xuất lại gói bằng "
            "d2s export preview"
        )
    k = np.asarray(camera["K"][0], dtype=np.float64).reshape(3, 3)
    intrinsics = {"fx": k[0, 0], "fy": k[1, 1], "cx": k[0, 2], "cy": k[1, 2]}
    intrinsics.update(camera.get("distortion") or {})
    return CameraSpec(
        model=camera["model"],
        width=int(camera["width"]),
        height=int(camera["height"]),
        intrinsics={key: float(value) for key, value in intrinsics.items()},
        shutter="GLOBAL",
        source_camera_id=camera["name"],
    )


def _package_tracks(boxes: list[dict], stamps: list[int]) -> list[Track]:
    """Xe, người từ ``boxes.json``: pose box ở các khung vật có mặt, nhãn theo loại node."""
    tracks = []
    for box in boxes:
        frames = [f for f, pose in enumerate(box["T_object_world"][: len(stamps)]) if pose]
        if not frames:
            continue
        tracks.append(
            Track(
                track_id=box["track_id"],
                label=track_label(box["node"], box["size"]),
                poses=[
                    np.asarray(box["T_object_world"][f], dtype=np.float64).reshape(4, 4)
                    for f in frames
                ],
                stamps_us=[stamps[f] for f in frames],
                size=[float(v) for v in box["size"]],
            )
        )
    return tracks


def package_parts(
    package: Path,
    scene_id: str,
    rig_height: Optional[float] = None,
    objects: bool = True,
    cameras: Optional[list[str]] = None,
) -> dict:
    """Mọi phần của ``scene.usdz`` dựng từ gói, cùng dạng với ``carla_drivestudio.scene_parts``.

    Args:
        package: Thư mục gói (``export.preview``).
        scene_id: ``sequence_id`` trong CARLA.
        rig_height: Độ cao rig so với mặt đường (m); ``None`` là đo từ ``background.spz``, không
            đo được thì ``DEFAULT_RIG_HEIGHT``.
        objects: Đưa xe, người trong ``boxes.json`` vào CARLA.
        cameras: Camera cần đưa vào (mặc định: mọi camera của gói).

    Returns:
        Tham số cho ``carla_scene.write_usdz`` (kể cả ``road_map`` khi gói có
        ``map_lanes.json``) cộng ``rig_height_source``, ``track_counts`` và ``skipped``.

    Raises:
        ValueError: Nếu gói thiếu ``cameras.json``, camera thiếu ống kính, hoặc số mốc thời gian
            khác số khung.
    """
    package = Path(package)
    preview = validate_package(package, require_cameras=True).model_dump()
    if not (package / CAMERAS_FILE).is_file():
        raise ValueError(f"gói {package} không có {CAMERAS_FILE}: không dựng được quỹ đạo camera")
    listed = json.loads((package / CAMERAS_FILE).read_text(encoding="utf-8"))["cameras"]
    chosen = [c for c in listed if not cameras or c["name"] in cameras]
    specs = {c["name"]: _camera_spec(c) for c in chosen}
    poses = {c["name"]: np.asarray(c["c2w"], dtype=np.float64).reshape(-1, 4, 4) for c in chosen}
    # rig gắn ở camera pinhole đầu tiên, như front_camera của đường --run
    front = next((name for name, s in specs.items() if s.model == "opencv_pinhole"), None)
    front = front or next(iter(specs))
    rig_world = poses[front] @ np.linalg.inv(R_CAM_TO_FLU)
    num_frames = len(rig_world)

    if preview.get("timeline"):
        stamps = json.loads((package / preview["timeline"]).read_text(encoding="utf-8"))
        stamps = [int(t) for t in stamps["timestamps_us"]]
    else:
        stamps = [i * SYNTHETIC_STEP_US for i in range(num_frames)]
    if len(stamps) != num_frames:
        raise ValueError(f"gói có {len(stamps)} mốc thời gian nhưng {num_frames} khung camera")

    source = "param"
    if rig_height is None:
        points = read_spz(str(package / f"background.{preview.get('splat_format', 'spz')}"))
        rig_height, source = rig_height_from_points(points["means"], rig_world), "gaussians"
        if rig_height is None:
            rig_height, source = DEFAULT_RIG_HEIGHT, "default"

    entries, skipped = camera_entries(
        {name: (specs[name], poses[name][0]) for name in specs},
        str(preview.get("render_mode", "default")),
        rig_world[0],
    )
    tracks, counts = None, {}
    if objects and preview.get("boxes"):
        boxes = json.loads((package / preview["boxes"]).read_text(encoding="utf-8"))["boxes"]
        # Xe có Gaussian riêng trong gói: server đặt được ở pose CARLA gửi (PackageScene)
        tracks, counts = carla_scene.tracks_json(
            _package_tracks(boxes, stamps),
            stamps[0],
            stamps[-1],
            controllable=frozenset(
                box["track_id"]
                for box in boxes
                if actor_id_for_track(box["track_id"]) in preview.get("rigid_actors", [])
            ),
        )
    map_path = package / MAP_FILE
    road_map = json.loads(map_path.read_text(encoding="utf-8")) if map_path.is_file() else None
    return {
        "scene_id": scene_id,
        "road_map": road_map,
        "rig_world": rig_world,
        "stamps_us": stamps,
        "cameras": entries,
        "rig_height": float(rig_height),
        "tracks": tracks,
        "rig_height_source": source,
        "track_counts": counts,
        "skipped": skipped,
    }


def write_package_usdz(
    package: Path,
    out: Path,
    scene_id: str,
    *,
    workdir_root: Optional[Path] = None,
    road_cache_key: Optional[str] = None,
    **kwargs: object,
) -> dict:
    """Dựng và ghi ``scene.usdz`` từ gói; trả thống kê (server in ra log).

    Args:
        package: Thư mục gói.
        out: File ``scene.usdz`` cần ghi.
        scene_id: ``sequence_id`` trong CARLA.
        workdir_root: Nguồn cảnh và cache khi chọn road_cache_key.
        road_cache_key: Artifact đường tự dựng cùng cảnh; gói có bản đồ làn HD map
            (``map_lanes.json``) thì bản đồ đó được ưu tiên (``carla_scene.write_usdz``).
        **kwargs: ``rig_height``, ``objects``, ``cameras`` của ``package_parts``.

    Returns:
        Thống kê của ``carla_scene.write_usdz`` cộng độ cao rig, nguồn đo, số track, camera bị bỏ.
    """
    parts = package_parts(Path(package), scene_id, **kwargs)
    road = None
    if road_cache_key:
        from drive2sim.road.store import road_for_run

        if workdir_root is None:
            raise ValueError("gắn road từ gói cần workdir")
        cameras = json.loads((package / CAMERAS_FILE).read_text())["cameras"]
        road = road_for_run(
            workdir_root,
            package.resolve().parents[2],
            road_cache_key,
            {camera["name"]: camera["c2w"] for camera in cameras},
        )
    stats = carla_scene.write_usdz(
        Path(out),
        parts["scene_id"],
        parts["rig_world"],
        parts["stamps_us"],
        parts["cameras"],
        parts["rig_height"],
        tracks=parts["tracks"],
        producer="drive2sim carla_package.py",
        road_map=parts["road_map"],
        road_file=road,
    )
    stats.update(
        {
            "rig_height": round(parts["rig_height"], 3),
            "rig_height_source": parts["rig_height_source"],
            "tracks": parts["track_counts"],
            "skipped_cameras": parts["skipped"],
        }
    )
    return stats
