"""Ghi file cảnh ``scene.usdz`` cho phần NuRec của CARLA 1.0 từ dữ liệu đã có sẵn ở dạng mảng.

CARLA 1.0 (``PythonAPI/examples/nvidia/nurec``) đọc cảnh từ một file zip đuôi ``.usdz``:
``map.xodr`` (bản đồ OpenDRIVE), ``rig_trajectories.json`` (quỹ đạo rig xe ego, camera theo
``T_sensor_rig``, ống kính dạng F-theta), ``sequence_tracks.json`` (xe, người khác thành actor có
vật lý), ``data_info.json``; drive2sim thêm ``drive2sim_cameras.json`` (ống kính đúng như lúc
dựng, cho server render). Định dạng giống hệt file của
``external/nurec/tools/ncore_carla_scene.py`` (đường Instant NuRec); file này dùng cho mọi run có
``Renderer`` L2 (``drive2sim.sim.carla_drivestudio``), không cần clip NCore.

File này chứa:
- ``camera_entry``: ống kính pinhole hoặc Kannala-Brandt → mô hình F-theta của CARLA và thông số
  ống kính đúng cho server.
- ``resample_path``, ``opendrive``: một con đường bám quỹ đạo xe (đường thẳng mỗi ~2 m, xe ở giữa
  làn phải, thêm làn ngược chiều và lề).
- ``Track``, ``tracks_json``: xe, người khác (đứng yên thì chỉ có mặt quanh lúc xe đi ngang).
- ``write_usdz``: ghi cả file.

Chỉ cần numpy, chạy được trong mọi môi trường của tool. Xem docs/drive2sim/CARLA.md.
"""

import json
import math
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape

import numpy as np

from drive2sim.core.schema import RoadFile

CAMERAS_FILE = "drive2sim_cameras.json"
POLY_DEGREE = 5
# Trục camera OpenCV (x phải, y xuống, z trước) -> rig FLU (x trước, y trái, z lên)
R_CAM_TO_FLU = np.array(
    [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64
)
STATIC_MOVE_M = 1.0  # tâm box dời ít hơn chừng này trên cả track: coi là đứng yên
FOREVER_US = 24 * 3600 * 1_000_000  # vật đứng yên cuối đường còn đó cả khi lái tay quá clip
# Vật đứng yên chỉ có mặt quanh lúc xe đi ngang (tạo hàng trăm actor một lúc làm CARLA nghẽn)
STATIC_BEFORE_US = 10_000_000
STATIC_AFTER_US = 20_000_000


def translate(x: float, y: float, z: float) -> np.ndarray:
    """Ma trận 4×4 tịnh tiến."""
    m = np.eye(4)
    m[:3, 3] = [x, y, z]
    return m


def _fit_through_origin(x: np.ndarray, y: np.ndarray) -> list[float]:
    """Đa thức không hằng số khớp y(x): hệ số x^0..x^POLY_DEGREE (x^0 luôn 0)."""
    a = np.stack([x**k for k in range(1, POLY_DEGREE + 1)], 1)
    coeffs, *_ = np.linalg.lstsq(a, y, rcond=None)
    return [0.0, *coeffs.tolist()]


def camera_entry(
    camera_id: str, model: str, k: np.ndarray, radial: list[float], resolution: tuple[int, int]
) -> tuple[dict, dict]:
    """Ống kính một camera cho file cảnh.

    Args:
        camera_id: Tên camera (``logical_id`` trong CARLA).
        model: ``pinhole`` hoặc ``fisheye`` (Kannala-Brandt, ``radial`` = k1..k4).
        k: Ma trận nội tham số 3×3 theo quy ước góc pixel (như gsplat).
        radial: Hệ số méo k1..k4 (bỏ qua với pinhole).
        resolution: ``(rộng, cao)``.

    Returns:
        ``(camera_model, exact)``: mô hình F-theta theo định dạng của CARLA, và thông số ống kính
        đúng cho server render (``model``, ``K``, ``radial``, ``resolution``, ``logical_id``).
    """
    w, h = int(resolution[0]), int(resolution[1])
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    if model == "fisheye":
        radial = [float(v) for v in list(radial)[:4]] + [0.0] * (4 - len(list(radial)[:4]))

        def radius(theta: np.ndarray) -> np.ndarray:
            t2 = theta * theta
            poly = 1 + radial[0] * t2 + radial[1] * t2**2 + radial[2] * t2**3 + radial[3] * t2**4
            return fx * theta * poly

        max_angle = math.pi / 2
    else:
        model, radial = "pinhole", [0.0, 0.0, 0.0, 0.0]

        def radius(theta: np.ndarray) -> np.ndarray:
            return fx * np.tan(theta)

        corner = max(math.hypot(x - cx, y - cy) for x in (0, w) for y in (0, h))
        max_angle = math.atan(corner / fx)
    theta = np.linspace(0.0, max_angle, 400)
    r = radius(theta)
    ftheta = {
        "principal_point": [cx - 0.5, cy - 0.5],
        "reference_poly": "ANGLE_TO_PIXELDIST",
        "pixeldist_to_angle_poly": _fit_through_origin(r, theta),
        "angle_to_pixeldist_poly": _fit_through_origin(theta, r),
        "max_angle": max_angle,
        "linear_cde": [fy / fx if fx else 1.0, 0.0, 0.0],
    }
    camera_model = {
        "type": "ftheta",
        "parameters": {
            "resolution": [w, h],
            "shutter_type": "GLOBAL",
            "external_distortion_parameters": None,
            **ftheta,
        },
    }
    exact = {
        "model": model,
        "K": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        "radial": radial,
        "resolution": [w, h],
        "logical_id": camera_id,
    }
    return camera_model, exact


def resample_path(points: np.ndarray, step: float) -> np.ndarray:
    """Điểm cách đều ``step`` mét theo chiều dài quỹ đạo (đã làm mượt), bỏ chỗ xe đứng yên.

    Raises:
        ValueError: Quỹ đạo ngắn hơn hai điểm sau khi bỏ chỗ đứng yên.
    """
    seg = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-3])
    s, points = s[keep], points[keep]
    if len(points) < 2 or s[-1] < step:
        raise ValueError("quỹ đạo xe quá ngắn để dựng bản đồ")
    targets = np.arange(0.0, s[-1], step)
    if s[-1] - targets[-1] > 0.25 * step:
        targets = np.append(targets, s[-1])
    out = np.stack([np.interp(targets, s, points[:, k]) for k in range(3)], 1)
    if len(out) >= 5:  # trung bình trượt 5 điểm cho đường cong mượt, giữ hai đầu
        kernel = np.ones(5) / 5
        for k in range(3):
            smooth = np.convolve(np.pad(out[:, k], 2, mode="edge"), kernel, mode="valid")
            out[2:-2, k] = smooth[2:-2]
    return out


def _lane(lane_id: int, kind: str, width: float) -> str:
    mark = "solid" if kind != "driving" else "broken"
    return (
        f'            <lane id="{lane_id}" type="{kind}" level="false"><link/>'
        f'<width sOffset="0" a="{width}" b="0" c="0" d="0"/>'
        f'<roadMark sOffset="0" type="{mark}" weight="standard" color="standard" width="0.12"/>'
        "</lane>"
    )


def opendrive(points: np.ndarray, name: str, lane_width: float, shoulder: float) -> str:
    """OpenDRIVE của một con đường bám ``points`` (mặt đường), xe chạy giữa làn phải (làn -1)."""
    xy, z = points[:, :2], points[:, 2]
    d = np.diff(xy, axis=0)
    lengths = np.linalg.norm(d, axis=1)
    headings = np.arctan2(d[:, 1], d[:, 0])
    s = np.concatenate([[0.0], np.cumsum(lengths)])
    geometry, elevation = [], []
    for i, length in enumerate(lengths):
        geometry.append(
            f'      <geometry s="{s[i]:.4f}" x="{xy[i, 0]:.4f}" y="{xy[i, 1]:.4f}" '
            f'hdg="{headings[i]:.6f}" length="{length:.4f}"><line/></geometry>'
        )
        slope = (z[i + 1] - z[i]) / length
        elevation.append(
            f'      <elevation s="{s[i]:.4f}" a="{z[i]:.4f}" b="{slope:.6f}" c="0" d="0"/>'
        )
    center = (
        '        <center><lane id="0" type="none" level="false"><link/><roadMark sOffset="0" '
        'type="broken" weight="standard" color="standard" width="0.12"/></lane></center>'
    )
    header = (
        f'  <header revMajor="1" revMinor="4" name="{escape(name)}" version="1.0" '
        'vendor="drive2sim"/>'
    )
    return "\n".join(
        [
            '<?xml version="1.0" standalone="yes"?>',
            "<OpenDRIVE>",
            header,
            f'  <road name="{escape(name)}" length="{s[-1]:.4f}" id="1" junction="-1">',
            "    <link/>",
            '    <type s="0" type="town"><speed max="50" unit="km/h"/></type>',
            "    <planView>",
            *geometry,
            "    </planView>",
            "    <elevationProfile>",
            *elevation,
            "    </elevationProfile>",
            "    <lateralProfile/>",
            "    <lanes>",
            # tâm đường lệch sang trái nửa làn: quỹ đạo xe nằm giữa làn phải
            f'      <laneOffset s="0" a="{lane_width / 2:.3f}" b="0" c="0" d="0"/>',
            '      <laneSection s="0">',
            "        <left>",
            _lane(2, "shoulder", shoulder),
            _lane(1, "driving", lane_width),
            "        </left>",
            center,
            "        <right>",
            _lane(-1, "driving", lane_width),
            _lane(-2, "shoulder", shoulder),
            "        </right>",
            "      </laneSection>",
            "    </lanes>",
            "  </road>",
            "</OpenDRIVE>",
            "",
        ]
    )


def orthonormal(rotation: np.ndarray) -> np.ndarray:
    """Ma trận quay gần nhất (SVD), bỏ sai số làm tròn của box."""
    u, _, vt = np.linalg.svd(rotation)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def quat_xyzw(r: np.ndarray) -> list[float]:
    """Ma trận quay 3×3 -> quaternion ``[qx, qy, qz, qw]``."""
    t = float(np.trace(r))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    return [float(v) for v in q]


@dataclass
class Track:
    """Một xe, người khác: pose (vật → world) ở các mốc thời gian có box.

    Attributes:
        track_id: Tên track.
        label: Nhãn track của CARLA (``automobile``, ``heavy_truck``, ``bus``, ``person``,
            ``rider``).
        poses: Ma trận 4×4 vật → world, mỗi mốc một ma trận.
        stamps_us: Mốc thời gian (micro giây) tương ứng.
        size: Kích thước box ``[dài, rộng, cao]`` (mét).
    """

    track_id: str
    label: str
    poses: list[np.ndarray] = field(default_factory=list)
    stamps_us: list[int] = field(default_factory=list)
    size: list[float] = field(default_factory=lambda: [4.5, 1.8, 1.6])


# Cờ track CARLA đọc để gửi pose actor cho server
# (``constants.py`` của ví dụ NuRec trong CARLA 1.0)
CONTROLLABLE_FLAG = "CONTROLLABLE"


def empty_tracks() -> dict:
    """``sequence_tracks.json`` không có vật nào."""
    return {
        "dummy_chunk_id": {
            "tracks_data": {
                "tracks_id": [],
                "tracks_poses": [],
                "tracks_timestamps_us": [],
                "tracks_label_class": [],
                "tracks_flags": [],
            },
            "cuboidtracks_data": {"cuboids_dims": []},
        }
    }


def tracks_json(
    tracks: list[Track],
    first_us: int,
    last_us: int,
    controllable: frozenset[str] = frozenset(),
) -> tuple[dict, dict[str, int]]:
    """``sequence_tracks.json`` từ ``tracks`` và số track theo nhãn.

    Vật đứng yên (tâm dời dưới ``STATIC_MOVE_M``) có mặt từ ``STATIC_BEFORE_US`` trước box đầu tới
    ``STATIC_AFTER_US`` sau box cuối (vật gần cuối đường thì giữ mãi); vật chạy chỉ có mặt trong
    khoảng có box.

    Track có ``track_id`` trong ``controllable`` mang thêm cờ ``CONTROLLABLE``: CARLA (ví dụ NuRec,
    ``scenario.py``) chỉ gửi pose actor của các track này trong ``dynamic_objects`` của mỗi yêu
    cầu ảnh, nên chỉ đánh dấu track mà server vẽ được ở pose tuỳ ý (xe có Gaussian riêng trong
    gói xem trước).
    """
    result = empty_tracks()
    data = result["dummy_chunk_id"]["tracks_data"]
    dims = result["dummy_chunk_id"]["cuboidtracks_data"]["cuboids_dims"]
    counts: dict[str, int] = {}
    for track in tracks:
        if not track.poses:
            continue
        poses = [
            [*m[:3, 3].tolist(), *quat_xyzw(orthonormal(np.asarray(m)[:3, :3]))]
            for m in track.poses
        ]
        stamps = [int(t) for t in track.stamps_us]
        centres = np.asarray([p[:3] for p in poses])
        moving = float(np.linalg.norm(centres - centres[0], axis=1).max()) >= STATIC_MOVE_M
        if not moving:
            end = stamps[-1] + STATIC_AFTER_US
            if end >= last_us:
                end = last_us + FOREVER_US
            poses = [poses[0], poses[0]]
            stamps = [max(first_us, stamps[0] - STATIC_BEFORE_US), end]
        elif len(poses) == 1:
            poses, stamps = poses * 2, [stamps[0], stamps[0] + 1]
        data["tracks_id"].append(track.track_id)
        data["tracks_poses"].append(poses)
        data["tracks_timestamps_us"].append(stamps)
        data["tracks_label_class"].append(track.label)
        flags = ["DYNAMIC"] if moving else []
        if track.track_id in controllable:
            flags.append(CONTROLLABLE_FLAG)
        data["tracks_flags"].append(flags)
        dims.append([float(v) for v in track.size])
        name = f"{track.label}{' (chạy)' if moving else ''}"
        counts[name] = counts.get(name, 0) + 1
    return result, counts


def write_usdz(
    out: Path,
    scene_id: str,
    rig_world: np.ndarray,
    stamps_us: list[int],
    cameras: dict[str, tuple[dict, dict, np.ndarray]],
    rig_height: float,
    tracks: Optional[dict] = None,
    lane_width: float = 3.5,
    shoulder: float = 1.5,
    step: float = 2.0,
    producer: str = "drive2sim carla_scene.py",
    road_map: Optional[dict] = None,
    road_file: Optional["RoadFile"] = None,
) -> dict:
    """Ghi ``scene.usdz``.

    Thứ tự nguồn đường: HD map của dataset (``road_map``) > lớp đường tự dựng (``road_file``)
    > con đường một làn bám quỹ đạo như trước (``lane_width``, ``shoulder``, ``step``), giống
    quy tắc nhãn gốc của dataset ưu tiên hơn nhãn tự sinh. ``data_info.json`` ghi nguồn đã dùng
    (``road_source``).

    Args:
        out: File cần ghi.
        scene_id: ``sequence_id`` của cảnh trong CARLA.
        rig_world: Pose rig → world từng khung (N×4×4), rig FLU (z lên).
        stamps_us: Mốc thời gian của từng khung (micro giây, tăng ngặt).
        cameras: ``camera_id -> (camera_model, exact, T_camera_rig)`` (``camera_entry`` cộng pose
            camera → rig, trục OpenCV).
        rig_height: Độ cao gốc rig so với mặt đường (m): CARLA đặt xe ego ở gốc rig nên rig được
            dời xuống mặt đường, camera dời ngược lại.
        tracks: ``sequence_tracks.json`` (``tracks_json``); ``None`` là không có vật.
        lane_width: Bề rộng một làn (m).
        shoulder: Bề rộng lề (m).
        step: Khoảng cách điểm của đường trên bản đồ (m).
        producer: Ghi vào ``data_info.json``.
        road_map: Bản đồ làn HD map của dataset ở hệ world (``map_lanes.json`` của gói, CONTRACTS
            mục 2.3); có thì ``map.xodr`` là mạng làn của bản đồ (``opendrive_lanes``).
        road_file: Lớp đường tự dựng (``prep.road``) đã đưa về cùng world với rig; dùng khi không
            có ``road_map``.


    Returns:
        Thống kê: số camera, số pose, chiều dài quỹ đạo (m), ``map`` (``lanes``, ``road_layer``
        hoặc ``trajectory``) và, khi dựng từ bản đồ, số road, làn, đoạn nối, junction.
    """
    rig_world = np.asarray(rig_world, dtype=np.float64)
    ground_rig_world = rig_world @ translate(0.0, 0.0, -rig_height)
    up = translate(0.0, 0.0, rig_height)
    calibrations, exact = {}, {}
    for index, (camera_id, (camera_model, lens, t_cam_rig)) in enumerate(cameras.items()):
        t_sensor_rig = (up @ np.asarray(t_cam_rig, dtype=np.float64)).tolist()
        calibrations[camera_id] = {
            "sequence_id": scene_id,
            "logical_sensor_name": camera_id,
            "unique_sensor_idx": index,
            "T_sensor_rig": t_sensor_rig,
            "camera_model": camera_model,
        }
        exact[camera_id] = {**lens, "T_sensor_rig": t_sensor_rig}
    rig_trajectories = {
        "T_world_base": np.eye(4).tolist(),
        "rig_trajectories": [
            {
                "sequence_id": scene_id,
                "T_rig_worlds": ground_rig_world.tolist(),
                "T_rig_world_timestamps_us": [int(t) for t in stamps_us],
            }
        ],
        "camera_calibrations": calibrations,
    }
    data_info = {
        "sequence_id": scene_id,
        "pose-range": {
            "start-timestamp_us": int(stamps_us[0]),
            "end-timestamp_us": int(stamps_us[-1]),
        },
        "producer": producer,
    }
    road = resample_path(ground_rig_world[:, :3, 3], step)
    map_stats: dict = {"map": "trajectory"}
    road_json: Optional[str] = None
    if road_map is not None:
        from drive2sim.sim.opendrive_lanes import road_map_opendrive

        xodr, lane_stats = road_map_opendrive(road_map, ground_rig_world[:, :3, 3], scene_id)
        map_stats = {"map": "lanes", **lane_stats}
        data_info["road_source"] = {"backend": "dataset_hd_map"}
    elif road_file is not None:
        from drive2sim.road.xodr import build_xodr, validate_xodr

        xodr = build_xodr(road_file)
        validation = validate_xodr(xodr)
        if not validation.valid:
            raise ValueError(f"invalid road map: {validation.errors}")
        map_stats = {"map": "road_layer"}
        data_info["road_source"] = road_file.provenance.model_dump(mode="json")
        road_json = road_file.model_dump_json()
    else:
        xodr = opendrive(road, scene_id, lane_width, shoulder)
        data_info["road_source"] = {"backend": "trajectory_assumption"}
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("map.xodr", xodr)
        if road_json is not None:
            z.writestr("road.json", road_json)
        z.writestr("rig_trajectories.json", json.dumps(rig_trajectories))
        z.writestr("sequence_tracks.json", json.dumps(tracks or empty_tracks()))
        z.writestr("data_info.json", json.dumps(data_info, indent=2))
        z.writestr(CAMERAS_FILE, json.dumps({"scene_id": scene_id, "cameras": exact}, indent=2))
    length = float(np.linalg.norm(np.diff(road[:, :2], axis=0), axis=1).sum())
    return {
        "cameras": len(cameras),
        "poses": len(stamps_us),
        "road_m": round(length, 1),
        **map_stats,
    }
