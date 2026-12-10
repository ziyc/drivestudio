"""CARLA cho run có ``Renderer`` L2 (OmniRe, Street GS, PVG, BezierGS... dòng DriveStudio).

Đường Instant NuRec dựng ``scene.usdz`` từ clip NCore và render PLY. Run DriveStudio không có
clip NCore và không render được từ một PLY (vật động, người SMPL, bầu trời là node riêng), nên:

- ``scene_parts``: lấy quỹ đạo và camera từ dataset mà ``DriveStudioRenderer`` đã nạp, xe và
  người từ chính model (pose từng khung của ``RigidNodes``, ``SMPLNodes``, ``DeformableNodes``, đã
  tối ưu khi train), đều ở hệ ``drivestudio_world`` của ảnh render; không đọc file của từng
  dataset. Rig là hệ FLU gắn ở camera trước (camera pinhole đầu tiên của run), như rig của clip
  NCore KITTI-360; độ cao rig so với mặt đường đo từ Gaussian nền (``estimate_rig_height``) hoặc
  lấy tham số.
- ``RendererScene``: thay ``Scene`` (PLY) của ``drive2sim.sim.server.sensorsim``; mỗi lần CARLA hỏi
  ảnh, gọi ``Renderer.render`` ở đúng mốc thời gian ``frame_start_us`` nên xe, người chuyển động
  hiện ở vị trí của mốc đó (khung gần nhất của run).

Chỉ approach đạt L2 (có ``Renderer``: OmniRe, Street GS...); approach L1 (PVG...) báo
``RendererUnavailableError``. Chạy trong Python của CARLA (``~/venvs/carla``: torch, gsplat,
protobuf 5) với ``PYTHONPATH`` tới repo và ``third_party/smplx`` (``render.carla.carla_env``).
"""

import json
import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from drive2sim.engine.workdir import Workdir
from drive2sim.sim import carla_scene
from drive2sim.sim.carla_scene import R_CAM_TO_FLU, Track
from drive2sim.sim.renderer import CameraSpec, load_renderer

if TYPE_CHECKING:
    from drive2sim.sim.drivestudio_renderer import DriveStudioRenderer

log = logging.getLogger("drive2sim.carla_drivestudio")

DEFAULT_RIG_HEIGHT = 1.65
RIG_HEIGHT_RANGE = (0.8, 3.5)  # độ cao camera trước so với mặt đường hợp lý (m)
GROUND_BOX = (3.0, 15.0, 2.0)  # vùng đo mặt đường trước xe: x từ, x tới, |y| tới (m, hệ rig)
GROUND_BIN_M = 0.05
# Node vật của DriveStudio -> nhãn CARLA (xe chia tiếp theo chiều dài: ``vehicle_label``)
NODE_LABELS = {"SMPLNodes": "person", "DeformableNodes": "rider", "RigidNodes": None}


def vehicle_label(length: float) -> str:
    """Nhãn CARLA của xe theo chiều dài box."""
    if length >= 9.0:
        return "bus"
    if length >= 6.5:
        return "heavy_truck"
    return "automobile"


def front_camera(renderer: "DriveStudioRenderer") -> str:
    """Camera dựng rig: camera pinhole đầu tiên của run, không có thì camera đầu tiên."""
    for camera_id in renderer.camera_ids:
        if renderer.camera(camera_id).model == "opencv_pinhole":
            return camera_id
    return renderer.camera_ids[0]


def camera_to_worlds(renderer: "DriveStudioRenderer", camera_id: str) -> np.ndarray:
    """Pose camera → world (trục OpenCV) từng khung của run, hệ ``drivestudio_world``."""
    data = renderer.dataset.pixel_source.camera_data[renderer._camera_index[camera_id]]
    return data.cam_to_worlds.detach().cpu().numpy().astype(np.float64)


def estimate_rig_height(
    renderer: "DriveStudioRenderer", rig_world: np.ndarray, samples: int = 20
) -> Optional[float]:
    """Độ cao gốc rig so với mặt đường, đo bằng Gaussian nền trước xe; ``None`` nếu không đo được.

    Lấy tâm Gaussian của node ``Background`` rồi đo bằng ``rig_height_from_points``.
    """
    background = getattr(renderer.trainer, "models", {}).get("Background")
    if background is None or getattr(background, "_means", None) is None:
        return None
    points = background._means.detach().cpu().numpy().astype(np.float64)
    return rig_height_from_points(points, rig_world, samples)


def rig_height_from_points(
    points: np.ndarray, rig_world: np.ndarray, samples: int = 20
) -> Optional[float]:
    """Độ cao gốc rig so với mặt đường, đo từ tâm Gaussian nền; ``None`` nếu không đo được.

    Ở ``samples`` khung, lấy các điểm rơi vào hộp ``GROUND_BOX`` trước rig, dưới gốc rig; mặt đường
    là lớp dày nhất (mode của histogram độ cao, bin ``GROUND_BIN_M``). Trả trung vị qua các khung,
    nếu nằm trong ``RIG_HEIGHT_RANGE``. Dùng chung cho run đã nạp (``estimate_rig_height``) và gói
    xem trước (``carla_package.py``, tâm Gaussian trong ``background.spz``).

    Args:
        points: Tâm Gaussian nền ``[N, 3]``, hệ world của run.
        rig_world: Pose rig → world từng khung ``[F, 4, 4]`` (trục FLU).
        samples: Số khung lấy mẫu, rải đều.

    Returns:
        Độ cao (m) hoặc ``None``.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) > 2_000_000:
        points = points[:: len(points) // 2_000_000 + 1]
    homogeneous = np.c_[points, np.ones(len(points))].T
    x0, x1, y_max = GROUND_BOX
    lo, hi = RIG_HEIGHT_RANGE
    heights = []
    for f in np.linspace(0, len(rig_world) - 1, min(samples, len(rig_world))).astype(int):
        local = (np.linalg.inv(rig_world[f]) @ homogeneous).T
        z = local[
            (local[:, 0] > x0) & (local[:, 0] < x1) & (np.abs(local[:, 1]) < y_max)
            & (local[:, 2] < -lo) & (local[:, 2] > -hi)
        ][:, 2]  # fmt: skip
        if len(z) < 50:
            continue
        counts, edges = np.histogram(z, bins=np.arange(-hi, -lo + GROUND_BIN_M, GROUND_BIN_M))
        top = int(np.argmax(counts))
        heights.append(-float((edges[top] + edges[top + 1]) / 2))
    if not heights:
        return None
    height = float(np.median(heights))
    return height if lo <= height <= hi else None


def lens_of(spec: CameraSpec) -> tuple[str, np.ndarray, list[float]]:
    """``(model, K, radial)`` của ``CameraSpec`` (pinhole hoặc Kannala-Brandt).

    Raises:
        ValueError: Camera F-theta (CARLA nhận nhưng server chưa đổi được sang ống kính gsplat).
    """
    intr = spec.intrinsics
    k = np.array(
        [[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], dtype=np.float64
    )
    if spec.model == "opencv_pinhole":
        return "pinhole", k, [0.0] * 4
    if spec.model == "opencv_fisheye":
        return "fisheye", k, [float(intr.get(f"k{i}", 0.0)) for i in range(1, 5)]
    raise ValueError(f"mô hình camera {spec.model} chưa đưa được vào CARLA")


def scene_parts(
    renderer: "DriveStudioRenderer",
    scene_id: str,
    rig_height: Optional[float] = None,
    objects: bool = True,
    cameras: Optional[list[str]] = None,
) -> dict:
    """Mọi phần của ``scene.usdz`` cho run đã nạp trong ``renderer``.

    Args:
        renderer: ``DriveStudioRenderer`` đã nạp.
        scene_id: ``sequence_id`` trong CARLA.
        rig_height: Độ cao rig so với mặt đường (m); ``None`` là đo bằng LiDAR, không đo được thì
            ``DEFAULT_RIG_HEIGHT``.
        objects: Đưa xe, người từ box của run vào CARLA.
        cameras: Camera cần đưa vào (mặc định: mọi camera run render được).

    Returns:
        Tham số cho ``carla_scene.write_usdz`` cộng ``rig_height_source`` và ``skipped``.
    """
    front = front_camera(renderer)
    rig_world = camera_to_worlds(renderer, front) @ np.linalg.inv(R_CAM_TO_FLU)
    source = "param"
    if rig_height is None:
        rig_height, source = estimate_rig_height(renderer, rig_world), "gaussians"
        if rig_height is None:
            rig_height, source = DEFAULT_RIG_HEIGHT, "default"
    entries, skipped = camera_entries(
        {
            camera_id: (renderer.camera(camera_id), camera_to_worlds(renderer, camera_id)[0])
            for camera_id in cameras or renderer.camera_ids
        },
        renderer.render_mode,
        rig_world[0],
    )
    stamps = [int(t) for t in renderer.timeline_us]
    tracks, counts = None, {}
    if objects:
        tracks, counts = carla_scene.tracks_json(
            run_tracks(renderer, stamps), stamps[0], stamps[-1]
        )
    return {
        "scene_id": scene_id,
        "rig_world": rig_world,
        "stamps_us": stamps,
        "cameras": entries,
        "rig_height": float(rig_height),
        "tracks": tracks,
        "rig_height_source": source,
        "track_counts": counts,
        "skipped": skipped,
    }


def camera_entries(
    cameras: dict[str, tuple[CameraSpec, np.ndarray]], render_mode: str, rig_to_world: np.ndarray
) -> tuple[dict, dict[str, str]]:
    """Mục camera của ``scene.usdz``: ống kính cho CARLA và vị trí camera trên rig.

    Camera không phải pinhole bị bỏ khi model vẽ bằng 3DGS (``render_mode`` ``default``); camera
    F-theta bị bỏ (``lens_of``). Rig gắn cứng nên vị trí camera trên rig lấy ở khung đầu.

    Args:
        cameras: ``{camera_id: (CameraSpec, pose camera → world ở khung đầu)}``.
        render_mode: ``render_mode`` của model (``default``, ``ut``, ``geer``).
        rig_to_world: Pose rig → world ở khung đầu.

    Returns:
        ``(entries, skipped)``: ``{camera_id: (camera_model, exact, T_cam_rig)}`` cho
        ``carla_scene.write_usdz`` và lý do bỏ từng camera.

    Raises:
        ValueError: Nếu không camera nào đưa được vào CARLA.
    """
    entries, skipped = {}, {}
    for camera_id, (spec, camera_to_world) in cameras.items():
        if render_mode == "default" and spec.model != "opencv_pinhole":
            skipped[camera_id] = "renderer 3DGS chỉ vẽ được pinhole"
            continue
        try:
            model, k, radial = lens_of(spec)
        except ValueError as error:
            skipped[camera_id] = str(error)
            continue
        camera_model, exact = carla_scene.camera_entry(
            camera_id, model, k, radial, (spec.width, spec.height)
        )
        entries[camera_id] = (
            camera_model,
            exact,
            np.linalg.inv(rig_to_world) @ camera_to_world,
        )
    if not entries:
        raise ValueError("không có camera nào đưa được vào CARLA: " + json.dumps(skipped))
    return entries, skipped


def track_label(node: str, size: list[float]) -> str:
    """Nhãn CARLA của một vật theo loại node: người, vật biến dạng, hay xe theo chiều dài box."""
    return NODE_LABELS.get(node) or vehicle_label(float(size[0]))


def run_tracks(renderer: "DriveStudioRenderer", stamps: list[int]) -> list[Track]:
    """Xe, người từ node vật của model: pose (vật → world) từng khung đã tối ưu khi train.

    Node ``RigidNodes``, ``SMPLNodes``, ``DeformableNodes`` (lớp con của ``RigidNodes``) có
    ``instances_trans`` (khung, vật, 3), ``instances_quats`` (wxyz; ``SMPLNodes`` lưu quat gốc dạng
    (khung, người, 1, 4), được đưa về (khung, người, 4)), ``instances_fv`` (vật có mặt ở khung nào)
    và ``instances_size`` (dài, rộng, cao). Run không có node vật thì rỗng.

    Args:
        renderer: Renderer của run, có ``trainer.models``.
        stamps: Mốc thời gian (micro giây) của từng khung.

    Returns:
        Mỗi vật có mặt ở ít nhất một khung là một ``Track`` (``<tên node>_<chỉ số>``).
    """
    from scipy.spatial.transform import Rotation

    tracks = []
    for name, node in getattr(renderer.trainer, "models", {}).items():
        kind = type(node).__name__
        if kind not in NODE_LABELS or getattr(node, "instances_trans", None) is None:
            continue
        trans = node.instances_trans.detach().cpu().numpy().astype(np.float64)
        visible = node.instances_fv.detach().cpu().numpy().astype(bool)
        quats = node.instances_quats.detach().cpu().numpy().astype(np.float64)
        quats = quats.reshape(*visible.shape, 4)
        sizes = node.instances_size.detach().cpu().numpy().astype(np.float64)
        frames_total = min(len(stamps), len(trans))
        for i in range(trans.shape[1]):
            frames = np.flatnonzero(visible[:frames_total, i])
            if len(frames) == 0:
                continue
            label = track_label(kind, sizes[i])
            poses = []
            for f in frames:
                m = np.eye(4)
                w, x, y, z = quats[f, i]
                m[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
                m[:3, 3] = trans[f, i]
                poses.append(m)
            tracks.append(
                Track(
                    track_id=f"{name}_{i}",
                    label=label,
                    poses=poses,
                    stamps_us=[stamps[f] for f in frames],
                    size=[float(v) for v in sizes[i]],
                )
            )
    return tracks


def write_run_usdz(
    renderer: "DriveStudioRenderer",
    out: Path,
    scene_id: str,
    *,
    workdir_root: Optional[Path] = None,
    run_dir: Optional[Path] = None,
    road_cache_key: Optional[str] = None,
    **kwargs: object,
) -> dict:
    """Dựng scene.usdz của run, căn road được chọn bằng camera trước khi ghi.

    Args:
        renderer: Renderer L2 đã nạp run.
        out: Đường dẫn scene.usdz sẽ ghi.
        scene_id: Định danh cảnh mô phỏng.
        workdir_root: Workdir chứa nguồn và cache đường.
        run_dir: Run chứa split dùng căn đường.
        road_cache_key: Khoá road cùng cảnh; None giữ tuyến giả định cũ.
        **kwargs: Tham số camera, độ cao rig và actor của scene_parts.

    Returns:
        Thống kê cảnh đã ghi.

    Raises:
        ValueError: Nếu chọn đường nhưng thiếu run/workdir hoặc camera không căn được.
    """
    parts = scene_parts(renderer, scene_id, **kwargs)
    road = None
    if road_cache_key:
        from drive2sim.road.store import road_for_run

        if workdir_root is None or run_dir is None:
            raise ValueError("gắn road cần run_dir và workdir_root")
        road = road_for_run(
            workdir_root,
            run_dir,
            road_cache_key,
            {name: camera_to_worlds(renderer, name) for name in renderer.camera_ids},
        )
    stats = carla_scene.write_usdz(
        out,
        parts["scene_id"],
        parts["rig_world"],
        parts["stamps_us"],
        parts["cameras"],
        parts["rig_height"],
        tracks=parts["tracks"],
        producer="drive2sim carla_drivestudio.py",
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


class RendererScene:
    """Cảnh cho server ``sensorsim``: ống kính, quỹ đạo từ ``scene.usdz``, ảnh từ ``Renderer``.

    Cùng giao diện với ``sensorsim.Scene`` (``scene_id``, ``cameras``, ``trajectories``,
    ``intrinsics``, ``render``), thêm mốc thời gian và camera nguồn khi render.
    """

    def __init__(self, usdz: Path, renderer: "DriveStudioRenderer") -> None:
        import zipfile

        with zipfile.ZipFile(usdz) as z:
            cameras = json.loads(z.read(carla_scene.CAMERAS_FILE))
            self.trajectories = json.loads(z.read("rig_trajectories.json"))
            self.info = json.loads(z.read("data_info.json"))
        self.scene_id = self.info["sequence_id"]
        self.cameras: dict[str, dict] = cameras["cameras"]
        self.renderer = renderer
        self.lock = threading.Lock()

    def intrinsics(
        self, camera: dict, width: int, height: int
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """K, hệ số méo và mô hình của camera, co theo độ phân giải được hỏi."""
        native_w, native_h = camera["resolution"]
        k = np.array(camera["K"], dtype=np.float32)
        k[0] *= width / native_w
        k[1] *= height / native_h
        return k, np.array(camera["radial"], dtype=np.float32), camera["model"]

    def render(
        self,
        world_from_camera: np.ndarray,
        k: np.ndarray,
        radial: np.ndarray,
        model: str,
        width: int,
        height: int,
        timestamp_us: Optional[int] = None,
        camera_id: Optional[str] = None,
    ) -> np.ndarray:
        """Ảnh RGB uint8 (H, W, 3) ở mốc ``timestamp_us`` (mặc định: khung đầu của run)."""
        intrinsics: dict[str, Any] = {
            "fx": float(k[0, 0]),
            "fy": float(k[1, 1]),
            "cx": float(k[0, 2]),
            "cy": float(k[1, 2]),
        }
        if model == "fisheye":
            intrinsics.update({f"k{i + 1}": float(v) for i, v in enumerate(radial[:4])})
        source = camera_id if camera_id in self.renderer.camera_ids else None
        spec = CameraSpec(
            model="opencv_fisheye" if model == "fisheye" else "opencv_pinhole",
            width=int(width),
            height=int(height),
            intrinsics=intrinsics,
            source_camera_id=source,
        )
        stamp = int(timestamp_us) if timestamp_us else int(self.renderer.timeline_us[0])
        pose = np.asarray(world_from_camera, dtype=np.float32)
        with self.lock:
            return self.renderer.render(spec, pose, pose, stamp)["rgb"]


def load_run(run_dir: Path, workdir_root: Path) -> "DriveStudioRenderer":
    """Nạp ``Renderer`` L2 của run (cần GPU).

    Raises:
        RendererUnavailableError: Approach chưa đạt L2 hoặc codebase chưa có renderer.
    """
    began = time.monotonic()
    renderer = load_renderer(Path(run_dir), Workdir(Path(workdir_root)))
    log.info("nạp run %s trong %.1f s", Path(run_dir).name, time.monotonic() - began)
    return renderer  # type: ignore[return-value]
