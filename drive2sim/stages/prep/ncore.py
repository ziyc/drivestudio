"""Stage ``prep.ncore``: chuyển đoạn khung của split sang một clip NCore V4 cho Instant NuRec.

Instant NuRec đọc clip NCore (NVIDIA), không đọc thư mục cảnh của DriveStudio. Converter đã kiểm
ở Fisheye Fusion Lab (``drive2sim/external/nurec/tools/kitti360_to_ncore.py``) đọc thẳng dữ liệu
KITTI-360 gốc (bộ có ``ImageSets-rosa-6class``, ``data_poses.zip``, ``data_2d_raw/*.tar``,
``data_3d_raw/*.tar``) và chạy bằng Python của môi trường NuRec (có ``nvidia-ncore``). Nó làm
phần hình học khó: camera mắt cá Mei → F-theta 120° của NVIDIA (``rectify120``, cái mô hình
multiview đã học) hoặc F-theta đầy đủ, mask thân xe, LiDAR. Stage lấy chuỗi từ manifest, đoạn
khung và camera từ split; thư mục gốc từ ``raw_source.json`` mà ingest KITTI-360 ghi, hoặc biến
``D2S_KITTI360_ROOT``.

Hiện chỉ có đường KITTI-360 (như bản Fisheye Fusion Lab); dataset khác bị khoá kèm lý do.

File này chứa:
- ``PrepNcoreParams``: tham số.
- ``raw_kitti360_dir``: thư mục KITTI-360 gốc của một cảnh.
- ``build_command``: câu lệnh converter (tách riêng để test không cần NuRec).
- ``PrepNcoreStage``: stage đăng ký với engine; kết quả là ``clip.json`` trỏ tới file NCore.
"""

import json
import os
from pathlib import Path
from typing import ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict

from drive2sim.core.schema import Manifest, Split
from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.external import nurec
from drive2sim.ingest.ego_masks import snapshot_masks
from drive2sim.stages.commands import LOG_FILE, run_logged

RAW_SOURCE_FILE = "raw_source.json"
INFOS_FILE = "official_infos.json"
LIDAR_TO_POSE_KEY = "LIDAR_TO_POSE"  # khớp ``LIDAR_TO_POSE_KEY`` của converter
RAW_ROOT_ENV = "D2S_KITTI360_ROOT"
CLIP_FILE = "clip.json"
ROSA_META = "ImageSets-rosa-6class"
# camera_id → khoá ``CAM_*`` của pickle ROSA mà converter đọc (``CAMERAS`` của converter)
INFO_KEYS = {
    "image_00": "CAM_FRONT",
    "image_01": "CAM_FRONT_RIGHT",
    "image_02": "CAM_BACK_RIGHT",
    "image_03": "CAM_BACK_LEFT",
}


class PrepNcoreParams(BaseModel):
    """Tham số của ``prep.ncore``.

    Attributes:
        fisheye_model: ``rectify120``: camera mắt cá resample về camera F-theta 120° của NVIDIA
            (mô hình ``pa-multiview`` học trên loại này); ``ftheta``: giữ cả vòng mắt cá.
        lidar: Ghi LiDAR vào clip (cảnh không có LiDAR thì tự bỏ).
        rig_frame: ``pose`` (mặc định): hệ rig lấy trục của hệ pose GPS/IMU của KITTI-360 (nằm
            ngang theo thân xe) và world giữ trục lên của KITTI, nên ``+z`` của clip là phương
            thẳng đứng. ``camera``: hệ rig theo trục camera ``image_00`` (cách cũ, trước 0.3.0):
            camera chúc xuống khoảng 5° nên ``+z`` của world nghiêng theo, và Reality View của
            NuRec (``ncore_render_chase.py`` coi ``+z`` là trục lên) bị nghiêng 4–8°.
    """

    model_config = ConfigDict(extra="forbid")

    fisheye_model: Literal["rectify120", "ftheta"] = "rectify120"
    lidar: bool = True
    rig_frame: Literal["pose", "camera"] = "pose"


def has_rosa_metadata(raw_dir: Path) -> bool:
    """Thư mục có metadata ROSA (``ImageSets-rosa-6class/``) mà converter gốc đọc không."""
    return (raw_dir / ROSA_META).is_dir()


def official_camera_infos(raw_dir: Path) -> dict[str, dict]:
    """Thông tin camera cho converter, dựng từ calib chính thức thay cho pickle ROSA.

    ``lidar2cam`` là nghịch đảo extrinsics camera → Velodyne của ingest (``rig_extrinsics``: đã
    gồm ``R_rect`` cho hai camera pinhole, trục OpenCV), nên cùng hình học với cảnh đã ingest.
    ``camera_intrinsic`` của pinhole lấy từ ``P_rect``; của mắt cá là ``[[gamma1, 0, u0],
    [0, gamma2, v0], [0, 0, 1]]`` với ``distortion_coefficients = [k1, k2, p1, p2, xi]`` (Mei gốc).

    Args:
        raw_dir: Thư mục KITTI-360 có ``calibration/``.

    Returns:
        ``{"CAM_FRONT": {...}, ...}`` theo ``INFO_KEYS`` và ``LIDAR_TO_POSE`` (Velodyne → hệ pose
        GPS/IMU, 4×4), dạng JSON được.
    """
    from drive2sim.ingest import kitti360 as ingest

    calib = ingest.read_calibration(raw_dir)
    extrinsics = ingest.rig_extrinsics(calib)
    infos = {}
    for camera, key in INFO_KEYS.items():
        lidar_to_camera = ingest._inverse(extrinsics[camera])  # noqa: SLF001
        if camera in ingest.PINHOLE_CAMERAS:
            p = calib.projection[camera]
            intrinsic = [p[0][:3], p[1][:3], [0.0, 0.0, 1.0]]
            distortion = [0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            mei = calib.mei[camera]
            intrinsic = [
                [mei["gamma1"], 0.0, mei["u0"]],
                [0.0, mei["gamma2"], mei["v0"]],
                [0.0, 0.0, 1.0],
            ]
            distortion = [mei["k1"], mei["k2"], mei["p1"], mei["p2"], mei["xi"]]
        infos[key] = {
            "lidar2cam": [list(row) for row in lidar_to_camera],
            "camera_intrinsic": intrinsic,
            "distortion_coefficients": distortion,
        }
    # Velodyne → hệ pose GPS/IMU: converter lấy trục rig nằm ngang từ đây (``rig_frame=pose``)
    infos[LIDAR_TO_POSE_KEY] = [list(row) for row in ingest.T_velo_pose(calib)]
    return infos


def raw_kitti360_dir(scene_root: Path) -> Path:
    """Thư mục KITTI-360 gốc của cảnh: ``raw_source.json`` của cảnh, rồi ``D2S_KITTI360_ROOT``.

    Thư mục dùng được khi có ``data_poses.zip`` và hoặc metadata ROSA hoặc calib chính thức
    (``calibration/perspective.txt``, ``official_camera_infos`` thay metadata ROSA).

    Raises:
        RuntimeError: Nếu không biết thư mục gốc, hoặc thư mục thiếu cả hai nguồn calib.
    """
    candidates = []
    record = scene_root / RAW_SOURCE_FILE
    if record.is_file():
        candidates.append(Path(json.loads(record.read_text(encoding="utf-8"))["raw_dir"]))
    if os.environ.get(RAW_ROOT_ENV):
        candidates.append(Path(os.environ[RAW_ROOT_ENV]).expanduser())
    for path in candidates:
        has_calibration = (path / "calibration" / "perspective.txt").is_file()
        if (has_rosa_metadata(path) or has_calibration) and (path / "data_poses.zip").is_file():
            return path
    tried = ", ".join(str(p) for p in candidates) or "chưa có"
    raise RuntimeError(
        "không tìm thấy dữ liệu KITTI-360 gốc (có data_poses.zip và ImageSets-rosa-6class/ hoặc "
        "calibration/perspective.txt) mà "
        f"converter NCore cần; đã thử: {tried}. Ingest lại cảnh (ghi {RAW_SOURCE_FILE}) hoặc "
        f"đặt {RAW_ROOT_ENV}"
    )


def missing_raw_files(raw_dir: Path, sequence: str, cameras: list[str], lidar: bool) -> list[str]:
    """Các archive của ``sequence`` mà converter sẽ mở nhưng không có trong ``raw_dir``."""
    needed = [f"data_2d_raw/{sequence}_{camera}.tar" for camera in cameras]
    if lidar:
        needed.append(f"data_3d_raw/{sequence}.tar")
    return [name for name in needed if not (raw_dir / name).is_file()]


def build_command(
    raw_dir: Path,
    out_dir: Path,
    sequence: str,
    start: int,
    frames: int,
    cameras: list[str],
    params: PrepNcoreParams,
    sequence_id: str,
    ego_masks_dir: Optional[Path] = None,
    infos: Optional[Path] = None,
) -> list[str]:
    """Câu lệnh ``kitti360_to_ncore.py`` bằng Python của môi trường NuRec.

    ``infos`` là ``official_infos.json`` (``official_camera_infos``): converter đọc thông tin
    camera và liệt kê khung từ đó, không cần metadata ROSA.
    """
    command = [
        str(nurec.nurec_python()), "-u", str(nurec.TOOLS_DIR / "kitti360_to_ncore.py"),
        "--data", str(raw_dir), "--out", str(out_dir), "--sequence", sequence,
        "--start", str(start), "--frames", str(frames), "--cameras", ",".join(cameras),
        "--sequence-id", sequence_id, "--fisheye-model", params.fisheye_model,
        "--rig-frame", params.rig_frame,
    ]  # fmt: skip
    if ego_masks_dir is not None:
        command += ["--ego-masks", str(ego_masks_dir)]
    if infos is not None:
        command += ["--infos", str(infos)]
    if not params.lidar:
        command.append("--no-lidar")
    return command


@register_stage("prep.ncore")
class PrepNcoreStage(Stage):
    """Chuyển đoạn khung của split sang clip NCore V4 (Instant NuRec đọc)."""

    # 0.3.0: rig nằm ngang theo hệ pose GPS/IMU (``rig_frame``); clip cũ có world nghiêng
    # 0.3.2: pose sensor->rig, rig->world ghi float32 như NCore mẫu của NVIDIA; NuRec đầy đủ
    # lỗi với clip float64 (``train.nurec_full``), Instant NuRec đọc được cả hai
    version: ClassVar[str] = "0.3.2"
    cacheable: ClassVar[bool] = True
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {"scene": "scene", "split": "split"}
    outputs: ClassVar[dict[str, str]] = {"clip": "ncore_clip"}
    Params: ClassVar[type[BaseModel]] = PrepNcoreParams

    @classmethod
    def unavailable_reason(
        cls, manifest: Manifest, split: Optional[Split] = None
    ) -> Optional[str]:
        """Chỉ cảnh KITTI-360 có đường chuyển sang NCore."""
        if manifest.source.dataset != "kitti360":
            return "chuyển sang NCore cho Instant NuRec hiện chỉ có với cảnh KITTI-360"
        if split is not None and not set(split.cameras) & set(nurec.SENSORS):
            return "split không có camera KITTI-360 nào (image_00..image_03)"
        return None

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Chạy converter; ghi ``clip.json`` (file NCore, khung, camera) vào thư mục stage.

        Returns:
            ``{"clip": <thư mục stage>}``.

        Raises:
            RuntimeError: Thiếu dữ liệu gốc, môi trường NuRec, hoặc converter không ghi clip.
        """
        assert isinstance(params, PrepNcoreParams)
        python = nurec.nurec_python()
        if not python.is_file():
            raise RuntimeError(
                f"chưa cài Instant NuRec ({python} không có): bash envs/install_nurec.sh hoặc "
                "nút cài trên trang Chạy mới"
            )
        raw = raw_kitti360_dir(ctx.scene.root)
        frame_ids = [
            int(line)
            for line in (ctx.scene.root / "frame_ids.txt").read_text().split()
            if line.strip()
        ]
        first, last = ctx.split.frame_range
        wanted = frame_ids[first : last + 1]
        cameras = [c for c in ctx.split.cameras if c in nurec.SENSORS]
        manifest = ctx.scene.manifest
        lidar = params.lidar and bool(manifest.lidars)
        options = params.model_copy(update={"lidar": lidar})
        sequence_id = f"{ctx.scene.scene_id}_{first}_{last}".replace("-", "_")
        missing = missing_raw_files(raw, manifest.source.sequence_id, cameras, lidar)
        if missing:
            raise RuntimeError(
                f"thư mục KITTI-360 gốc {raw} thiếu {len(missing)} file của chuỗi "
                f"{manifest.source.sequence_id}: {', '.join(missing)}. Tải chuỗi này từ Drive "
                "(trang Nguồn, ô Google Drive) vào cùng thư mục rồi chạy lại"
            )
        masks = ctx.output_dir / "ego_masks"
        snapshot_masks(ctx.scene.root, manifest, masks)
        ctx.progress(0.0, f"chuyển {len(wanted)} khung, {len(cameras)} camera sang NCore")
        infos_file = None
        if not has_rosa_metadata(raw):
            # Bộ tải từ cvlibs không có pickle ROSA: dựng thông tin camera từ calib chính thức
            infos_file = ctx.output_dir / INFOS_FILE
            infos_file.write_text(json.dumps(official_camera_infos(raw)), encoding="utf-8")
        run_logged(
            build_command(
                raw, ctx.output_dir, manifest.source.sequence_id, wanted[0], len(wanted),
                cameras, options, sequence_id, masks, infos_file,
            ),
            ctx.output_dir / LOG_FILE,
            should_stop=ctx.should_stop,
        )  # fmt: skip
        clip = ctx.output_dir / f"{sequence_id}.json"
        if not clip.is_file():
            raise RuntimeError(f"converter xong nhưng không có {clip.name}")
        meta = json.loads(clip.read_text(encoding="utf-8"))
        converted = _frame_ids(meta)
        if converted and converted[0] != wanted[0]:
            raise RuntimeError(
                f"clip NCore bắt đầu ở khung {converted[0]}, split bắt đầu ở {wanted[0]}: hệ toạ "
                "độ sẽ lệch; chọn split có đoạn khung liền nhau"
            )
        (ctx.output_dir / CLIP_FILE).write_text(
            json.dumps(
                {
                    "clip": clip.name,
                    "frame_ids": converted or wanted,
                    "scene_frame_ids": wanted,
                    "scene_frames": [first, last],
                    "sensors": {c: nurec.SENSORS[c] for c in cameras},
                    "fisheye_model": params.fisheye_model,
                    "lidar": lidar,
                },
                indent=2,
            )
            + "\n"
        )
        return {"clip": ctx.output_dir}


def _frame_ids(meta: dict) -> list[int]:
    """Số khung gốc converter ghi trong metadata của clip (``generic_meta_data.frame_ids``)."""
    found: list[int] = []

    def walk(value: object) -> None:
        if found:
            return
        if isinstance(value, dict):
            ids = value.get("frame_ids")
            if isinstance(ids, list) and all(isinstance(i, int) for i in ids):
                found.extend(ids)
                return
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(meta)
    return found
