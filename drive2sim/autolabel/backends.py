"""Backend gán nhãn 3D tự động và bảng backend (G3).

Backend nhận một cảnh chuẩn và trả box 3D từng khung trong world (``Detection``); tracking, đổi
lớp, ghi ``instances/`` và mặt nạ do ``postprocess`` làm chung cho mọi backend. Mỗi backend khai
báo yêu cầu cảm biến bằng ``BackendCapabilities`` (``core/sensors.py``); stage báo
``unavailable_reason`` khi cảnh không đáp ứng.

File này chứa:
- ``BackendContext``: thứ backend cần khi chạy (cảnh, thư mục ghi, tham số, tiến độ, huỷ).
- ``AutoLabelBackend``: interface; ``register_backend``, ``get_backend``, ``backend_names``,
  ``backend_infos``.
- ``GtNoiseBackend`` (``gt_noise``): backend kiểm thử, đọc box GT của cảnh rồi thêm nhiễu pose,
  bỏ ngẫu nhiên box và xoá ID, tất định theo ``seed``. Dùng để thử toàn bộ đường hậu xử lý, tracker
  và chấm điểm trên CPU.
- ``CenterPointBackend`` (``centerpoint``): CenterPoint của OpenPCDet huấn luyện trên nuScenes (10
  lớp), chạy trong môi trường riêng qua ``d2s-worker`` (``drive2sim/autolabel/worker.py``,
  ``envs/install_autolabel.sh``).
- ``autolabel_dir``, ``autolabel_python``: nơi cài môi trường worker.
"""

import json
import os
import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Optional

from drive2sim.autolabel.classes import canonical_class
from drive2sim.autolabel.detection import Detection, matrix_yaw_center, wrap_angle
from drive2sim.core.schema import Manifest
from drive2sim.core.sensors import BackendCapabilities, check_backend_compatible

AUTOLABEL_DIR_ENV = "D2S_AUTOLABEL_DIR"
AUTOLABEL_PYTHON_ENV = "D2S_AUTOLABEL_PYTHON"
AUTOLABEL_CAM_DIR_ENV = "D2S_AUTOLABEL_CAM_DIR"
AUTOLABEL_CAM_PYTHON_ENV = "D2S_AUTOLABEL_CAM_PYTHON"
DETECTIONS_RAW = "detections_raw.json"
WORKER_LOG = "worker.log"
FCOS3D_CONFIG_NAME = "fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_nus-mono3d_finetune.py"
FCOS3D_CKPT_NAME = (
    "fcos3d_r101_caffe_fpn_gn-head_dcn_2x8_1x_nus-mono3d_finetune_20210717_095645-8d806dc2.pth"
)
_PINHOLE_MODELS = frozenset({"opencv_pinhole", "ideal_pinhole"})


def autolabel_dir() -> Path:
    """Đọc thư mục worker từ D2S_AUTOLABEL_DIR hoặc cache mặc định của người dùng."""
    return Path(os.environ.get(AUTOLABEL_DIR_ENV, "~/.cache/drive2sim/autolabel")).expanduser()


def autolabel_python() -> Path:
    """Python của worker: ``D2S_AUTOLABEL_PYTHON`` nếu có, không thì ``<thư mục cài>/.venv``."""
    override = os.environ.get(AUTOLABEL_PYTHON_ENV)
    if override:
        return Path(override).expanduser()
    return autolabel_dir() / ".venv" / "bin" / "python"


def autolabel_cam_dir() -> Path:
    """Đọc thư mục worker chỉ camera (FCOS3D) từ ``D2S_AUTOLABEL_CAM_DIR`` hoặc cache mặc định."""
    return Path(
        os.environ.get(AUTOLABEL_CAM_DIR_ENV, "~/.cache/drive2sim/autolabel_cam")
    ).expanduser()


def autolabel_cam_python() -> Path:
    """Python của worker FCOS3D: ``D2S_AUTOLABEL_CAM_PYTHON`` hoặc ``<thư mục cài>/.venv``."""
    override = os.environ.get(AUTOLABEL_CAM_PYTHON_ENV)
    if override:
        return Path(override).expanduser()
    return autolabel_cam_dir() / ".venv" / "bin" / "python"


@dataclass
class BackendContext:
    """Ngữ cảnh chạy backend.

    Attributes:
        scene_root: Thư mục cảnh chuẩn (có thể là cảnh ảo bằng symlink).
        manifest: Manifest của cảnh.
        output_dir: Thư mục ghi file trung gian (thư mục stage).
        workdir: Thư mục làm việc (gốc đường dẫn của job worker).
        job_id: Định danh việc cho worker.
        params: Tham số stage dạng dict.
        progress: Hàm báo tiến độ ``(fraction, message)``.
        should_stop: Hàm trả ``True`` khi người dùng huỷ.
    """

    scene_root: Path
    manifest: Manifest
    output_dir: Path
    workdir: Path
    job_id: str
    params: dict[str, Any]
    progress: Callable[[float, str], None]
    should_stop: Callable[[], bool]


class AutoLabelBackend(ABC):
    """Interface của một backend gán nhãn 3D.

    Attributes:
        name: Tên trong bảng backend (hiện thẳng trên Studio).
        version: Phiên bản, ghi vào ``provenance.json``.
        description: Mô tả ngắn tiếng Việt.
        capabilities: Yêu cầu cảm biến.
    """

    name: ClassVar[str] = ""
    version: ClassVar[str] = "0.1.0"
    description: ClassVar[str] = ""
    capabilities: ClassVar[BackendCapabilities] = BackendCapabilities(name="")

    @classmethod
    def unavailable_reason(cls, scene_root: Optional[Path], manifest: Manifest) -> Optional[str]:
        """Lý do không chạy được trên cảnh; mặc định kiểm cảm biến theo ``capabilities``."""
        return check_backend_compatible(cls.capabilities, manifest)

    @abstractmethod
    def detect(self, ctx: BackendContext) -> list[Detection]:
        """Trả box 3D từng khung (lớp chuẩn, world của cảnh); ``track_id`` có thể ``None``."""


_BACKENDS: dict[str, type[AutoLabelBackend]] = {}


def register_backend(cls: type[AutoLabelBackend]) -> type[AutoLabelBackend]:
    """Decorator đăng ký backend theo ``cls.name``."""
    _BACKENDS[cls.name] = cls
    return cls


def backend_names() -> list[str]:
    """Tên các backend đã đăng ký."""
    return sorted(_BACKENDS)


def get_backend(name: str) -> type[AutoLabelBackend]:
    """Lớp backend theo tên.

    Raises:
        ValueError: Nếu tên chưa đăng ký.
    """
    if name not in _BACKENDS:
        raise ValueError(f"backend {name!r} chưa có; các backend hiện có: {', '.join(_BACKENDS)}")
    return _BACKENDS[name]


def backend_infos(scene_root: Optional[Path], manifest: Optional[Manifest]) -> list[dict]:
    """Mô tả backend cho Studio/CLI, kèm lý do không chạy được trên cảnh nếu có."""
    out = []
    for name in backend_names():
        cls = _BACKENDS[name]
        caps = cls.capabilities
        out.append(
            {
                "name": name,
                "fixture_only": name == "gt_noise",
                "version": cls.version,
                "description": cls.description,
                "requires_lidar": caps.requires_lidar,
                "requires_cameras": caps.requires_cameras,
                "worker_env": caps.worker_env,
                "unavailable_reason": (
                    cls.unavailable_reason(scene_root, manifest) if manifest else None
                ),
            }
        )
    return out


def _gt_instances(scene_root: Path) -> Path:
    return scene_root / "instances" / "instances_info.json"


@register_backend
class GtNoiseBackend(AutoLabelBackend):
    """Box GT của cảnh + nhiễu, không ID: kiểm thử đường hậu xử lý trên CPU."""

    name: ClassVar[str] = "gt_noise"
    version: ClassVar[str] = "0.1.0"
    description: ClassVar[str] = (
        "Kiểm thử: lấy box GT của cảnh, thêm nhiễu vị trí/góc/kích thước, bỏ ngẫu nhiên box và "
        "xoá ID theo dõi (tất định theo seed). Cần cảnh có box GT."
    )
    capabilities: ClassVar[BackendCapabilities] = BackendCapabilities(name="gt_noise")

    @classmethod
    def unavailable_reason(cls, scene_root: Optional[Path], manifest: Manifest) -> Optional[str]:
        """Cần cảnh có box GT."""
        has_gt = (
            _gt_instances(scene_root).is_file()
            if scene_root is not None
            else manifest.available.cuboids != "none"
        )
        return None if has_gt else "backend gt_noise cần cảnh có box GT (instances/)"

    def detect(self, ctx: BackendContext) -> list[Detection]:
        """Đọc GT, thêm nhiễu Gauss, bỏ box theo ``drop_rate``, xoá ID, xáo thứ tự."""
        rng = random.Random(int(ctx.params.get("seed", 0)))
        pos = float(ctx.params.get("noise_pos_m", 0.15))
        yaw_sigma = float(ctx.params.get("noise_yaw_rad", 0.03))
        size_sigma = float(ctx.params.get("noise_size_m", 0.05))
        drop = float(ctx.params.get("drop_rate", 0.1))
        info = json.loads(_gt_instances(ctx.scene_root).read_text("utf-8"))
        out: list[Detection] = []
        for key in sorted(info, key=str):
            value = info[key]
            name = canonical_class(str(value.get("class_name", "")))
            if name is None:
                continue
            ann = value["frame_annotations"]
            for frame, matrix, size in zip(ann["frame_idx"], ann["obj_to_world"], ann["box_size"]):
                if rng.random() < drop:
                    continue
                yaw, center = matrix_yaw_center(matrix)
                out.append(
                    Detection(
                        frame=int(frame),
                        class_name=name,
                        score=round(rng.uniform(0.4, 1.0), 4),
                        center=(
                            center[0] + rng.gauss(0.0, pos),
                            center[1] + rng.gauss(0.0, pos),
                            center[2] + rng.gauss(0.0, pos / 2),
                        ),
                        size=tuple(  # type: ignore[arg-type]
                            max(0.1, float(s) + rng.gauss(0.0, size_sigma)) for s in size
                        ),
                        yaw=wrap_angle(yaw + rng.gauss(0.0, yaw_sigma)),
                    )
                )
        rng.shuffle(out)
        ctx.progress(1.0, f"gt_noise: {len(out)} box")
        return out


# CenterPoint voxel 0.075 của OpenPCDet trên nuScenes (README model zoo, NDS 66.5).
CENTERPOINT_CONFIG = "tools/cfgs/nuscenes_models/cbgs_voxel0075_res3d_centerpoint.yaml"
CENTERPOINT_CKPT_NAME = "cbgs_voxel0075_centerpoint_nds_6648.pth"
CENTERPOINT_CKPT_URL = "https://drive.google.com/file/d/1XOHAWm1MPkCKr1gqmc3TWi5AYZgPsgxU/view"
# LIDAR_TOP của nuScenes cao khoảng 1,84 m so với mặt đất: điểm của cảm biến khác được dời theo z
# để mặt đất trùng với dữ liệu huấn luyện (core/sensors.shift_points_ground_z).
NUSCENES_GROUND_Z = -1.84


@register_backend
class CenterPointBackend(AutoLabelBackend):
    """CenterPoint (OpenPCDet, nuScenes 10 lớp) chạy qua ``d2s-worker`` trong môi trường riêng."""

    name: ClassVar[str] = "centerpoint"
    version: ClassVar[str] = "0.1.0"
    description: ClassVar[str] = (
        "CenterPoint của OpenPCDet huấn luyện trên nuScenes (10 lớp, có xe đạp, xe máy), đọc "
        "LiDAR của cảnh, gộp nhiều sweep. Cần GPU và môi trường envs/install_autolabel.sh."
    )
    capabilities: ClassVar[BackendCapabilities] = BackendCapabilities(
        name="centerpoint",
        requires_lidar=True,
        supports_sparse_lidar=True,
        expected_ground_z=NUSCENES_GROUND_Z,
        worker_env="autolabel",
    )

    @classmethod
    def unavailable_reason(cls, scene_root: Optional[Path], manifest: Manifest) -> Optional[str]:
        """Kiểm tra cảm biến, Python worker và checkpoint trước khi chạy."""
        reason = super().unavailable_reason(scene_root, manifest)
        if reason:
            return reason
        if not autolabel_python().is_file():
            return "chưa cài Python worker: xem envs/install_autolabel.sh"
        if not (autolabel_dir() / "checkpoints" / CENTERPOINT_CKPT_NAME).is_file():
            return "chưa có checkpoint CenterPoint trong thư mục worker"
        return None

    def detect(self, ctx: BackendContext) -> list[Detection]:
        """Ghi ``job.json``, chạy worker, đọc ``detections_raw.json``.

        Raises:
            RuntimeError: Nếu chưa cài môi trường hoặc worker không trả đúng kết quả.
        """
        from drive2sim.core import files
        from drive2sim.core.schema import SCHEMA_VERSIONS, JobResult, JobSpec
        from drive2sim.stages.commands import run_logged

        python = autolabel_python()
        if not python.exists():
            raise RuntimeError(
                f"chưa có môi trường gán nhãn tự động ({python}): "
                "chạy bash envs/install_autolabel.sh"
            )
        root = ctx.workdir.absolute()
        out = ctx.output_dir.absolute()

        def rel(path: Path) -> str:
            try:
                return path.absolute().relative_to(root).as_posix()
            except ValueError:
                return str(path.absolute())

        job = JobSpec(
            schema_version=SCHEMA_VERSIONS["job"],
            job_id=ctx.job_id,
            kind="stage",
            stage_id="prep.autolabel",
            params={
                **ctx.params,
                "config": CENTERPOINT_CONFIG,
                "checkpoint": str(autolabel_dir() / "checkpoints" / CENTERPOINT_CKPT_NAME),
                "ground_z": NUSCENES_GROUND_Z,
            },
            inputs={"scene": rel(ctx.scene_root)},
            output_dir=rel(out),
            env="autolabel",
        )
        job_path, result_path = out / "job.json", out / "result.json"
        files.dump(job, job_path)
        result_path.unlink(missing_ok=True)
        command = [
            str(python),
            "-m",
            "drive2sim.autolabel.worker",
            "--job",
            str(job_path),
            "--result",
            str(result_path),
        ]
        ctx.progress(0.05, "chạy CenterPoint (worker)")
        run_logged(
            command,
            out / WORKER_LOG,
            env={
                "D2S_WORKDIR": str(root),
                "D2S_OPENPCDET_DIR": os.environ.get(
                    "D2S_OPENPCDET_DIR", str(autolabel_dir() / "OpenPCDet")
                ),
                "PYTHONUNBUFFERED": "1",
            },
            should_stop=ctx.should_stop,
        )
        if not result_path.is_file():
            raise RuntimeError(f"worker CenterPoint không ghi result.json (xem {WORKER_LOG})")
        result = files.load(result_path, JobResult)
        if result.job_id != job.job_id or result.status != "succeeded":
            message = result.error.message if result.error else "không rõ"
            raise RuntimeError(f"worker CenterPoint lỗi: {message}")
        data = json.loads((out / DETECTIONS_RAW).read_text("utf-8"))
        return [Detection.from_json(item) for item in data["detections"]]


@register_backend
class Fcos3dBackend(AutoLabelBackend):
    """FCOS3D (MMDetection3D, nuScenes 10 lớp) chỉ dùng ảnh camera pinhole qua ``d2s-worker``."""

    name: ClassVar[str] = "fcos3d"
    version: ClassVar[str] = "0.1.0"
    description: ClassVar[str] = (
        "FCOS3D (MMDetection3D, nuScenes 10 lớp, có xe đạp và xe máy) dự đoán box 3D chỉ từ ảnh "
        "camera pinhole (không cần LiDAR), khử trùng đa camera rồi tracking chung. Cần GPU và "
        "môi trường worker FCOS3D."
    )
    capabilities: ClassVar[BackendCapabilities] = BackendCapabilities(
        name="fcos3d",
        requires_lidar=False,
        requires_cameras=True,
        worker_env="autolabel_cam",
    )

    @classmethod
    def unavailable_reason(cls, scene_root: Optional[Path], manifest: Manifest) -> Optional[str]:
        """Kiểm tra có camera pinhole, Python worker và checkpoint FCOS3D trước khi chạy."""
        reason = super().unavailable_reason(scene_root, manifest)
        if reason:
            return reason
        if not any(cam.model in _PINHOLE_MODELS for cam in manifest.cameras):
            return "backend fcos3d cần ít nhất một camera pinhole (opencv_pinhole/ideal_pinhole)"
        if not autolabel_cam_python().is_file():
            return "chưa cài Python worker FCOS3D (đặt D2S_AUTOLABEL_CAM_PYTHON hoặc cài mmdet3d)"
        ckpt = autolabel_cam_dir() / "checkpoints" / FCOS3D_CKPT_NAME
        if not ckpt.is_file():
            return f"chưa có checkpoint FCOS3D ({ckpt.name}) trong thư mục worker"
        if not (autolabel_cam_dir() / "configs" / FCOS3D_CONFIG_NAME).is_file():
            return "chưa có config FCOS3D cùng các file _base_ của MMDetection3D 1.4.0"
        return None

    def detect(self, ctx: BackendContext) -> list[Detection]:
        """Ghi ``job.json``, chạy ``camera_worker``, đọc ``detections_raw.json``.

        Raises:
            RuntimeError: Nếu chưa cài môi trường hoặc worker không trả đúng kết quả.
        """
        from drive2sim.core import files
        from drive2sim.core.schema import SCHEMA_VERSIONS, JobResult, JobSpec
        from drive2sim.stages.commands import run_logged

        python = autolabel_cam_python()
        if not python.exists():
            raise RuntimeError(
                f"chưa có môi trường worker FCOS3D ({python}): "
                "cài mmdet3d rồi đặt D2S_AUTOLABEL_CAM_PYTHON"
            )
        root = ctx.workdir.absolute()
        out = ctx.output_dir.absolute()

        def rel(path: Path) -> str:
            try:
                return path.absolute().relative_to(root).as_posix()
            except ValueError:
                return str(path.absolute())

        cam_dir = autolabel_cam_dir()
        job = JobSpec(
            schema_version=SCHEMA_VERSIONS["job"],
            job_id=ctx.job_id,
            kind="stage",
            stage_id="prep.autolabel",
            params={
                **ctx.params,
                "config": str(cam_dir / "configs" / FCOS3D_CONFIG_NAME),
                "checkpoint": str(cam_dir / "checkpoints" / FCOS3D_CKPT_NAME),
            },
            inputs={"scene": rel(ctx.scene_root)},
            output_dir=rel(out),
            env="autolabel_cam",
        )
        job_path, result_path = out / "job.json", out / "result.json"
        files.dump(job, job_path)
        result_path.unlink(missing_ok=True)
        command = [
            str(python),
            "-m",
            "drive2sim.autolabel.camera_worker",
            "--job",
            str(job_path),
            "--result",
            str(result_path),
        ]
        ctx.progress(0.05, "chạy FCOS3D chỉ camera (worker)")
        run_logged(
            command,
            out / WORKER_LOG,
            env={"D2S_WORKDIR": str(root), "PYTHONUNBUFFERED": "1"},
            should_stop=ctx.should_stop,
        )
        if not result_path.is_file():
            raise RuntimeError(f"worker FCOS3D không ghi result.json (xem {WORKER_LOG})")
        result = files.load(result_path, JobResult)
        if result.job_id != job.job_id or result.status != "succeeded":
            message = result.error.message if result.error else "không rõ"
            raise RuntimeError(f"worker FCOS3D lỗi: {message}")
        data = json.loads((out / DETECTIONS_RAW).read_text("utf-8"))
        return [Detection.from_json(item) for item in data["detections"]]
