"""Stage ``prep.autolabel``: gán nhãn box 3D tự động cho cảnh (G3, Tầng 2 làm giàu cảnh).

Chạy một backend trong ``drive2sim/autolabel/backends.py`` (``gt_noise`` để kiểm thử,
``centerpoint`` thật qua ``d2s-worker``), rồi hậu xử lý chung (``autolabel/postprocess.py``):
tracking, đổi lớp theo loader của dataset, ghi ``instances/`` và ``dynamic_masks/``. Kết quả là
artifact loại ``instances`` trong ``cache/`` (stage cấp cảnh, có cache): ``prep.masks_segformer``,
``prep.smpl``, ``train.drivestudio`` nhận nó qua đầu vào tuỳ chọn ``instances``. Trang Cảnh và
``d2s scene prepare`` chạy stage này bằng ``SceneEnricher``; run chọn ``label_source=autolabel``
thì ``resolve`` chèn stage vào đầu danh sách.

Thư mục artifact::

    instances/{instances_info.json, frame_instances.json}
    dynamic_masks/{all,human,vehicle}/<khung>_<camera>.png
    detections_tracked.json   box đã tracking kèm độ tin cậy (lớp chuẩn)
    provenance.json           source=autolabel, backend, version, seed, sensor_summary
    report.json               thống kê + số liệu chấm điểm khi cảnh có box GT

File này chứa ``PrepAutolabelParams``, ``PrepAutolabelStage``.
"""

from pathlib import Path
from typing import ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from drive2sim.autolabel.backends import BackendContext, get_backend
from drive2sim.autolabel.postprocess import PINHOLE_MODELS, write_autolabel_artifact
from drive2sim.core.schema import Manifest, Split
from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageCancelledError, StageContext


class PrepAutolabelParams(BaseModel):
    """Tham số của ``prep.autolabel``.

    Attributes:
        backend: Tên backend (``gt_noise``, ``centerpoint``).
        score_threshold: Bỏ box có độ tin cậy thấp hơn.
        classes: Lớp chuẩn cần giữ; rỗng là mọi lớp động.
        seed: Hạt giống ngẫu nhiên (tất định).
        num_sweeps: Số sweep LiDAR gộp cho detector (CenterPoint nuScenes dùng 10).
        min_hits: Số box tối thiểu của một track.
        max_age: Số khung tối đa track sống khi mất box.
        max_range_m: Bán kính quanh xe khi chấm điểm (m); ``None`` không lọc.
        noise_pos_m: (gt_noise) độ lệch chuẩn nhiễu vị trí.
        noise_yaw_rad: (gt_noise) độ lệch chuẩn nhiễu yaw.
        noise_size_m: (gt_noise) độ lệch chuẩn nhiễu kích thước.
        drop_rate: (gt_noise) tỉ lệ bỏ box.
    """

    model_config = ConfigDict(extra="forbid")

    backend: str = "centerpoint"
    camera_id: Optional[str] = None
    tracker: Literal["simpletrack", "greedy"] = "simpletrack"
    score_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    classes: list[str] = []
    seed: int = 0
    num_sweeps: int = Field(default=10, ge=1, le=20)
    min_hits: int = Field(default=3, ge=1)
    max_age: int = Field(default=3, ge=0)
    max_range_m: Optional[float] = 50.0
    noise_pos_m: float = Field(default=0.15, ge=0.0)
    noise_yaw_rad: float = Field(default=0.03, ge=0.0)
    noise_size_m: float = Field(default=0.05, ge=0.0)
    drop_rate: float = Field(default=0.1, ge=0.0, le=1.0)


def _eval_cameras(backend: object, manifest: Manifest, values: dict) -> Optional[list[str]]:
    """Camera mà backend chỉ camera dùng (để chấm GT trong vùng nhìn); ``None`` với backend LiDAR.

    Khớp cách ``camera_worker`` chọn camera: ``camera_id`` nếu có, không thì mọi camera pinhole.
    """
    caps = backend.capabilities  # type: ignore[attr-defined]
    if caps.requires_lidar or not caps.requires_cameras:
        return None
    if values.get("camera_id"):
        return [str(values["camera_id"])]
    return [cam.camera_id for cam in manifest.cameras if cam.model in PINHOLE_MODELS]


@register_stage("prep.autolabel")
class PrepAutolabelStage(Stage):
    """Gán nhãn 3D tự động, ghi artifact ``instances`` vào cache."""

    version: ClassVar[str] = "0.1.0"
    cacheable: ClassVar[bool] = True
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {"scene": "scene"}
    outputs: ClassVar[dict[str, str]] = {"instances": "instances"}
    Params: ClassVar[type[BaseModel]] = PrepAutolabelParams

    @classmethod
    def lidar_used(cls, params: dict[str, object]) -> bool:
        """Dùng LiDAR khi backend cần LiDAR."""
        try:
            return get_backend(str(params.get("backend", ""))).capabilities.requires_lidar
        except ValueError:
            return False

    @classmethod
    def unavailable_reason(
        cls, manifest: Manifest, split: Optional[Split] = None
    ) -> Optional[str]:
        """Không có lý do chung; điều kiện theo backend kiểm trong ``backend_reason``."""
        return None

    @staticmethod
    def backend_reason(
        backend: str, manifest: Manifest, scene_root: Optional[Path] = None
    ) -> Optional[str]:
        """Lý do backend không chạy được trên cảnh (tên lạ, thiếu cảm biến, thiếu GT)."""
        try:
            cls = get_backend(backend)
        except ValueError as error:
            return str(error)
        return cls.unavailable_reason(scene_root, manifest)

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Chạy backend rồi hậu xử lý.

        Raises:
            ValueError: Nếu backend không chạy được trên cảnh.
            StageCancelledError: Nếu người dùng huỷ.
        """
        assert isinstance(params, PrepAutolabelParams)
        reason = self.backend_reason(params.backend, ctx.scene.manifest, ctx.scene.root)
        if reason:
            raise ValueError(reason)
        backend = get_backend(params.backend)
        values = params.model_dump(mode="json")
        bctx = BackendContext(
            scene_root=ctx.scene.root,
            manifest=ctx.scene.manifest,
            output_dir=ctx.output_dir,
            workdir=ctx.workdir,
            job_id=f"{ctx.run_id}/prep.autolabel",
            params=values,
            progress=lambda f, m: ctx.progress(0.8 * f, m),
            should_stop=ctx.should_stop,
        )
        ctx.progress(0.0, f"gán nhãn bằng {params.backend}")
        detections = backend().detect(bctx)
        if ctx.should_stop():
            raise StageCancelledError("người dùng huỷ")
        ctx.progress(0.8, f"tracking {len(detections)} box, ghi instances và mask")
        report = write_autolabel_artifact(
            ctx.scene.root,
            ctx.scene.manifest,
            detections,
            values,
            ctx.output_dir,
            backend.name,
            backend.version,
            eval_cameras=_eval_cameras(backend, ctx.scene.manifest, values),
        )
        metrics = report.get("metrics") or {}
        if isinstance(metrics, dict) and metrics.get("mAP") is not None:
            ctx.log_metric("autolabel_mAP", float(metrics["mAP"]), 0)
        ctx.progress(1.0, f"xong: {report['objects']} vật")
        return {"instances": ctx.output_dir}
