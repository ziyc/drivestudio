"""Stage ``train.nurec_full``: NuRec của NVIDIA train tiếp từ PLY của Instant NuRec (Hybrid).

Luồng chính thức của NVIDIA (docs.nvidia.com/nurec, "Reconstruct an AV Scene with NuRec"): Instant
NuRec dựng nhanh một PLY gộp (``train.nurec``), NuRec dùng PLY đó khởi tạo lớp nền rồi train theo
cảnh. Các bước, đều chạy trong container NuRec (``drive2sim/external/nurec/full.py``):

1. Gom clip NCore của ``prep.ncore`` vào ``data/`` của stage (liên kết file, không chép) để dữ
   liệu phụ ghi cạnh manifest mà không sửa cache của ``prep.ncore``.
2. ``nurec_tools ncore-aux-data``: segmentation, LiDAR theo camera cho các camera của split.
3. ``mode=train`` với preset ``car2sim_6cam``,
   ``+model.layers.background.initialization.path=<scene_nurec.ply của train.nurec>``. Clip có
   LiDAR nhưng không có thông số cấu tạo LiDAR (converter KITTI-360 không ghi) dùng preset tia đo
   được ``car2sim_6cam_unstructured_lidar`` với góc nhìn dọc của Velodyne HDL-64E và tắt mẫu bắn
   tia khi xuất USDZ (``full.model_free_lidar_overrides``); preset ``car2sim_6cam`` dừng ngay
   bước đầu với "lidar model parameters are mandatory" (chạy thật 08/12/2026).

Khung test của split không vào train: sampler ``holdout`` của NuRec loại chúng khỏi train và
``mode=val`` chấm đúng chúng (``full.holdout_overrides``); SSIM, LPIPS được bật. Khung test phải
cách đều trong clip (split ``every_nth_frame:N`` trên đoạn khung liền nhau). Còn khác giao thức của
``eval.ncore`` (vùng chấm, cách tính LPIPS), nên ``eval.nurec_full`` ghi giao thức riêng.
LiDAR của mọi khung vẫn vào train, như các approach DriveStudio.

Kết quả (thư mục ``nurec_run/``): ``artifacts/last.usdz``, ``checkpoints/last.ckpt``,
``config/parsed.yaml``. Không có PLY: chấm và render đi qua lệnh của NuRec (``eval.nurec_full``,
``render.nurec_full_video``).

File này chứa ``NurecFullParams``, ``find_run_dir`` và ``TrainNurecFullStage``.
"""

import json
import time
from pathlib import Path
from typing import ClassVar, Optional

from pydantic import BaseModel, ConfigDict, Field

from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.external.nurec import full
from drive2sim.stages.commands import LOG_FILE, run_logged
from drive2sim.stages.eval.ncore import clip_test_indices
from drive2sim.stages.prep.ncore import CLIP_FILE
from drive2sim.stages.train.nurec import MERGED_PLY, STATS_FILE

LIDAR_ID = "lidar_velodyne"  # tools/kitti360_to_ncore.py
# Góc nhìn dọc của Velodyne HDL-64E (LiDAR của KITTI-360) theo datasheet: +2,0° đến −24,8°. Chưa
# kiểm với tài liệu gốc của KITTI-360. Converter không ghi mô hình LiDAR nên NuRec cần giá trị này.
LIDAR_FOV_VERT_DEG = (-24.8, 2.0)
DATA_DIR = "data"
OUTPUTS_DIR = "outputs"
RUN_LINK = "nurec_run"


class NurecFullParams(BaseModel):
    """Tham số của ``train.nurec_full``.

    Attributes:
        max_epochs: Số epoch (preset NVIDIA: 1 epoch = 30.000 mẫu).
        use_lidar: Đưa LiDAR của clip vào train (``dataset.lidar_ids``).
        val_front_only: Chỉ chấm camera trước như preset NVIDIA; tắt thì chấm mọi camera đã train.
        export_lidar_firing_patterns: Ghi mẫu tia cho LiDAR không có mô hình cảm biến. Tắt chỉ
            khi chủ động xuất cảnh camera; LiDAR vẫn dùng để train (preset tia đo được).
    """

    model_config = ConfigDict(extra="forbid")

    max_epochs: int = Field(default=1, ge=1, le=20)
    use_lidar: bool = True
    val_front_only: bool = False
    export_lidar_firing_patterns: bool = True


def find_run_dir(outputs: Path) -> Optional[Path]:
    """Thư mục run mới nhất NuRec ghi trong ``outputs/`` (có ``artifacts/last.usdz``)."""
    runs = sorted(
        (p.parent.parent for p in outputs.glob("*/artifacts/last.usdz")),
        key=lambda p: p.stat().st_mtime,
    )
    return runs[-1] if runs else None


def link_clip(clip_dir: Path, data_dir: Path, manifest_name: str) -> Path:
    """Liên kết manifest và các shard của clip NCore vào ``data_dir``; trả manifest mới."""
    data_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(manifest_name).stem
    for source in clip_dir.iterdir():
        if source.name == manifest_name or source.name.startswith(stem):
            target = data_dir / source.name
            if not target.exists():
                target.symlink_to(source.resolve())
    return data_dir / manifest_name


@register_stage("train.nurec_full")
class TrainNurecFullStage(Stage):
    """Train NuRec trên clip NCore, khởi tạo từ PLY của Instant NuRec."""

    # 0.2.0: LiDAR không có mô hình cảm biến dùng preset tia đo được (chạy được trên KITTI-360)
    # 0.2.1: KITTI-360 phải tắt export_lidar_firing_patterns tường minh, không tắt lặng lẽ
    version: ClassVar[str] = "0.2.1"
    cacheable: ClassVar[bool] = False
    uses_lidar: ClassVar[bool] = True
    inputs: ClassVar[dict[str, str]] = {"model": "model", "clip": "ncore_clip", "split": "split"}
    outputs: ClassVar[dict[str, str]] = {"model": "model"}
    Params: ClassVar[type[BaseModel]] = NurecFullParams

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Sinh dữ liệu phụ, train NuRec, ghi ``train_stats.json``.

        Returns:
            ``{"model": <thư mục stage>}``.

        Raises:
            RuntimeError: Thiếu môi trường NuRec, không có PLY khởi tạo, hoặc NuRec không ghi
                ``last.usdz``, hoặc nguồn KITTI-360 không đủ mẫu tia LiDAR cho export.
        """
        assert isinstance(params, NurecFullParams)
        clip = json.loads((inputs["clip"] / CLIP_FILE).read_text(encoding="utf-8"))
        # Converter KITTI-360 chỉ ghi điểm có phản hồi, model_element=None. NuRec đòi
        # mẫu tia có cả non-return emissions khi export, nên chặn trước aux-data và train.
        if (
            ctx.scene.manifest.source.dataset == "kitti360"
            and clip.get("lidar")
            and params.use_lidar
            and params.export_lidar_firing_patterns
        ):
            raise RuntimeError(
                "không thể xuất mẫu tia LiDAR từ clip KITTI-360 hiện tại: converter chỉ giữ "
                "điểm có phản hồi, thiếu tia đã phát nhưng không có phản hồi. Cần dữ liệu đủ "
                "mẫu tia hoặc mô hình cảm biến đã xác thực. Nếu chỉ cần cảnh camera, đặt "
                "export_lidar_firing_patterns=false tường minh; artifact sẽ không render "
                "được LiDAR model-free, nhưng LiDAR vẫn dùng để train."
            )
        problems = full.environment_problems()
        if problems:
            raise RuntimeError("thiếu môi trường NuRec: " + "; ".join(problems))
        out = ctx.output_dir
        init_ply = inputs["model"] / MERGED_PLY
        if not init_ply.is_file():
            raise RuntimeError(f"không có PLY khởi tạo của Instant NuRec: {init_ply}")
        cameras = [
            clip["sensors"][c]
            for c in ctx.split.cameras
            if c in clip["sensors"] and c not in ctx.split.test_only_cameras
        ]
        try:
            start, step = full.holdout(
                clip_test_indices(clip, [frame for frame, _ in ctx.split.test]),
                len(clip["frame_ids"]),
            )
        except full.HoldoutError as error:
            raise RuntimeError(str(error)) from None
        manifest = link_clip(inputs["clip"], out / DATA_DIR, clip["clip"])
        log = out / LOG_FILE
        started = time.monotonic()
        ctx.progress(0.02, f"sinh dữ liệu phụ cho {len(cameras)} camera")
        run_logged(
            full.aux_command(manifest, out / DATA_DIR, cameras), log, should_stop=ctx.should_stop
        )
        lidars = [LIDAR_ID] if params.use_lidar and clip.get("lidar") else []
        config, lidar_extra = full.TRAIN_CONFIG, []
        if lidars:
            config = full.TRAIN_CONFIG_MODEL_FREE_LIDAR
            lidar_extra = full.model_free_lidar_overrides(LIDAR_FOV_VERT_DEG)
        ctx.progress(0.1, f"train NuRec {params.max_epochs} epoch, khởi tạo từ Instant NuRec")
        run_logged(
            full.train_command(
                manifest,
                out / OUTPUTS_DIR,
                cameras,
                lidars,
                init_ply,
                params.max_epochs,
                val_cameras=() if params.val_front_only else cameras,
                extra=[
                    *full.holdout_overrides(start, step),
                    *full.metric_overrides(),
                    *lidar_extra,
                ],
                config=config,
            ),
            log,
            should_stop=ctx.should_stop,
        )
        run_dir = find_run_dir(out / OUTPUTS_DIR)
        if run_dir is None:
            raise RuntimeError(f"NuRec không ghi artifacts/last.usdz; xem {log}")
        link = out / RUN_LINK
        link.unlink(missing_ok=True)
        link.symlink_to(run_dir.relative_to(out))
        stats_path = inputs["model"] / STATS_FILE
        stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
        instant_s = float(stats.get("train_time_s") or 0)
        stats.update(
            {
                "train_time_s": round(instant_s + time.monotonic() - started, 1),
                "instant_nurec_time_s": instant_s,
                "optimizer": "nurec",
                "nurec_branch": full.BRANCH,
                "max_epochs": params.max_epochs,
                "cameras": cameras,
                "lidars": lidars,
                "config": config,
                "export_lidar_firing_patterns": params.export_lidar_firing_patterns,
                "runtime": full.container_runtime(),
                "run_dir": run_dir.relative_to(out).as_posix(),
                "holdout": {"start": start, "step": step},
                "test_frames_in_training": False,
            }
        )
        (out / STATS_FILE).write_text(json.dumps(stats, indent=2) + "\n")
        return {"model": out}
