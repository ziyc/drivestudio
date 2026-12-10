"""Stage ``render.nurec_full_video``: video đi dọc đoạn đường từ ``last.usdz`` của NuRec.

Dùng lệnh ``render`` của NuRec (chỉ cần USDZ): mọi khung theo ``frame_step``, các camera đã train,
``--replicate-training-views --export-video``. Ảnh ở ``frames/color/<camera>/``; video NuRec ghi
được chép thành ``<camera>.mp4`` trong thư mục stage nếu tìm thấy.

File này chứa ``NurecFullVideoParams`` và ``RenderNurecFullVideoStage``.
"""

import json
import shutil
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.external.nurec import full
from drive2sim.stages.commands import LOG_FILE, run_logged
from drive2sim.stages.train.nurec import STATS_FILE
from drive2sim.stages.train.nurec_full import RUN_LINK

FRAMES_DIR = "frames"


class NurecFullVideoParams(BaseModel):
    """Tham số của ``render.nurec_full_video``.

    Attributes:
        frame_step: Cứ chừng này khung vẽ một khung.
        image_scale: Tỉ lệ ảnh so với ảnh gốc của camera.
    """

    model_config = ConfigDict(extra="forbid")

    frame_step: int = Field(default=1, ge=1, le=100)
    image_scale: float = Field(default=0.5, gt=0, le=1)


@register_stage("render.nurec_full_video")
class RenderNurecFullVideoStage(Stage):
    """Render video các camera đã train từ USDZ của NuRec."""

    version: ClassVar[str] = "0.1.0"
    cacheable: ClassVar[bool] = False
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {"model": "model"}
    outputs: ClassVar[dict[str, str]] = {"videos": "videos"}
    Params: ClassVar[type[BaseModel]] = NurecFullVideoParams

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Render, chép video về thư mục stage.

        Raises:
            RuntimeError: Không có ``last.usdz``.
        """
        assert isinstance(params, NurecFullVideoParams)
        out = ctx.output_dir
        usdz = (inputs["model"] / RUN_LINK).resolve() / "artifacts" / "last.usdz"
        if not usdz.is_file():
            raise RuntimeError(f"không có {usdz}")
        stats = json.loads((inputs["model"] / STATS_FILE).read_text(encoding="utf-8"))
        cameras = stats.get("cameras") or []
        ctx.progress(0.05, f"NuRec render {len(cameras)} camera")
        run_logged(
            full.render_command(
                usdz, out / FRAMES_DIR, cameras, params.frame_step, params.image_scale
            ),
            out / LOG_FILE,
            should_stop=ctx.should_stop,
        )
        for video in sorted((out / FRAMES_DIR).rglob("*.mp4")):
            shutil.copy2(video, out / f"{video.parent.name}.mp4")
        return {"videos": out}
