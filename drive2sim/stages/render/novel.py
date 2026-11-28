"""Stage ``render.novel``: render video từ quỹ đạo camera tuỳ ý ở mức năng lực L2.

File này chứa:
- ``NovelParams``: tham số cho một lần render quỹ đạo mới (dời pose từ camera gốc hoặc đọc file
  ``trajectory.json``, đổi mô hình camera, kích thước, đoạn khung, FPS).
- ``build_command``: dựng câu lệnh chạy tiến trình con ``drive2sim.sim.render_video``.
- ``RenderNovelStage``: stage ``render.novel`` có ``keep_outputs = True``; mỗi lần chạy ghi vào
  thư mục con ``<output_dir>/<render_id>/`` gồm ``novel.mp4``, ``trajectory.json``, ``novel.json``
  và ``params.json`` để các lần render trước còn nguyên khi chạy lại.

Gọi qua ``d2s render novel`` hoặc ``POST /api/runs/{run_id}/renders`` (``reset_stage`` rồi
``execute_run``). Xem ARCHITECTURE mục 2.20, CONTRACTS mục 5.1 và 8.1.
"""

import json
import shutil
import sys
from pathlib import Path
from typing import ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from drive2sim.core import files, identifiers
from drive2sim.core.schema import NovelRender
from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.stages.commands import LOG_FILE, run_logged

VIDEO_FILE = "novel.mp4"
TRAJECTORY_FILE = "trajectory.json"
META_FILE = "novel.json"
PARAMS_FILE = "params.json"


class NovelParams(BaseModel):
    """Tham số của stage ``render.novel`` cho một lần render quỹ đạo mới.

    Attributes:
        render_id: Định danh lần render dạng ``YYYYMMDD-HHMMSS-<4 hex>``; bắt buộc khi chạy.
        name: Nhãn ngắn do người dùng đặt để phân biệt các lần render; có thể để trống.
        camera: Định danh camera nguồn trong split (mặc định camera đầu của run).
        shift_right_m: Dời camera sang phải theo trục ``+x`` camera (mét).
        shift_up_m: Dời camera lên trên theo trục ``-y`` camera (mét).
        yaw_deg: Quay ngang quanh trục ``-y`` camera (độ; dương là quay trái).
        pitch_deg: Ngẩng/cúi quanh trục ``+x`` camera (độ; dương là ngẩng lên).
        trajectory_file: Đường dẫn file ``trajectory.json`` tương đối với ``D2S_WORKDIR``.
        model: Mô hình ống kính ảo; ``None`` giữ nguyên mô hình của camera nguồn.
        fov_deg: Góc nhìn ngang (độ) khi đổi mô hình hoặc muốn đổi FOV.
        width: Chiều rộng ảnh đầu ra (pixel); ``None`` giữ nguyên camera nguồn.
        height: Chiều cao ảnh đầu ra (pixel); ``None`` giữ nguyên camera nguồn.
        frames: Đoạn khung ``(đầu, cuối)`` theo chỉ số khung của run, tính cả hai đầu.
        fps: Số khung hình mỗi giây của file ``novel.mp4``.
    """

    model_config = ConfigDict(extra="forbid")

    render_id: str = ""
    name: str = Field("", max_length=80)
    camera: Optional[str] = None
    shift_right_m: float = Field(0.0, ge=-20, le=20)
    shift_up_m: float = Field(0.0, ge=-10, le=10)
    yaw_deg: float = Field(0.0, ge=-180, le=180)
    pitch_deg: float = Field(0.0, ge=-89, le=89)
    trajectory_file: Optional[str] = None
    model: Optional[Literal["opencv_pinhole", "opencv_fisheye", "ftheta"]] = None
    fov_deg: Optional[float] = Field(None, gt=0, le=180)
    width: Optional[int] = Field(None, ge=64, le=3840)
    height: Optional[int] = Field(None, ge=64, le=2160)
    frames: Optional[tuple[int, int]] = None
    fps: float = Field(10.0, gt=0, le=60)


def build_command(run_dir: Path, workdir: Path, params_file: Path, out_dir: Path) -> list[str]:
    """Dựng câu lệnh chạy tiến trình con ``python -u -m drive2sim.sim.render_video``.

    Args:
        run_dir: Thư mục run.
        workdir: Thư mục làm việc (``D2S_WORKDIR``).
        params_file: Đường dẫn file ``params.json`` vừa ghi.
        out_dir: Thư mục ``render.novel/<render_id>/`` nhận video và siêu dữ liệu.

    Returns:
        Câu lệnh dạng danh sách.
    """
    return [
        sys.executable,
        "-u",
        "-m",
        "drive2sim.sim.render_video",
        "--run-dir",
        str(run_dir),
        "--workdir",
        str(workdir),
        "--params",
        str(params_file),
        "--out",
        str(out_dir),
    ]


@register_stage("render.novel")
class RenderNovelStage(Stage):
    """Render video quỹ đạo mới của một run qua ``Renderer`` L2 và giữ lại mọi lần render."""

    version: ClassVar[str] = "0.1.0"
    cacheable: ClassVar[bool] = False
    keep_outputs: ClassVar[bool] = True
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {"model": "model"}
    outputs: ClassVar[dict[str, str]] = {"videos": "videos"}
    Params: ClassVar[type[BaseModel]] = NovelParams

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Chạy ``drive2sim.sim.render_video`` trong tiến trình con cho một ``render_id``.

        Nếu tiến trình con lỗi hoặc bị huỷ, xoá thư mục con ``<render_id>/`` đang ghi dở để danh
        sách render không còn mục hỏng.

        Args:
            ctx: Ngữ cảnh do engine tạo.
            inputs: ``{"model": <thư mục stage train>}``.
            params: ``NovelParams`` đã kiểm tra.

        Returns:
            ``{"videos": ctx.output_dir}``.

        Raises:
            ValueError: Nếu ``render_id`` rỗng hoặc sai định dạng.
            RuntimeError: Nếu tiến trình con lỗi hoặc thiếu ``novel.mp4``, ``trajectory.json``,
                ``novel.json``.
        """
        assert isinstance(params, NovelParams)
        if not params.render_id:
            raise ValueError("thiếu render_id cho stage render.novel")
        identifiers.check_render_id(params.render_id)

        run_dir = ctx.output_dir.parents[2]  # <run>/d2s/stages/render.novel
        render_dir = ctx.output_dir / params.render_id
        render_dir.mkdir(parents=True, exist_ok=True)
        params_file = render_dir / PARAMS_FILE
        params_file.write_text(
            json.dumps(params.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        command = build_command(run_dir, ctx.workdir, params_file, render_dir)
        ctx.progress(0.05, f"đang render quỹ đạo mới ({params.render_id})")
        try:
            run_logged(command, ctx.output_dir / LOG_FILE, should_stop=ctx.should_stop)
            for filename in (VIDEO_FILE, TRAJECTORY_FILE, META_FILE):
                if not (render_dir / filename).is_file():
                    raise RuntimeError(
                        f"render_video.py xong nhưng thiếu {params.render_id}/{filename}"
                    )
            meta = files.load(render_dir / META_FILE, NovelRender)
            ctx.report_peak_vram(int(meta.peak_vram_mb))
        except BaseException:
            shutil.rmtree(render_dir, ignore_errors=True)
            raise
        ctx.progress(1.0, f"đã render xong {params.render_id}")
        return {"videos": ctx.output_dir}
