"""Stage ``export.preview``: xuất gói xem trước để xem cảnh trong trình duyệt bằng Spark.

Stage này chạy ``drive2sim/recon/tools/export_preview.py`` trên ``checkpoint_final.pth`` của
stage train và ghi gói theo CONTRACTS mục 7: ``background.spz``, ``actors/<track_id>.spz``,
``actor_poses.json``, người (``humans/``, ``human_bones.bin``, ``human_poses.json``), trời
(``sky_cube.jpg``), mốc thời gian (``timeline.json``), nền theo thời gian của PVG
(``temporal/``), ``preview.json``. Studio mở gói ở trang xem 3D, phát lại xe theo khung; máy xem
chỉ cần WebGL2, không cần GPU CUDA (ARCHITECTURE mục 2.13). Server sensorsim dùng cùng gói để đưa
cảnh vào CARLA (``sensorsim --package``, docs/drive2sim/SIM_PACKAGE.md).

File này chứa:
- ``ExportPreviewParams``: tham số của stage.
- ``build_command``: dựng câu lệnh export; tách riêng để test được trên máy không có GPU.
- ``ExportPreviewStage``: stage đăng ký với engine.

Nằm trong danh sách stage mặc định của OmniRe và Street GS (sau ``export.ply_world``); run tạo
trước đó, hoặc approach khác, thì thêm vào bằng ``d2s export preview <run_id>`` hoặc nút trên
Studio. Chưa chạy thật: cần checkpoint thật và PyTorch.
"""

import json
import sys
from pathlib import Path
from typing import ClassVar, Optional

from pydantic import BaseModel, ConfigDict, Field

from drive2sim.core import files
from drive2sim.core.schema import Manifest, Preview
from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.engine.workdir import Workdir
from drive2sim.stages.commands import LOG_FILE, copy_cameras, run_logged
from drive2sim.stages.train.drivestudio import FINAL_CHECKPOINT

PREVIEW_FILE = "preview.json"
CAMERAS_FILE = "cameras.json"
FISHEYE_COEFFS = ("k1", "k2", "k3", "k4")


class ExportPreviewParams(BaseModel):
    """Tham số của stage ``export.preview``.

    Attributes:
        min_opacity: Bỏ các Gaussian có độ mờ đục nhỏ hơn giá trị này, cho file nhỏ hơn.
    """

    model_config = ConfigDict(extra="forbid")

    min_opacity: float = Field(default=0.005, ge=0, le=1)


def build_command(
    params: ExportPreviewParams,
    model_dir: Path,
    output_dir: Path,
    source_run: str,
    scene_dir: Optional[Path] = None,
) -> list[str]:
    """Dựng câu lệnh ``python -m drive2sim.recon.tools.export_preview``.

    Args:
        params: Tham số đã kiểm tra.
        model_dir: Thư mục kết quả của stage train, chứa ``checkpoint_final.pth``.
        output_dir: Thư mục kết quả của stage này.
        source_run: Thư mục run, tương đối với thư mục làm việc; ghi vào ``preview.json``.
        scene_dir: Thư mục ``data/<cảnh>/`` để đọc ``timestamps.txt`` cho ``timeline.json``;
            ``None`` là không ghi mốc thời gian.

    Returns:
        Câu lệnh dạng danh sách.
    """
    return [
        sys.executable,
        "-m",
        "drive2sim.recon.tools.export_preview",
        "--ckpt",
        str(model_dir / FINAL_CHECKPOINT),
        "--out",
        str(output_dir),
        "--source_run",
        source_run,
        "--min_opacity",
        str(params.min_opacity),
    ] + (["--scene_dir", str(scene_dir)] if scene_dir is not None else [])


def add_lens(cameras_path: Path, manifest: Manifest, scene_dir: Path) -> None:
    """Ghi mô hình ống kính và hệ số méo của từng camera vào ``cameras.json`` của gói.

    ``cameras.json`` do ``train.py`` ghi chỉ có ``K`` và pose; dựng ``scene.usdz`` cho CARLA từ gói
    (``drive2sim/sim/carla_package.py``) cần thêm ống kính như ``CameraSpec`` của renderer:
    ``model`` theo manifest; camera mắt cá thêm ``distortion`` = ``k1..k4`` từ
    ``intrinsics/<chỉ số>.txt`` (8 số ``fx fy cx cy k1 k2 k3 k4``, chỉ số là vị trí camera trong
    ``manifest.cameras``, như loader chuẩn). Hệ số không có đơn vị nên đúng cả khi ảnh train đã co;
    ``K`` giữ nguyên của ``cameras.json`` (kích thước đã train). Camera không có trong manifest
    giữ nguyên.

    Args:
        cameras_path: ``cameras.json`` đã chép vào thư mục gói; không có file thì bỏ qua.
        manifest: Manifest của cảnh.
        scene_dir: Thư mục ``data/<cảnh>/`` để đọc ``intrinsics/``.

    Raises:
        ValueError: Nếu file intrinsics của camera mắt cá không đủ 8 số.
    """
    if not cameras_path.is_file():
        return
    data = json.loads(cameras_path.read_text(encoding="utf-8"))
    index = {camera.camera_id: (i, camera) for i, camera in enumerate(manifest.cameras)}
    for camera in data.get("cameras", []):
        found = index.get(camera.get("name"))
        if found is None:
            continue
        position, spec = found
        camera["model"] = spec.model
        if spec.model == "opencv_fisheye":
            path = scene_dir / "intrinsics" / f"{position}.txt"
            values = [float(v) for v in path.read_text(encoding="utf-8").split()]
            if len(values) != 8:
                raise ValueError(f"{path}: cần 8 số fx fy cx cy k1 k2 k3 k4, có {len(values)}")
            camera["distortion"] = dict(zip(FISHEYE_COEFFS, values[4:]))
    cameras_path.write_text(json.dumps(data), encoding="utf-8")


@register_stage("export.preview")
class ExportPreviewStage(Stage):
    """Xuất checkpoint cuối của run ra gói xem trước cho Spark."""

    version: ClassVar[str] = "0.3.1"
    cacheable: ClassVar[bool] = False
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {"model": "model"}
    outputs: ClassVar[dict[str, str]] = {"preview": "preview"}
    Params: ClassVar[type[BaseModel]] = ExportPreviewParams

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Chạy ``export_preview.py`` rồi kiểm tra ``preview.json`` đúng schema.

        Args:
            ctx: Ngữ cảnh do engine tạo.
            inputs: ``{"model": <thư mục train>}``.
            params: ``ExportPreviewParams`` đã kiểm tra.

        Returns:
            ``{"preview": <thư mục stage>}``.

        Raises:
            RuntimeError: Nếu lệnh lỗi hoặc không ghi ra ``preview.json`` và file nền.
        """
        assert isinstance(params, ExportPreviewParams)
        run_dir = ctx.output_dir.parents[2]  # <run>/d2s/stages/export.preview
        source_run = Path(*run_dir.parts[-4:]).as_posix()  # runs/<cảnh>/<approach>/<run_id>
        # Thư mục cảnh thật trong data/, không dùng ctx.scene.root (có thể là cảnh ảo của run).
        scene_dir = Workdir(ctx.workdir).scene_dir(ctx.scene.scene_id)
        command = build_command(params, inputs["model"], ctx.output_dir, source_run, scene_dir)
        run_logged(command, ctx.output_dir / LOG_FILE, should_stop=ctx.should_stop)
        if not (ctx.output_dir / PREVIEW_FILE).is_file():
            raise RuntimeError(f"export_preview.py xong nhưng không có {PREVIEW_FILE}")
        preview = files.load(ctx.output_dir / PREVIEW_FILE, Preview)
        background = f"background.{preview.splat_format}"
        if not (ctx.output_dir / background).is_file():
            raise RuntimeError(f"export_preview.py xong nhưng không có {background}")
        copy_cameras(inputs["model"], ctx.output_dir)
        add_lens(ctx.output_dir / CAMERAS_FILE, ctx.scene.manifest, scene_dir)
        return {"preview": ctx.output_dir}
