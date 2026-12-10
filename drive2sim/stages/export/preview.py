"""Stage ``export.preview``: xuất gói xem trước để xem cảnh trong trình duyệt bằng Spark.

Stage này chạy ``drive2sim/recon/tools/export_preview.py`` trên ``checkpoint_final.pth`` của
stage train và ghi gói theo CONTRACTS mục 7: ``background.spz``, ``actors/<track_id>.spz``,
``actor_poses.json``, người (``humans/``, ``human_bones.bin``, ``human_poses.json``), trời
(``sky_cube.jpg``), mốc thời gian (``timeline.json``), nền theo thời gian của PVG
(``temporal/``), ``preview.json``, và bản đồ làn quanh quỹ đạo (``map_lanes.json``) khi cảnh
có HD map. Studio mở gói ở trang xem 3D, phát lại xe theo khung; máy xem
chỉ cần WebGL2, không cần GPU CUDA (ARCHITECTURE mục 2.13). Server sensorsim dùng cùng gói để đưa
cảnh vào CARLA (``sensorsim --package``, docs/drive2sim/SIM_PACKAGE.md).

File này chứa:
- ``ExportPreviewParams``: tham số của stage.
- ``build_command``: dựng câu lệnh export; tách riêng để test được trên máy không có GPU.
- ``add_lens``, ``add_road_map``: ghi thêm ống kính vào ``cameras.json`` và bản đồ làn vào gói.
- ``ExportPreviewStage``: stage đăng ký với engine.

Nằm trong danh sách stage mặc định của OmniRe và Street GS (sau ``export.ply_world``); run tạo
trước đó, hoặc approach khác, thì thêm vào bằng ``d2s export preview <run_id>`` hoặc nút trên
Studio. Chưa chạy thật: cần checkpoint thật và PyTorch.
"""

import json
import sys
from pathlib import Path
from typing import ClassVar, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

from drive2sim.core import files
from drive2sim.core.schema import Manifest, Preview
from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.engine.workdir import Workdir
from drive2sim.sim.road_map import DEFAULT_RADIUS_M, PACKAGE_MAP_FILE, package_road_map
from drive2sim.stages.commands import LOG_FILE, copy_cameras, run_logged
from drive2sim.stages.train.drivestudio import FINAL_CHECKPOINT

PREVIEW_FILE = "preview.json"
CAMERAS_FILE = "cameras.json"
FISHEYE_COEFFS = ("k1", "k2", "k3", "k4")


class ExportPreviewParams(BaseModel):
    """Tham số của stage ``export.preview``.

    Attributes:
        min_opacity: Bỏ các Gaussian có độ mờ đục nhỏ hơn giá trị này, cho file nhỏ hơn.
        map_radius: Giữ làn của HD map cách quỹ đạo camera không quá chừng này mét
            (``map_lanes.json``); ảnh dựng lại chỉ đúng gần chỗ camera đã đi qua.
    """

    model_config = ConfigDict(extra="forbid")

    min_opacity: float = Field(default=0.005, ge=0, le=1)
    map_radius: float = Field(default=DEFAULT_RADIUS_M, gt=0)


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


def add_road_map(
    output_dir: Path, model_dir: Path, scene_dir: Path, dataset: str, radius: float
) -> Optional[dict]:
    """Ghi ``map_lanes.json`` vào gói khi cảnh có HD map (``map/lanes.json``, CONTRACTS mục 2.3).

    Bản đồ của cảnh được đổi sang hệ world của run (gốc là xe ở ``data.start_timestep`` trong
    ``config.yaml`` của stage train) và cắt quanh vị trí camera trong ``cameras.json`` của gói
    (``drive2sim/sim/road_map.py``). Server dựng ``map.xodr`` cho CARLA từ file này.

    Args:
        output_dir: Thư mục gói (đã có ``cameras.json``).
        model_dir: Thư mục stage train (có ``config.yaml``).
        scene_dir: Thư mục ``data/<cảnh>/``.
        dataset: ``manifest.source.dataset`` của cảnh.
        radius: Bán kính cắt (m).

    Returns:
        ``{"lanes", "connectors"}`` khi đã ghi, ``None`` khi cảnh không có bản đồ, gói không có
        ``cameras.json`` hoặc không có làn nào gần quỹ đạo.
    """
    cameras_path = output_dir / CAMERAS_FILE
    if not cameras_path.is_file() or not (scene_dir / "map" / "lanes.json").is_file():
        return None
    config_path = model_dir / "config.yaml"
    config = (
        yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    )
    start = int(((config or {}).get("data") or {}).get("start_timestep", 0))
    trajectory = [
        [pose[3], pose[7]]
        for camera in json.loads(cameras_path.read_text(encoding="utf-8")).get("cameras", [])
        for pose in camera.get("c2w", [])
    ]
    road_map = package_road_map(scene_dir, dataset, start, trajectory, radius)
    if road_map is None:
        return None
    files.dump(road_map, output_dir / PACKAGE_MAP_FILE)
    return {"lanes": len(road_map.lanes), "connectors": len(road_map.connectors)}


@register_stage("export.preview")
class ExportPreviewStage(Stage):
    """Xuất checkpoint cuối của run ra gói xem trước cho Spark."""

    version: ClassVar[str] = "0.3.2"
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
        add_road_map(
            ctx.output_dir,
            inputs["model"],
            scene_dir,
            ctx.scene.manifest.source.dataset,
            params.map_radius,
        )
        return {"preview": ctx.output_dir}
