"""Stage ``prep.road``: dựng lớp đường của cảnh (``road/``: ``road.json``, ``map.xodr``).

``PrepRoadStage`` chạy ở cấp cảnh (``SceneEnricher.run_stage``, lệnh ``d2s road build``, nút trên
trang Cảnh), không khai báo trong ``approaches/*.yaml``: đường là artifact có cache dùng chung cho
mọi approach, không nằm trong model (docs/drive2sim/ROAD_DATA.md). Đầu vào ``instances`` tuỳ chọn
(ví dụ nhãn tự sinh của ``prep.autolabel``); không truyền thì dùng ``instances/`` của cảnh nếu có.

Kết quả: ``road.json`` (``RoadFile``), ``map.xodr`` (OpenDRIVE 1.4, hệ world của cảnh) và
``report.json`` (kiểm xodr + số đo chất lượng).
"""

import json
from pathlib import Path
from typing import ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from drive2sim.core import files
from drive2sim.core.schema import Manifest, Split
from drive2sim.core.sensors import check_backend_compatible
from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.road import xodr
from drive2sim.road.backends import get_backend
from drive2sim.road.store import REPORT_FILE, ROAD_FILE, XODR_FILE


class PrepRoadParams(BaseModel):
    """Tham số của ``prep.road``.

    Attributes:
        backend: Backend dựng đường (``lidar_traj``).
        step: Khoảng cách giữa hai trạm của đường tham chiếu (m).
        frame_stride: Dùng một khung LiDAR mỗi ``frame_stride`` khung.
        default_lane_width: Bề rộng làn khi không đo được (m).
        driving_side: Luật đi bên phải hay trái.
    """

    model_config = ConfigDict(extra="forbid")
    backend: Literal["lidar_traj"] = "lidar_traj"
    step: float = Field(default=2.0, gt=0.2, le=10.0)
    frame_stride: int = Field(default=1, ge=1)
    default_lane_width: float = Field(default=3.5, ge=2.0, le=5.0)
    driving_side: Literal["right", "left"] = "right"
    assume_opposite_lane: bool = False


@register_stage("prep.road")
class PrepRoadStage(Stage):
    """Dựng ``road/`` của một cảnh bằng backend đã chọn."""

    version: ClassVar[str] = "0.1.0"
    cacheable: ClassVar[bool] = True
    inputs: ClassVar[dict[str, str]] = {
        "scene": "scene",
        "instances": "instances",
        "depth": "points_init",
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"instances", "depth"})
    outputs: ClassVar[dict[str, str]] = {"road": "road"}
    Params: ClassVar[type[BaseModel]] = PrepRoadParams

    @classmethod
    def unavailable_reason(
        cls, manifest: Manifest, split: Optional[Split] = None
    ) -> Optional[str]:
        """Cảnh cần ít nhất hai khung để có quỹ đạo."""
        if manifest.timeline.num_frames < 2:
            return "cảnh cần ít nhất hai khung để dựng đường từ quỹ đạo"
        return None

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Dựng đường, ghi ``road.json``, ``map.xodr``, ``report.json``.

        Raises:
            ValueError: Backend không hợp với cảm biến của cảnh, hoặc ``map.xodr`` không hợp lệ.
        """
        assert isinstance(params, PrepRoadParams)
        backend = get_backend(params.backend)
        reason = check_backend_compatible(backend.capabilities, ctx.scene.manifest)
        if reason:
            raise ValueError(reason)
        instances_dir: Optional[Path] = None
        source = "none"
        if "instances" in inputs:
            instances_dir, source = Path(inputs["instances"]), "artifact"
            if not (instances_dir / "instances_info.json").is_file():
                nested = instances_dir / "instances"
                instances_dir = nested if nested.is_dir() else instances_dir
        elif (ctx.scene.root / "instances" / "instances_info.json").is_file():
            instances_dir, source = ctx.scene.root / "instances", "scene"
        backend_params = params.model_dump(exclude={"backend"})
        road = backend.build(
            ctx.scene.scene_id,
            ctx.scene.root,
            ctx.scene.manifest,
            instances_dir,
            source,
            backend_params,
            self.version,
            ctx.progress,
            inputs.get("depth"),
        )
        text = xodr.build_xodr(road)
        validation = xodr.validate_xodr(text)
        road.validation = validation
        road.quality.planview_max_error_m = round(xodr.planview_error(road.reference_line), 4)
        if not validation.valid:
            raise ValueError(f"map.xodr không hợp lệ: {'; '.join(validation.errors[:5])}")
        out = ctx.output_dir
        files.dump(road, out / ROAD_FILE)
        (out / XODR_FILE).write_text(text, encoding="utf-8")
        report = {
            "scene_id": road.scene_id,
            "backend": params.backend,
            "validation": validation.model_dump(mode="json"),
            "quality": road.quality.model_dump(mode="json"),
            "provenance": road.provenance.model_dump(mode="json"),
        }
        (out / REPORT_FILE).write_text(json.dumps(report, indent=2), encoding="utf-8")
        ctx.progress(1.0, "đã dựng đường")
        return {"road": out}
