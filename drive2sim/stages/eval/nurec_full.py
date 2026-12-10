"""Stage ``eval.nurec_full``: chấm run NuRec bằng ``mode=val`` của chính NuRec.

NuRec ghi ``val/metrics.yaml`` (khoá ``test/psnr``, có thể thêm ``test/ssim``, ``test/lpips``;
bản release/26.10 lồng chúng thành ``aggregated_metrics: {test/psnr: {..., value}}``).
Stage này chép số đó sang ``nurec_metrics.json`` và, khi đủ cả PSNR, SSIM, LPIPS, ghi
``summary.json`` (CONTRACTS mục 6.3) với ``protocol.version = "nurec-val"`` để báo cáo không lẫn
với giao thức ``eval.standard``/``eval.ncore``. Thiếu SSIM hoặc LPIPS thì không ghi
``summary.json`` (không bịa số): Studio hiện run chưa có điểm, PSNR vẫn ở ``nurec_metrics.json``.

Khung chấm là khung test của split, không vào train (holdout, xem ``train.nurec_full``), độ phân
giải gốc. Còn khác ``eval.ncore`` ở vùng chấm (NuRec bỏ tia không hợp lệ; ``eval.ncore`` bỏ thân xe
và vùng mắt cá ngoài góc dùng được) và cách tính LPIPS, nên giao thức ghi riêng. Muốn cùng giao
thức hoàn toàn thì đổi Gaussian của NuRec ra PLY rồi chấm bằng ``eval.ncore`` (chưa làm: cần
USDZ thật để biết định dạng).

File này chứa ``read_metrics``, ``make_summary`` và ``EvalNurecFullStage``.
"""

import json
from pathlib import Path
from typing import ClassVar, Optional

from pydantic import BaseModel, ConfigDict

from drive2sim.core import files
from drive2sim.core.schema import SCHEMA_VERSIONS, EvalProtocol, LpipsSetting, Metrics, Summary
from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.external.nurec import full
from drive2sim.stages.commands import LOG_FILE, run_logged
from drive2sim.stages.eval.standard import SUMMARY_FILE
from drive2sim.stages.train.nurec import STATS_FILE
from drive2sim.stages.train.nurec_full import RUN_LINK

PROTOCOL = "nurec-val"
METRICS_FILE = "nurec_metrics.json"
VAL_DIR = "val_outputs"


class EvalNurecFullParams(BaseModel):
    """``eval.nurec_full`` không có tham số."""

    model_config = ConfigDict(extra="forbid")


def read_metrics(text: str) -> dict[str, float]:
    """Đọc mọi số trong ``metrics.yaml`` của NuRec thành bảng phẳng, khoá nối bằng ``/``.

    Bản release/26.10 (``schema_version: 5``) ghi ``aggregated_metrics: {test/psnr:
    {aggregation_method: mean, value: 16.5}}`` (đọc từ run thật 08/12/2026); bản cũ hơn ghi thẳng
    ``test: {psnr: ...}``. Khoá ``aggregated_metrics/<tên>/value`` được rút về ``<tên>`` để hai
    dạng cho cùng khoá ``test/psnr``.

    Args:
        text: Nội dung ``metrics.yaml``.

    Returns:
        Bảng khoá → số, ví dụ ``{"test/psnr": 16.5, "test/psnr_max": 23.9, ...}``; bỏ khoá không
        phải số.
    """
    import yaml

    data = yaml.safe_load(text) or {}
    flat: dict[str, float] = {}

    def walk(prefix: str, value: object) -> None:
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(f"{prefix}/{key}" if prefix else str(key), inner)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[prefix] = float(value)

    walk("", data)
    prefix, suffix = "aggregated_metrics/", "/value"
    for key in [k for k in flat if k.startswith(prefix) and k.endswith(suffix)]:
        flat.setdefault(key[len(prefix) : -len(suffix)], flat.pop(key))
    return flat


def make_summary(metrics: dict[str, float], split_id: str, stats: dict) -> Optional[Summary]:
    """``Summary`` khi có đủ ``test/psnr``, ``test/ssim``, ``test/lpips``; ngược lại ``None``."""
    values = [metrics.get(f"test/{name}") for name in ("psnr", "ssim", "lpips")]
    if any(value is None for value in values):
        return None
    psnr, ssim, lpips = values
    return Summary(
        schema_version=SCHEMA_VERSIONS["summary"],
        protocol=EvalProtocol(
            version=PROTOCOL,
            image_dtype="uint8",
            resolution="nurec",
            lpips=LpipsSetting(net="unknown", package="nurec", package_version=full.BRANCH),
        ),
        split_id=split_id,
        overall=Metrics(psnr=psnr, ssim=ssim, lpips=lpips),
        train_time_s=stats.get("train_time_s"),
        num_iters=0,
    )


@register_stage("eval.nurec_full")
class EvalNurecFullStage(Stage):
    """Chạy ``mode=val`` của NuRec trên run vừa train, ghi số chấm."""

    # 0.1.1: đọc khoá aggregated_metrics/<tên>/value của NuRec release/26.10
    version: ClassVar[str] = "0.1.1"
    cacheable: ClassVar[bool] = False
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {"model": "model", "split": "split"}
    outputs: ClassVar[dict[str, str]] = {"report": "eval_report"}
    Params: ClassVar[type[BaseModel]] = EvalNurecFullParams

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Chấm, ghi ``nurec_metrics.json`` và (khi đủ số) ``summary.json``.

        Raises:
            RuntimeError: Không có run NuRec, hoặc NuRec không ghi ``metrics.yaml``.
        """
        out = ctx.output_dir
        run_dir = (inputs["model"] / RUN_LINK).resolve()
        if not (run_dir / "checkpoints" / "last.ckpt").is_file():
            raise RuntimeError(f"không có checkpoint NuRec ở {run_dir}")
        ctx.progress(0.05, "NuRec mode=val")
        run_logged(
            full.val_command(run_dir, out / VAL_DIR), out / LOG_FILE, should_stop=ctx.should_stop
        )
        found = sorted((out / VAL_DIR).rglob("metrics.yaml")) or sorted(
            run_dir.rglob("val/metrics.yaml")
        )
        if not found:
            raise RuntimeError(f"NuRec không ghi metrics.yaml; xem {out / LOG_FILE}")
        metrics = read_metrics(found[-1].read_text(encoding="utf-8"))
        stats_path = inputs["model"] / STATS_FILE
        stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
        (out / METRICS_FILE).write_text(
            json.dumps(
                {
                    "protocol": PROTOCOL,
                    "source": str(found[-1]),
                    "metrics": metrics,
                    "test_frames_in_training": stats.get("test_frames_in_training"),
                    "holdout": stats.get("holdout"),
                },
                indent=2,
            )
            + "\n"
        )
        summary = make_summary(metrics, ctx.split.split_id, stats)
        if summary is not None:
            files.dump(summary, out / SUMMARY_FILE)
        return {"report": out}
