"""Kiểm tra ``eval.nurec_full`` trên kết quả NuRec thật của máy lab (test ``server``).

Chỉ chạy khi ``D2S_SERVER_TESTS=1``. Đọc lại ``val/metrics.yaml`` mà NuRec release/26.10 ghi trong
các run đã chạy xong và so với ``summary.json`` stage đã ghi: bắt lỗi đổi định dạng của NuRec
(khoá ``aggregated_metrics/<tên>/value``, gặp ngày 08/12/2026) mà dữ liệu giả không thấy.
"""

import json
from pathlib import Path

import pytest

from drive2sim.stages.eval.nurec_full import METRICS_FILE, make_summary, read_metrics

pytestmark = pytest.mark.server


def _eval_dirs(workdir: Path) -> list[Path]:
    """Thư mục ``eval.nurec_full`` của mọi run đã có ``nurec_metrics.json``."""
    pattern = "*/*/*/d2s/stages/eval.nurec_full"
    return sorted(d for d in (workdir / "runs").glob(pattern) if (d / METRICS_FILE).is_file())


@pytest.fixture
def eval_dirs(server_workdir: Path) -> list[Path]:
    """Các thư mục ``eval.nurec_full`` thật; bỏ qua khi chưa có run nào chấm xong."""
    found = _eval_dirs(server_workdir)
    if not found:
        pytest.skip("chưa có run NuRec đầy đủ nào chấm xong")
    return found


def test_metrics_yaml_has_test_psnr_ssim_lpips(eval_dirs: list[Path]) -> None:
    for eval_dir in eval_dirs:
        source = Path(json.loads((eval_dir / METRICS_FILE).read_text())["source"])
        metrics = read_metrics(source.read_text(encoding="utf-8"))
        for name in ("psnr", "ssim", "lpips"):
            assert f"test/{name}" in metrics, (eval_dir, sorted(metrics)[:10])
        assert 5.0 < metrics["test/psnr"] < 60.0
        assert 0.0 < metrics["test/ssim"] <= 1.0
        assert 0.0 <= metrics["test/lpips"] <= 1.0


def test_summary_matches_metrics_yaml(eval_dirs: list[Path]) -> None:
    for eval_dir in eval_dirs:
        source = Path(json.loads((eval_dir / METRICS_FILE).read_text())["source"])
        metrics = read_metrics(source.read_text(encoding="utf-8"))
        stored = json.loads((eval_dir / "summary.json").read_text())
        summary = make_summary(metrics, stored["split_id"], {})
        assert summary is not None
        assert summary.overall.psnr == pytest.approx(stored["overall"]["psnr"])
        assert summary.overall.ssim == pytest.approx(stored["overall"]["ssim"])
        assert summary.overall.lpips == pytest.approx(stored["overall"]["lpips"])
