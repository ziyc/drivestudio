"""Kiểm tra stage ``render.carla`` chọn nguồn cảnh cho server: gói xem trước, không thì cả run.

Gói 0.3 có ống kính được ưu tiên (mở CARLA cho PVG); gói cũ hoặc thiếu thì về ``--run``, và
approach L1 không có gói thì báo lỗi kèm cách xuất gói.
"""

import json
from pathlib import Path

import pytest

from drive2sim.stages.render import carla
from tests.drive2sim.sim.package_samples import write_package


def _write_package(
    run_dir: Path, schema: str = "d2s-preview/0.3", lens: bool = True, done: bool = True
) -> Path:
    package = run_dir / "d2s" / "stages" / "export.preview"
    write_package(package, schema)
    if not lens:
        data = json.loads((package / "cameras.json").read_text())
        del data["cameras"][0]["model"]
        (package / "cameras.json").write_text(json.dumps(data))
    if not done:
        (package / "done").unlink()
    return package


def test_carla_package_needs_finished_supported_package_with_lenses(tmp_path: Path) -> None:
    assert carla.carla_package(tmp_path / "none") is None
    assert carla.carla_package(_write_package(tmp_path / "a").parents[2]) is not None
    assert (
        carla.carla_package(_write_package(tmp_path / "b", "d2s-preview/1.0").parents[2]) is None
    )
    assert carla.carla_package(_write_package(tmp_path / "c", lens=False).parents[2]) is None
    assert carla.carla_package(_write_package(tmp_path / "d", done=False).parents[2]) is None
    broken = _write_package(tmp_path / "e")
    (broken / "preview.json").write_text("{")
    assert carla.carla_package(broken.parents[2]) is None


def test_server_source_prefers_package_over_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "20261204-000000-pvg-aaaa"
    package = _write_package(run_dir)
    params = carla.CarlaParams(objects=False, rig_height=1.5)
    args, kind = carla.server_source(run_dir, tmp_path, params, ["front", "left"])
    assert kind == "package"
    assert args[args.index("--package") + 1] == str(package)
    assert "--build-usdz" in args and "--no-objects" in args
    assert args[args.index("--scene-id") + 1] == run_dir.name
    assert args[args.index("--cameras") + 1] == "front,left"
    assert args[args.index("--rig-height") + 1] == "1.5"


def test_server_source_falls_back_to_run_or_explains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    _write_package(run_dir, "d2s-preview/1.0")  # gói cũ: không dùng được
    monkeypatch.setattr(carla, "require_run_renderer", lambda run: None)
    args, kind = carla.server_source(run_dir, tmp_path, carla.CarlaParams(), ["front"])
    assert kind == "drivestudio" and "--run" in args

    def no_renderer(run: Path) -> None:
        raise RuntimeError("approach 'pvg' mới đạt L1")

    monkeypatch.setattr(carla, "require_run_renderer", no_renderer)
    with pytest.raises(RuntimeError, match="d2s export preview run"):
        carla.server_source(run_dir, tmp_path, carla.CarlaParams(), ["front"])
