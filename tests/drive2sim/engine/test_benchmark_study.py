"""Kiểm tra study scalability, sensitivity của benchmark (CONTRACTS mục 6.5).

- schema: ít nhất hai điểm, mỗi run một lần, biến không tự đọc được thì mọi điểm cần ``value``;
  file cần ít nhất một nhóm hoặc một study;
- ``run_study``: điểm theo giá trị tăng dần, giá trị đọc từ run khi thiếu, cảnh báo khi các
  điểm khác nhau ở thứ khác ngoài biến, lỗi khi run không có hoặc biến chưa đọc được;
- ``save_study``: thêm, thay study cùng tên, giữ nhóm và ``calibration``;
- ``run_benchmark`` trả cả nhóm lẫn study.
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from drive2sim.core import files
from drive2sim.core.schema import SCHEMA_VERSIONS, BenchmarkFile, BenchmarkStudy
from drive2sim.engine.benchmark import run_benchmark, run_study, save_study
from drive2sim.engine.workdir import Workdir
from drive2sim.scripts import make_demo


@pytest.fixture()
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Workdir, list[str]]:
    monkeypatch.setattr(make_demo, "write_video", lambda path, seconds=3: False)
    assert make_demo.main([str(tmp_path / "demo")]) == 0
    work = Workdir(tmp_path / "demo")
    first = files.load(work.benchmarks_dir / "demo.yaml", BenchmarkFile).entries[0]
    return work, list(first.runs)


def study(
    runs: list[str], values: list, variable: str = "train_iters", **extra: object
) -> BenchmarkStudy:
    return BenchmarkStudy(
        name=extra.pop("name", "s1"),
        kind=extra.pop("kind", "sensitivity"),
        variable=variable,
        points=[{"run": r, "value": v} for r, v in zip(runs, values)],
        **extra,
    )


def test_schema_rules() -> None:
    with pytest.raises(ValidationError, match="at least 2"):
        study(["a"], [1])
    with pytest.raises(ValidationError, match="nhiều điểm"):
        study(["a", "a"], [1, 2])
    with pytest.raises(ValidationError, match="cần value"):
        study(["a", "b"], [1, None])
    assert study(["a", "b"], [None, None], variable="num_cameras").points[0].value is None
    with pytest.raises(ValidationError, match="ít nhất một"):
        BenchmarkFile(schema_version=SCHEMA_VERSIONS["benchmark"])
    ok = BenchmarkFile(
        schema_version=SCHEMA_VERSIONS["benchmark"], studies=[study(["a", "b"], [1, 2])]
    )
    assert ok.entries == []


def test_points_sorted_with_values_and_warnings(demo: tuple[Workdir, list[str]]) -> None:
    work, runs = demo
    # một run omnire và một run streetgs của nhóm mẫu
    pair = [next(r for r in runs if "-omnire-" in r), next(r for r in runs if "-streetgs-" in r)]
    result = run_study(work, study(pair, [30000, 7000], unit="bước"))
    assert [p.value for p in result.points] == [7000, 30000]
    assert [p.row.rank for p in result.points] == [1, 2]
    assert [p.row.run_id for p in result.points] == pair[::-1]
    assert all(p.value_source == "file" for p in result.points)
    assert result.unit == "bước" and result.kind == "sensitivity"
    # hai điểm khác approach, cấu hình, GPU: phải cảnh báo, kết luận theo biến không chắc
    assert any("approach" in w for w in result.warnings)
    assert any("GPU" in w for w in result.warnings)
    two_omnire = [r for r in runs if "-omnire-" in r][:2]
    same = run_study(work, study(two_omnire, [1, 2]))
    assert not any("approach" in w for w in same.warnings)


def test_value_read_from_run(demo: tuple[Workdir, list[str]]) -> None:
    work, runs = demo
    result = run_study(work, study(runs[:2], [None, None], variable="num_cameras"))
    assert all(p.value_source == "run" and p.value >= 1 for p in result.points)
    calib = run_study(work, study(runs[:2], [None, None], variable="calib_rot_deg"))
    assert [p.value for p in calib.points] == [0.0, 0.0]  # run không đặt calib_perturb
    assert any("cùng giá trị" in w for w in calib.warnings)


def test_unknown_run_and_unreadable_value_are_errors(demo: tuple[Workdir, list[str]]) -> None:
    work, runs = demo
    with pytest.raises(ValueError, match="20261101-000000-omnire-ffff"):
        run_study(work, study([runs[0], "20261101-000000-omnire-ffff"], [1, 2]))
    # dữ liệu mẫu không có frames.jsonl nên chưa đọc được quãng đường
    with pytest.raises(ValueError, match="distance_m"):
        run_study(work, study(runs[:2], [None, None], variable="distance_m", kind="scalability"))


def test_save_study_add_replace_and_keep_groups(demo: tuple[Workdir, list[str]]) -> None:
    work, runs = demo
    path = work.benchmarks_dir / "demo.yaml"
    before = files.load(path, BenchmarkFile)
    _, replaced = save_study(work, "demo", study(runs[:2], [1, 2]))
    assert not replaced
    _, replaced = save_study(work, "demo", study(runs[:2], [3, 4]))
    other_path, _ = save_study(work, "demo", study(runs[:2], [5, 6], name="s2"))
    after = files.load(path, BenchmarkFile)
    assert replaced and other_path == path
    assert after.entries == before.entries and after.calibration == before.calibration
    assert [s.name for s in after.studies] == ["s1", "s2"]
    assert [p.value for p in after.studies[0].points] == [3, 4]
    result = run_benchmark(work, path)
    assert len(result.groups) == len(before.entries) and len(result.studies) == 2


def test_save_study_rejects_bad_study_without_writing(demo: tuple[Workdir, list[str]]) -> None:
    work, runs = demo
    with pytest.raises(ValueError):
        save_study(work, "new", study([runs[0], "20261101-000000-omnire-ffff"], [1, 2]))
    assert not (work.benchmarks_dir / "new.yaml").exists()


def test_calib_value_is_read_from_train_params(demo: tuple[Workdir, list[str]]) -> None:
    work, runs = demo
    run_dir = next(work.runs_dir.glob(f"*/*/{runs[0]}"))
    path = run_dir / "d2s" / "run.json"
    data = json.loads(path.read_text())
    train = next(s for s in data["stages"] if s["stage_id"] == "train.drivestudio")
    train["params"]["calib_rot_deg"] = 1.5
    path.write_text(json.dumps(data))
    result = run_study(work, study(runs[:2], [None, None], variable="calib_rot_deg"))
    assert sorted(p.value for p in result.points) == [0.0, 1.5]
