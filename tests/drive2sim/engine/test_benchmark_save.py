"""Kiểm tra ``save_entry``: ghi một nhóm run vào ``benchmarks/<tên>.yaml`` (CONTRACTS mục 6.5).

- chưa có file thì tạo, có rồi thì thêm nhóm vào cuối;
- nhóm cùng track, ô, cảnh, split thì thay nhóm cũ ở đúng vị trí;
- khối ``calibration`` và các nhóm khác giữ nguyên;
- run không thuộc cảnh, split của nhóm và tên file lạ bị từ chối, không ghi gì.
"""

from pathlib import Path

import pytest

from drive2sim.core import files
from drive2sim.core.schema import BenchmarkEntry, BenchmarkFile
from drive2sim.engine.benchmark import benchmark_path, run_benchmark, save_entry
from drive2sim.engine.workdir import Workdir
from drive2sim.scripts import make_demo


@pytest.fixture()
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Workdir, BenchmarkEntry]:
    monkeypatch.setattr(make_demo, "write_video", lambda path, seconds=3: False)
    assert make_demo.main([str(tmp_path / "demo")]) == 0
    work = Workdir(tmp_path / "demo")
    first = files.load(work.benchmarks_dir / "demo.yaml", BenchmarkFile).entries[0]
    return work, first


def test_creates_a_new_file(demo: tuple[Workdir, BenchmarkEntry]) -> None:
    work, entry = demo
    path, replaced = save_entry(work, "mine", entry)
    assert path == work.benchmarks_dir / "mine.yaml" and not replaced
    saved = files.load(path, BenchmarkFile)
    assert saved.entries == [entry] and saved.calibration is None
    assert run_benchmark(work, path).groups[0].scene_id == entry.scene_id


def test_same_group_is_replaced_in_place(demo: tuple[Workdir, BenchmarkEntry]) -> None:
    work, entry = demo
    other = entry.model_copy(update={"bench_track": "C", "cell": None})
    save_entry(work, "mine", entry)
    save_entry(work, "mine", other)
    fewer = entry.model_copy(update={"runs": entry.runs[:1]})
    _, replaced = save_entry(work, "mine", fewer)
    saved = files.load(work.benchmarks_dir / "mine.yaml", BenchmarkFile)
    assert replaced
    assert [e.bench_track for e in saved.entries] == [entry.bench_track, "C"]
    assert saved.entries[0].runs == entry.runs[:1]


def test_calibration_and_other_groups_are_kept(demo: tuple[Workdir, BenchmarkEntry]) -> None:
    work, entry = demo
    path = work.benchmarks_dir / "demo.yaml"
    before = files.load(path, BenchmarkFile)
    added = entry.model_copy(update={"bench_track": "C", "cell": None})
    save_entry(work, "demo", added)
    after = files.load(path, BenchmarkFile)
    assert after.calibration == before.calibration
    assert after.entries[: len(before.entries)] == before.entries
    assert after.entries[-1] == added


def test_unknown_run_is_rejected_without_writing(demo: tuple[Workdir, BenchmarkEntry]) -> None:
    work, entry = demo
    bad = entry.model_copy(update={"runs": [*entry.runs, "20261101-000000-omnire-ffff"]})
    with pytest.raises(ValueError, match="20261101-000000-omnire-ffff"):
        save_entry(work, "mine", bad)
    assert not (work.benchmarks_dir / "mine.yaml").exists()


@pytest.mark.parametrize("name", ["..", ".hidden", "a b", "a/b", ""])
def test_odd_names_are_rejected(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="tên benchmark"):
        benchmark_path(Workdir(tmp_path), name)
