"""Kiểm tra trích mốc thời gian cho 6 converter DriveStudio, validate và ``d2s scene timestamps``.

Mọi phép kiểm ở đây dùng đầu vào giả (không cần SDK hay dữ liệu thật của Waymo, Argoverse 2,
PandaSet, nuPlan, KITTI).
"""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from drive2sim.cli.main import main
from drive2sim.core import files
from drive2sim.core.schema import Manifest, ValidationReport
from drive2sim.engine.workdir import Workdir
from drive2sim.ingest import drivestudio
from drive2sim.ingest.validate import validate_scene
from drive2sim.recon.preprocess.timestamps import (
    argoverse_frame_timestamps_us,
    kitti_frame_timestamps_us,
    nuplan_frame_timestamps_us,
    nuscenes_frame_timestamps_us,
    pandaset_frame_timestamps_us,
    waymo_frame_timestamps_us,
)
from tests.drive2sim.ingest.test_ingest import (
    make_processed_scene,
    make_raw_nuscenes,
    manifest_for,
)


def test_nuscenes_timestamps_keyframes_and_interpolated() -> None:
    keyframes = [1_532_402_927_000_000, 1_532_402_927_500_000, 1_532_402_928_000_000]
    assert nuscenes_frame_timestamps_us(keyframes, interpolate_n=0) == keyframes

    interp = nuscenes_frame_timestamps_us(keyframes, interpolate_n=4)
    assert len(interp) == 11
    assert interp[0] == keyframes[0]
    assert interp[5] == keyframes[1]
    assert interp[-1] == keyframes[-1]
    assert all(b - a == 100_000 for a, b in zip(interp, interp[1:]))


def test_waymo_timestamps_us_from_integers() -> None:
    raw = [1_500_000_000_000_000, 1_500_000_000_100_000, 1_500_000_000_200_000]
    assert waymo_frame_timestamps_us(raw) == raw
    assert waymo_frame_timestamps_us([]) == []


def test_argoverse_timestamps_us_rounds_nanoseconds() -> None:
    items = [
        SimpleNamespace(sweep=SimpleNamespace(timestamp_ns=315_967_376_859_600_400)),
        SimpleNamespace(sweep=SimpleNamespace(timestamp_ns=315_967_376_959_600_600)),
    ]
    assert argoverse_frame_timestamps_us(items) == [
        315_967_376_859_600,
        315_967_376_959_601,
    ]


def test_pandaset_timestamps_us_converts_seconds() -> None:
    scene_data = SimpleNamespace(
        lidar=SimpleNamespace(timestamps=[1557540000.0, 1557540000.1, 1557540000.200001]),
        timestamps=[1557540000.0, 1557540000.1, 1557540000.200001],
    )
    assert pandaset_frame_timestamps_us(scene_data) == [
        1_557_540_000_000_000,
        1_557_540_000_100_000,
        1_557_540_000_200_001,
    ]


def test_nuplan_timestamps_us_respects_indices_and_limit() -> None:
    lidar_pcs = [SimpleNamespace(timestamp=1_600_000_000_000_000 + i * 50_000) for i in range(10)]
    assert nuplan_frame_timestamps_us(lidar_pcs, [2, 4, 6, 8], max_frame_limit=3) == [
        1_600_000_000_100_000,
        1_600_000_000_200_000,
        1_600_000_000_300_000,
    ]


def test_kitti_timestamps_us_utc_epoch() -> None:
    kitti_data = SimpleNamespace(
        timestamps=[
            datetime(2011, 9, 26, 13, 2, 25, 123456),
            datetime(2011, 9, 26, 13, 2, 25, 223456, tzinfo=timezone.utc),
        ]
    )
    result = kitti_frame_timestamps_us(kitti_data)
    assert result[1] - result[0] == 100_000
    assert result[0] == 1_317_042_145_123_456


def test_validate_timestamps_missing_and_invalid(tmp_path: Path) -> None:
    scene_dir = make_processed_scene(tmp_path, frames=3)
    manifest = manifest_for(scene_dir)
    ts_path = scene_dir / "timestamps.txt"
    ts_path.unlink()

    report = validate_scene(scene_dir, manifest)
    assert any(
        c.check_id == "timestamps.missing" and c.severity == "warning" for c in report.checks
    )
    assert report.summary.errors == 0

    # Sai số dòng
    ts_path.write_text("100\n200\n")
    report = validate_scene(scene_dir, manifest)
    assert any(c.check_id == "timestamps.invalid" and c.severity == "error" for c in report.checks)

    # Không phải số nguyên
    ts_path.write_text("100\nabc\n300\n")
    report = validate_scene(scene_dir, manifest)
    assert any(c.check_id == "timestamps.invalid" and c.severity == "error" for c in report.checks)

    # Không tăng ngặt
    ts_path.write_text("100\n200\n200\n")
    report = validate_scene(scene_dir, manifest)
    assert any(c.check_id == "timestamps.invalid" and c.severity == "error" for c in report.checks)

    # Hợp lệ
    ts_path.write_text("100\n200\n300\n")
    report = validate_scene(scene_dir, manifest)
    assert not any(c.check_id.startswith("timestamps.") for c in report.checks)


def test_cli_scene_timestamps_backfill_and_already_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    workdir = Workdir(tmp_path / "work")
    scene_dir = workdir.scene_dir("nuscenes_scene-0061")
    make_processed_scene(scene_dir, frames=3)
    (scene_dir / "timestamps.txt").unlink()
    manifest = manifest_for(scene_dir)
    files.dump(manifest, scene_dir / "manifest.yaml")
    raw = make_raw_nuscenes(tmp_path / "raw")

    calls: list[list[str]] = []

    def fake_run(command: list[str], log_path: Path, cwd: Path) -> None:
        calls.append(command)
        log_path.write_text("ok\n")
        assert "--process_keys" in command
        assert command[command.index("--process_keys") + 1] == "timestamps"
        target = command[command.index("--target_dir") + 1]
        out = cwd / target / "mini" / "000"
        out.mkdir(parents=True, exist_ok=True)
        (out / "timestamps.txt").write_text("100000\n200000\n300000\n")

    monkeypatch.setattr(drivestudio, "run_logged", fake_run)
    monkeypatch.setenv("D2S_WORKDIR", str(workdir.root))

    code = main(["scene", "timestamps", "nuscenes_scene-0061", "--source", str(raw)])
    assert code == 0
    assert len(calls) == 1
    assert (scene_dir / "timestamps.txt").read_text().splitlines() == [
        "100000",
        "200000",
        "300000",
    ]
    report = files.load(scene_dir / "reports" / "validation.json", ValidationReport)
    assert not any(c.check_id.startswith("timestamps.") for c in report.checks)

    # Chạy lại khi đã có file: báo "đã có", không gọi script, thoát 0
    capsys.readouterr()
    code2 = main(["scene", "timestamps", "nuscenes_scene-0061", "--source", str(raw)])
    assert code2 == 0
    assert len(calls) == 1
    assert "đã có" in capsys.readouterr().out

    # Cảnh KITTI-360 đã có timestamps.txt cũng báo "đã có" và thoát 0
    kitti_dir = workdir.scene_dir("kitti360_0003")
    kitti_dir.mkdir(parents=True)
    kitti_manifest = manifest.model_dump(mode="json")
    kitti_manifest["scene_id"] = "kitti360_0003"
    kitti_manifest["source"]["dataset"] = "kitti360"
    kitti_manifest["source"]["converter"] = "kitti360"
    files.dump(Manifest.model_validate(kitti_manifest), kitti_dir / "manifest.yaml")
    (kitti_dir / "timestamps.txt").write_text("10\n20\n30\n")
    capsys.readouterr()
    assert main(["scene", "timestamps", "kitti360_0003"]) == 0
    assert "đã có" in capsys.readouterr().out


def test_backfill_validates_before_copy_and_supports_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    workdir = Workdir(tmp_path / "work")
    scene_dir = workdir.scene_dir("nuscenes_scene-0061")
    make_processed_scene(scene_dir, frames=3)
    (scene_dir / "timestamps.txt").unlink()
    manifest = manifest_for(scene_dir)
    files.dump(manifest, scene_dir / "manifest.yaml")
    raw = make_raw_nuscenes(tmp_path / "raw")

    payload = {"content": "100000\n200000\n"}  # sai số dòng (2 thay vì 3)
    calls: list[list[str]] = []

    def fake_run(command: list[str], log_path: Path, cwd: Path) -> None:
        calls.append(command)
        log_path.write_text("script log\n", encoding="utf-8")
        target = command[command.index("--target_dir") + 1]
        out = cwd / target / "mini" / "000"
        out.mkdir(parents=True, exist_ok=True)
        (out / "timestamps.txt").write_text(payload["content"], encoding="utf-8")

    monkeypatch.setattr(drivestudio, "run_logged", fake_run)
    monkeypatch.setenv("D2S_WORKDIR", str(workdir.root))

    # 1. Script sinh sai số dòng: không chép vào cảnh, báo lỗi kèm gợi ý, giữ log tạm.
    code_bad = main(["scene", "timestamps", "nuscenes_scene-0061", "--source", str(raw)])
    assert code_bad == 1
    err_bad = capsys.readouterr().err
    assert "2 dòng" in err_bad and "3" in err_bad and "--interpolate-n" in err_bad
    assert not (scene_dir / "timestamps.txt").exists()
    assert (
        workdir.data_dir / ".ingest" / "nuscenes_scene-0061-timestamps" / "timestamps_log.txt"
    ).is_file()

    # 2. File cũ đang có bị hỏng mà không có --force: báo lỗi kèm gợi ý --force, không gọi script.
    (scene_dir / "timestamps.txt").write_text("100\n100\n200\n", encoding="utf-8")
    before_calls = len(calls)
    code_corrupt = main(["scene", "timestamps", "nuscenes_scene-0061", "--source", str(raw)])
    assert code_corrupt == 1
    err_corrupt = capsys.readouterr().err
    assert "--force" in err_corrupt
    assert len(calls) == before_calls

    # 3. Với --force và script sinh đúng 3 dòng: ghi đè được file cũ hỏng.
    payload["content"] = "100000\n200000\n300000\n"
    code_force = main(
        ["scene", "timestamps", "nuscenes_scene-0061", "--source", str(raw), "--force"]
    )
    assert code_force == 0
    capsys.readouterr()
    assert (scene_dir / "timestamps.txt").read_text(encoding="utf-8").splitlines() == [
        "100000",
        "200000",
        "300000",
    ]
    assert not (scene_dir / ".timestamps.txt.tmp").exists()


def test_backfill_upgrades_output_version_1_to_2_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir = Workdir(tmp_path / "work")
    scene_dir = workdir.scene_dir("nuscenes_scene-0061")
    make_processed_scene(scene_dir, frames=3)
    (scene_dir / "timestamps.txt").unlink()
    manifest = manifest_for(scene_dir)
    manifest_v1 = manifest.model_copy(
        update={"source": manifest.source.model_copy(update={"output_version": None})}
    )
    files.dump(manifest_v1, scene_dir / "manifest.yaml")
    before_dict = files.load(scene_dir / "manifest.yaml", Manifest).model_dump(mode="json")
    raw = make_raw_nuscenes(tmp_path / "raw")

    def fake_run(command: list[str], log_path: Path, cwd: Path) -> None:
        log_path.write_text("ok\n", encoding="utf-8")
        target = command[command.index("--target_dir") + 1]
        out = cwd / target / "mini" / "000"
        out.mkdir(parents=True, exist_ok=True)
        (out / "timestamps.txt").write_text("100000\n200000\n300000\n", encoding="utf-8")

    monkeypatch.setattr(drivestudio, "run_logged", fake_run)
    result = drivestudio.backfill_timestamps(scene_dir, workdir, raw_dir=raw)
    assert result["status"] == "written"
    assert result["errors"] == 0

    after = files.load(scene_dir / "manifest.yaml", Manifest)
    assert after.source.output_version == 2
    after_dict = after.model_dump(mode="json")
    before_dict["source"]["output_version"] = 2
    assert after_dict == before_dict

    report = files.load(scene_dir / "reports" / "validation.json", ValidationReport)
    assert not any(c.check_id == "converter.outdated" for c in report.checks)
    assert not any(c.check_id.startswith("timestamps.") for c in report.checks)

    # Cảnh có output_version != 1 (ví dụ 3) thì không đổi phiên bản khi ghi bù lại.
    manifest_v3 = after.model_copy(
        update={"source": after.source.model_copy(update={"output_version": 3})}
    )
    files.dump(manifest_v3, scene_dir / "manifest.yaml")
    drivestudio.backfill_timestamps(scene_dir, workdir, raw_dir=raw, force=True)
    assert files.load(scene_dir / "manifest.yaml", Manifest).source.output_version == 3


def test_backfill_existing_valid_file_still_upgrades_output_version(tmp_path: Path) -> None:
    workdir = Workdir(tmp_path / "work")
    scene_dir = workdir.scene_dir("nuscenes_scene-0061")
    make_processed_scene(scene_dir, frames=3)
    (scene_dir / "timestamps.txt").write_text("100000\n200000\n300000\n", encoding="utf-8")
    manifest = manifest_for(scene_dir)
    manifest_v1 = manifest.model_copy(
        update={"source": manifest.source.model_copy(update={"output_version": 1})}
    )
    files.dump(manifest_v1, scene_dir / "manifest.yaml")

    # Không truyền --force hay --source: vẫn nâng 1 -> 2 và chạy lại validate_scene.
    res = drivestudio.backfill_timestamps(scene_dir, workdir)
    assert res["status"] == "exists"
    assert res["upgraded"] is True
    assert files.load(scene_dir / "manifest.yaml", Manifest).source.output_version == 2
    report = files.load(scene_dir / "reports" / "validation.json", ValidationReport)
    assert not any(c.check_id == "converter.outdated" for c in report.checks)

    # Gọi lại lần hai: đã ở bản 2 nên upgraded = False.
    res2 = drivestudio.backfill_timestamps(scene_dir, workdir)
    assert res2["status"] == "exists"
    assert res2["upgraded"] is False
