"""Kiểm tra lệnh ``d2s`` qua hàm ``drive2sim.cli.main.main``.

File này dựng một thư mục làm việc tạm có một cảnh mẫu, một thư mục approach tạm có approach giả
``toy`` dùng hai stage giả, rồi kiểm tra:
- ``approach list/show`` đọc được hai approach thật ``omnire`` và ``streetgs``;
- ``split create/list/show`` ghi và đọc split, đặt tên mặc định theo CONTRACTS mục 10.1, từ
  chối tên trùng và camera không có;
- ``approach check`` in danh sách stage và stage nào dùng lại cache;
- cảnh ingest bằng converter cũ: ``approach check`` và ``run start`` in cảnh báo ra stderr nhưng
  vẫn chạy;
- ``run start/status/list/resume`` chạy trọn một run giả; ``--set`` đổi được mục cấu hình và
  tham số stage;
- ``approach check omnire`` chạy được trên cảnh mẫu với ba stage bọc DriveStudio;
- mã thoát và lỗi dạng JSON: ``2`` khi sai giá trị, ``3`` khi bị khoá, ``1``
  khi không tìm thấy cảnh hoặc chọn Kaggle, Colab;
- ``parse_value`` và ``parse_set`` đọc ``--set`` đúng CONTRACTS mục 10.3.
"""

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from drive2sim import paths
from drive2sim.cli.main import main
from drive2sim.cli.output import UsageError, parse_set, parse_value
from drive2sim.core import files
from drive2sim.core.schema import Manifest
from drive2sim.engine.registry import REGISTRY
from drive2sim.engine.stage import Stage, StageContext
from tests.drive2sim.samples import MANIFEST

TOY_APPROACH = """
schema_version: d2s-approach/0.1
approach_id: toy
name: Toy
version: 0.1.0
codebase: drivestudio
track: pinhole
level: L1
requires: {camera_models: [opencv_pinhole], cuboids: optional, split_strategies: [every_nth_frame]}
options:
  init: {choices: [init.cli_lidar, init.cli_depth], default: auto}
stages:
  - {stage: "${options.init}"}
  - {stage: train.cli_toy, params: {steps: 2}}
"""


class ToyParams(BaseModel):
    """Tham số của stage giả ``train.cli_toy``."""

    model_config = ConfigDict(extra="forbid")
    steps: int = 1


def _write(name: str):  # noqa: ANN202
    def run(
        self: Stage, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        out = ctx.output_dir / name
        out.write_text("x")
        return {next(iter(type(self).outputs)): out}

    return run


def _register(stage_id: str, name: str, attrs: dict) -> None:
    if stage_id not in REGISTRY:
        body = {"version": "0.1.0", "run": _write("out.txt"), **attrs}
        REGISTRY.register(stage_id)(type(name, (Stage,), body))


_register(
    "init.cli_lidar",
    "InitCliLidarStage",
    {
        "cacheable": True,
        "uses_lidar": True,
        "inputs": {"s": "scene"},
        "outputs": {"p": "points_init"},
    },
)
_register(
    "init.cli_depth",
    "InitCliDepthStage",
    {"cacheable": True, "inputs": {"s": "scene"}, "outputs": {"p": "points_init"}},
)
_register(
    "train.cli_toy",
    "TrainCliToyStage",
    {
        "inputs": {"p": "points_init", "split": "split"},
        "outputs": {"m": "model"},
        "Params": ToyParams,
    },
)


@pytest.fixture()
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    files.dump(
        Manifest.model_validate(MANIFEST),
        tmp_path / "data" / MANIFEST["scene_id"] / "manifest.yaml",
    )
    approaches = tmp_path / "approaches"
    approaches.mkdir()
    (approaches / "toy.yaml").write_text(TOY_APPROACH)
    for name in ("omnire.yaml", "streetgs.yaml"):
        (approaches / name).write_text((paths.APPROACHES_DIR / name).read_text())
    monkeypatch.setattr(paths, "APPROACHES_DIR", approaches)
    monkeypatch.setenv("D2S_WORKDIR", str(tmp_path))
    return tmp_path


def run_json(capsys: pytest.CaptureFixture, *argv: str) -> tuple[int, object]:
    code = main([*argv, "--json", "--quiet"])
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else None


SCENE = MANIFEST["scene_id"]


def test_approach_list_and_show(workdir: Path, capsys: pytest.CaptureFixture) -> None:
    code, data = run_json(capsys, "approach", "list")
    assert code == 0
    assert {item["approach_id"] for item in data} == {"omnire", "streetgs", "toy"}
    assert main(["approach", "show", "streetgs"]) == 0
    assert "geer_fastgs: renderer=3dgeer, fastgs=true" in capsys.readouterr().out


def test_missing_environment_does_not_create_run(
    workdir: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drive2sim.engine import environment

    strategy = "every_nth_frame:8"
    assert (
        run_json(
            capsys, "split", "create", SCENE, "--strategy", strategy, "--cameras", "CAM_FRONT"
        )[0]
        == 0
    )
    monkeypatch.setattr(environment, "_gpus", lambda: [])
    code, data = run_json(
        capsys, "run", "start", "omnire", "--scene", SCENE, "--split", "every8_pinhole1"
    )
    assert code == 3 and data["error"]["code"] == "env_missing"
    assert not (workdir / "runs").exists()


def test_split_create_list_show(workdir: Path, capsys: pytest.CaptureFixture) -> None:
    code, data = run_json(
        capsys,
        "split",
        "create",
        SCENE,
        "--strategy",
        "every_nth_frame:4",
        "--cameras",
        "CAM_FRONT",
    )
    assert code == 0
    assert data["split_id"] == "every4_pinhole1"
    assert (workdir / "data" / SCENE / "splits" / "every4_pinhole1.json").is_file()
    code, data = run_json(capsys, "split", "create", SCENE, "--strategy", "every_nth_frame:4")
    assert data["split_id"] == "every4_mixed2"
    code, data = run_json(capsys, "split", "list", SCENE)
    assert [item["split_id"] for item in data] == ["every4_mixed2", "every4_pinhole1"]
    assert main(["split", "show", SCENE, "every4_pinhole1"]) == 0
    assert "every4_pinhole1" in capsys.readouterr().out
    code, data = run_json(
        capsys,
        "split",
        "create",
        SCENE,
        "--strategy",
        "every_nth_frame:4",
        "--cameras",
        "CAM_FRONT",
    )
    assert code == 2 and "đã có" in data["error"]["message"]
    code, data = run_json(
        capsys, "split", "create", SCENE, "--strategy", "every_nth_frame:4", "--cameras", "CAM_X"
    )
    assert code == 2 and "CAM_X" in data["error"]["message"]


def test_split_create_with_test_only_camera(workdir: Path, capsys: pytest.CaptureFixture) -> None:
    code, data = run_json(
        capsys,
        "split",
        "create",
        SCENE,
        "--strategy",
        "every_nth_frame:4",
        "--test-only-cameras",
        "CAM_FISH",
    )
    assert code == 0
    assert data["test_only_cameras"] == ["CAM_FISH"]
    assert all(camera == "CAM_FRONT" for _, camera in data["train"])
    code, data = run_json(
        capsys,
        "split",
        "create",
        SCENE,
        "--strategy",
        "every_nth_frame:4",
        "--split",
        "bad_one",
        "--test-only-cameras",
        "CAM_X",
    )
    assert code == 2 and "CAM_X" in data["error"]["message"]


@pytest.fixture()
def split_id(workdir: Path) -> str:
    assert (
        main(
            [
                "split",
                "create",
                SCENE,
                "--strategy",
                "every_nth_frame:4",
                "--cameras",
                "CAM_FRONT",
                "--quiet",
            ]
        )
        == 0
    )
    return "every4_pinhole1"


def test_check_run_status_list_resume(
    workdir: Path, split_id: str, capsys: pytest.CaptureFixture
) -> None:
    capsys.readouterr()
    code, data = run_json(
        capsys, "approach", "check", "toy", "--scene", SCENE, "--split", split_id
    )
    assert code == 0
    assert data["options"] == {"init": "init.cli_lidar"}
    assert [s["cache_hit"] for s in data["stages"]] == [False, False]

    code, data = run_json(
        capsys,
        "run",
        "start",
        "toy",
        "--scene",
        SCENE,
        "--split",
        split_id,
        "--set",
        "init=init.cli_depth",
        "--set",
        "train.cli_toy.steps=5",
    )
    assert code == 0
    assert data["status"] == "succeeded"
    assert data["stages"][1]["params"] == {"steps": 5}
    run_id = data["run_id"]

    code, data = run_json(
        capsys,
        "approach",
        "check",
        "toy",
        "--scene",
        SCENE,
        "--split",
        split_id,
        "--set",
        "init=init.cli_depth",
    )
    assert [s["cache_hit"] for s in data["stages"]] == [True, False]

    code, data = run_json(capsys, "run", "status", run_id)
    assert code == 0 and data["run_id"] == run_id
    code, data = run_json(capsys, "run", "list", "--scene", SCENE)
    assert [item["run_id"] for item in data] == [run_id]
    code, data = run_json(capsys, "run", "resume", run_id)
    assert code == 0 and data["status"] == "succeeded"


def test_outdated_converter_warns_but_does_not_block(
    workdir: Path, split_id: str, capsys: pytest.CaptureFixture
) -> None:
    path = workdir / "data" / SCENE / "manifest.yaml"
    data = files.load(path, Manifest).model_dump(mode="json")
    data["source"].update({"converter": "kitti360", "converter_version": "0.1.0+e567e29"})
    files.dump(Manifest.model_validate(data), path)
    capsys.readouterr()
    base = ["--scene", SCENE, "--split", split_id, "--json"]
    for argv in (["approach", "check", "toy"], ["run", "start", "toy"]):
        assert main([*argv, *base]) == 0
        captured = capsys.readouterr()
        assert "cảnh báo:" in captured.err and "converter kitti360 cũ" in captured.err
        assert json.loads(captured.out)  # stdout vẫn là JSON


def test_exit_codes(workdir: Path, split_id: str, capsys: pytest.CaptureFixture) -> None:
    base = ["--scene", SCENE, "--split", split_id]
    code, data = run_json(capsys, "run", "start", "toy", *base, "--set", "init=bogus")
    assert code == 2 and data["error"]["code"] == "invalid_request"
    code, data = run_json(capsys, "approach", "check", "omnire", *base)
    assert code == 0
    assert [s["stage_id"] for s in data["stages"]] == [
        "prep.masks_segformer",
        "prep.smpl_release",  # scene-0061 có SMPL DriveStudio phát hành: smpl=auto chọn bản đó
        "train.drivestudio",
        "eval.standard",
        "export.ply_world",
        "export.preview",
        "eval.ply",
    ]
    code, data = run_json(capsys, "approach", "check", "omnire", *base, "--quick")
    assert code == 0 and data["quick"] is True
    train = next(s for s in data["stages"] if s["stage_id"] == "train.drivestudio")
    assert train["params"]["num_iters"] == 3000
    # toy không có stage nào nhận num_iters
    code, data = run_json(capsys, "run", "start", "toy", *base, "--quick")
    assert code == 2 and data["error"]["code"] == "invalid_request"
    code, data = run_json(capsys, "run", "start", "toy", *base, "--executor", "kaggle")
    assert code == 1 and data["error"]["code"] == "kaggle_failed"
    code, data = run_json(capsys, "run", "start", "toy", *base, "--executor", "colab")
    assert code == 1 and data["error"]["code"] == "colab_failed"
    code, data = run_json(capsys, "scene", "show", "nuscenes_scene-9999")
    assert code == 1 and data["error"]["code"] == "not_found"
    assert main(["run", "bogus"]) == 2
    capsys.readouterr()

    manifest = dict(MANIFEST, lidars=[], available={"lidar": False, "cuboids": "gt"})
    files.dump(Manifest.model_validate(manifest), workdir / "data" / SCENE / "manifest.yaml")
    code, data = run_json(capsys, "run", "start", "toy", *base, "--set", "init=init.cli_lidar")
    assert code == 3 and data["error"]["code"] == "blocked"
    assert "LiDAR" in data["error"]["details"]["reasons"][0]["message"]


def test_scene_list_and_show(workdir: Path, capsys: pytest.CaptureFixture) -> None:
    code, data = run_json(capsys, "scene", "list")
    assert code == 0 and [item["scene_id"] for item in data] == [SCENE]
    assert main(["scene", "show", SCENE]) == 0
    assert "CAM_FISH" in capsys.readouterr().out


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("true", True),
        ("10", 10),
        ("0.5", 0.5),
        ("a,b", ["a", "b"]),
        ('"10"', "10"),
        ("3dgeer", "3dgeer"),
    ],
)
def test_parse_value(raw: str, expected: object) -> None:
    assert parse_value(raw) == expected


def test_parse_set() -> None:
    options, stage_params = parse_set(["renderer=3dgeer", "train.drivestudio.num_iters=1000"])
    assert options == {"renderer": "3dgeer"}
    assert stage_params == {"train.drivestudio": {"num_iters": 1000}}
    with pytest.raises(UsageError):
        parse_set(["renderer"])


def test_schema_export(tmp_path: Path) -> None:
    assert main(["schema", "export", "--out", str(tmp_path), "--quiet"]) == 0
    run_schema = json.loads((tmp_path / "run.schema.json").read_text())
    assert run_schema["title"] == "RunRecord"
    assert "stages" in run_schema["properties"]


def test_housekeeping_commands(
    workdir: Path, split_id: str, capsys: pytest.CaptureFixture
) -> None:
    base = ["--scene", SCENE, "--split", split_id]
    code, data = run_json(capsys, "run", "start", "toy", *base)
    run_id = data["run_id"]

    code, data = run_json(capsys, "report", "--scene", SCENE)
    assert code == 0 and data[0]["run_id"] == run_id
    assert main(["report", "--csv"]) == 0
    assert capsys.readouterr().out.startswith("run_id,")

    code, data = run_json(capsys, "cache", "list")
    assert code == 0 and data[0]["used_by"] == [run_id]
    code, data = run_json(capsys, "run", "cancel", run_id)
    assert code == 0 and data["status"] == "succeeded"  # run đã xong: huỷ không đổi gì

    code, data = run_json(capsys, "split", "delete", SCENE, split_id, "--yes")
    assert code == 1 and data["error"]["code"] == "conflict"
    # không có terminal và thiếu --yes thì từ chối xoá
    code, data = run_json(capsys, "run", "delete", run_id)
    assert code == 2 and "--yes" in data["error"]["message"]
    code, data = run_json(capsys, "run", "delete", run_id, "--yes")
    assert code == 0 and data["removed"]
    code, data = run_json(capsys, "cache", "gc", "--yes")
    assert code == 0 and len(data["removed"]) == 1
    code, data = run_json(capsys, "split", "delete", SCENE, split_id, "--yes")
    assert code == 0

    code, data = run_json(capsys, "scene", "validate", SCENE)
    assert data["scene_id"] == SCENE
    code, data = run_json(capsys, "scene", "delete", SCENE, "--yes")
    assert code == 0 and any(path.startswith("data/") for path in data["removed"])
    assert not (workdir / "data" / SCENE).exists()


def test_export_preview_appends_stage(
    workdir: Path, split_id: str, capsys: pytest.CaptureFixture
) -> None:
    code, data = run_json(capsys, "run", "start", "toy", "--scene", SCENE, "--split", split_id)
    code, data = run_json(capsys, "export", "preview", data["run_id"])
    # Stage được thêm vào run; ở đây không có checkpoint thật nên stage lỗi.
    assert code == 1 and data["stages"][-1]["stage_id"] == "export.preview"
    assert data["stages"][-1]["status"] == "failed"


def test_run_start_no_push_creates_kaggle_run_only(
    workdir: Path, split_id: str, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--no-push: tạo run Kaggle mà không gọi Kaggle, để đẩy nhiều run chung một notebook."""
    from drive2sim.cli import run as run_cli

    monkeypatch.setattr(run_cli, "push_run", lambda *a, **k: pytest.fail("không được đẩy"))
    base = ["--scene", SCENE, "--split", split_id, "--executor", "kaggle", "--no-push"]
    code, data = run_json(capsys, "run", "start", "toy", *base)
    assert code == 0 and data["pushed"] is False
    assert any((workdir / "runs").rglob(f"{data['run_id']}/d2s/run.json"))


def test_cli_consistency_run_show_benchmark_list_and_report_filters(
    workdir: Path, split_id: str, capsys: pytest.CaptureFixture
) -> None:
    """Kiểm tra run show, benchmark list/tên ngắn và report lọc run đã xong mặc định."""
    base = ["--scene", SCENE, "--split", split_id]
    code, done = run_json(capsys, "run", "start", "toy", *base)
    assert code == 0
    done_id = done["run_id"]
    # Tạo thêm 1 run pending (--no-push) để kiểm tra d2s report mặc định ẩn run chưa xong.
    code, pending = run_json(
        capsys, "run", "start", "toy", *base, "--executor", "kaggle", "--no-push"
    )
    assert code == 0
    pending_id = pending["run_id"]

    code, shown = run_json(capsys, "run", "show", done_id)
    assert code == 0 and shown["run_id"] == done_id

    code, rows_default = run_json(capsys, "report")
    assert code == 0 and [r["run_id"] for r in rows_default] == [done_id]
    code, rows_all = run_json(capsys, "report", "--all")
    assert code == 0 and {r["run_id"] for r in rows_all} == {done_id, pending_id}
    assert main(["report"]) == 0
    text = capsys.readouterr().out
    assert "cảnh" in text and SCENE in text

    bench_dir = workdir / "benchmarks"
    bench_dir.mkdir(exist_ok=True)
    (bench_dir / "week04.yaml").write_text(
        "schema_version: d2s-benchmark/0.2\n"
        f"entries:\n  - {{bench_track: C, scene_id: {SCENE}, split_id: {split_id}, "
        f"runs: [{done_id}]}}\n",
        encoding="utf-8",
    )
    code, listed = run_json(capsys, "benchmark", "list")
    assert code == 0 and [item["name"] for item in listed] == ["week04"]
    code, bench_by_name = run_json(capsys, "benchmark", "week04")
    assert code == 0 and bench_by_name["groups"][0]["rows"][0]["run_id"] == done_id


def test_scene_rig_uses_workdir_from_env(
    workdir: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Script thật cần PyTorch; ở đây chỉ kiểm lệnh tìm đúng cảnh qua D2S_WORKDIR rồi in kết quả.
    from drive2sim.cli import scene as scene_cli

    seen = []

    def fake_generate(scene_dir: Path) -> dict:
        seen.append(scene_dir)
        return {"cameras": [{}], "trajectory": [{}, {}]}

    monkeypatch.setattr(scene_cli, "generate_rig", fake_generate)
    code, data = run_json(capsys, "scene", "rig", MANIFEST["scene_id"])
    assert code == 0 and data == {"cameras": [{}], "trajectory": [{}, {}]}
    assert seen == [workdir / "data" / MANIFEST["scene_id"]]
    assert main(["scene", "rig", "no_such_scene"]) != 0


def test_run_chunks_creates_group_and_runs_each_chunk(
    workdir: Path, split_id: str, capsys: pytest.CaptureFixture
) -> None:
    """``d2s run chunks``: cùng nhóm như trang Chạy mới, run nằm ở chỗ thường và chạy lần lượt."""
    base = ["--scene", SCENE, "--split", split_id]
    code, data = run_json(capsys, "run", "chunks", "toy", *base, "--length", "8", "--overlap", "4")
    assert code == 0, data
    assert [c["frame_range"] for c in data["chunks"]] == [[0, 7], [4, 9]]
    assert data["failed"] == []
    for chunk in data["chunks"]:
        run_dir = next(workdir.glob(f"runs/{SCENE}/toy/{chunk['run_id']}"))
        record = json.loads((run_dir / "d2s" / "run.json").read_text())
        assert record["status"] == "succeeded" and record["split_id"] == chunk["split_id"]
    assert (workdir / "chunk_groups" / f"{data['group_id']}.json").is_file()
    code, data = run_json(capsys, "run", "chunks", "toy", *base, "--overlap", "8", "--length", "8")
    assert code == 2 and "độ chồng" in data["error"]["message"]
