"""Kiểm tra việc tạo và chạy run trong ``drive2sim/engine/run.py`` và ``cache.py``.

File này dùng hai stage giả (``init.toy`` có cache, ``train.toy`` không cache) ghi file thật vào
một thư mục làm việc tạm, và kiểm tra:
- run chạy xong ghi đúng ``run.json``, ``env.json``, ``artifact.json``, file ``done`` và phát đủ
  sự kiện;
- hai run cùng tham số dùng chung cache; đổi tham số thì khoá cache đổi;
- stage lỗi làm run ``failed`` với mã ``stage_failed``, traceback vào ``d2s/log.txt``; chạy tiếp
  sau khi sửa thì chỉ chạy lại stage lỗi và giữ số đo của stage đã xong;
- ngắt bằng Ctrl-C ghi ``cancelled``; stage có cache bị lỗi không để lại thư mục ``.partial``;
- ``CacheStore`` từ chối khi tiến trình khác đang ghi và dọn ``.partial`` của tiến trình đã chết;
- ``Workdir`` tìm được run và báo lỗi dễ hiểu khi thiếu cảnh, split hoặc run.
"""

import copy
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from drive2sim.core import files
from drive2sim.core.schema import (
    Approach,
    ArtifactRecord,
    EnvRecord,
    Manifest,
    RunRecord,
    Split,
    StageRecord,
)
from drive2sim.engine.cache import CacheBusyError, CacheStore
from drive2sim.engine.registry import StageRegistry
from drive2sim.engine.resolve import ResolveError, resolve
from drive2sim.engine.run import (
    RunActiveError,
    create_run,
    execute_run,
    insert_stage,
    request_cancel,
    reset_stage,
    run_is_active,
    summary_path,
)
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.engine.workdir import Workdir, WorkdirError
from drive2sim.stages.commands import run_logged
from tests.drive2sim.samples import MANIFEST, SPLIT

APPROACH = {
    "schema_version": "d2s-approach/0.1",
    "approach_id": "toy",
    "name": "Toy",
    "version": "0.1.0",
    "codebase": "drivestudio",
    "track": "pinhole",
    "level": "L1",
    "requires": {
        "camera_models": ["opencv_pinhole"],
        "cuboids": "optional",
        "split_strategies": ["every_nth_frame"],
    },
    "stages": [
        {"stage": "init.toy", "params": {"num_points": 3}},
        {"stage": "train.toy"},
    ],
}

# Số lần mỗi stage thật sự chạy, và cờ để train.toy ném lỗi.
CALLS: dict[str, int] = {}
BEHAVIOUR: dict[str, object] = {}


class InitParams(BaseModel):
    """Tham số của ``init.toy``."""

    model_config = ConfigDict(extra="forbid")
    num_points: int = 1


def init_run(
    self: Stage, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
) -> dict[str, Path]:
    CALLS["init.toy"] = CALLS.get("init.toy", 0) + 1
    out = ctx.output_dir / "points_init.npz"
    out.write_text(f"{params.num_points} points of {ctx.scene.scene_id}")  # type: ignore[attr-defined]
    return {"points": out}


def train_run(
    self: Stage, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
) -> dict[str, Path]:
    CALLS["train.toy"] = CALLS.get("train.toy", 0) + 1
    ctx.progress(0.5, "half")
    ctx.log_metric("loss", 0.1, 10)
    if BEHAVIOUR.get("fail"):
        raise RuntimeError("boom")
    if BEHAVIOUR.get("interrupt"):
        raise KeyboardInterrupt
    if BEHAVIOUR.get("wrong_output"):
        return {"other": ctx.output_dir}
    source = (inputs["points"] / "points_init.npz").read_text()
    out = ctx.output_dir / "model.txt"
    out.write_text(f"trained on {source}")
    return {"model": out}


def make_registry() -> StageRegistry:
    registry = StageRegistry()
    init_body = {
        "version": "0.1.0",
        "cacheable": True,
        "uses_lidar": True,
        "inputs": {"scene": "scene"},
        "outputs": {"points": "points_init"},
        "Params": InitParams,
        "run": init_run,
    }
    train_body = {
        "version": "0.1.0",
        "inputs": {"points": "points_init", "split": "split"},
        "outputs": {"model": "model"},
        "run": train_run,
    }
    registry.register("init.toy")(type("InitToyStage", (Stage,), init_body))
    registry.register("train.toy")(type("TrainToyStage", (Stage,), train_body))
    return registry


@pytest.fixture()
def workdir(tmp_path: Path) -> Workdir:
    CALLS.clear()
    BEHAVIOUR.clear()
    work = Workdir(tmp_path)
    scene_id = MANIFEST["scene_id"]
    files.dump(Manifest.model_validate(MANIFEST), work.scene_dir(scene_id) / "manifest.yaml")
    files.dump(Split.model_validate(SPLIT), work.split_path(scene_id, SPLIT["split_id"]))
    return work


def new_run(work: Workdir, registry: StageRegistry, approach: dict = APPROACH) -> Path:
    scene = work.load_scene(MANIFEST["scene_id"])
    split = work.load_split(MANIFEST["scene_id"], SPLIT["split_id"])
    plan = resolve(Approach.model_validate(approach), scene.manifest, split, registry=registry)
    return create_run(plan, work, scene, split)


def test_run_succeeds_and_writes_contracts_files(workdir: Workdir) -> None:
    registry = make_registry()
    events: list[dict] = []
    run_dir = new_run(workdir, registry)
    record = execute_run(run_dir, workdir, registry, events.append)

    assert record.status == "succeeded"
    assert [s.status for s in record.stages] == ["succeeded", "succeeded"]
    assert record.lidar_usage == ["init.toy"]
    assert record.stages[0].params == {"num_points": 3}
    # run.json trên đĩa khớp kết quả trả về
    assert files.load(run_dir / "d2s" / "run.json", RunRecord) == record

    init_dir = workdir.cache_dir / record.stages[0].cache_key
    artifact = files.load(init_dir / "artifact.json", ArtifactRecord)
    assert artifact.artifact_type == "points_init"
    assert artifact.files == ["points_init.npz"]
    assert artifact.inputs == [
        f"scene:{MANIFEST['scene_id']}@0.1.0+test:masks-{record.scene_mask_digest}"
    ]

    train_dir = run_dir / "d2s" / "stages" / "train.toy"
    assert (train_dir / "done").is_file()
    assert "3 points" in (train_dir / "model.txt").read_text()
    assert (run_dir / "d2s" / "env.json").is_file()
    # Máy chạy run ghi các stage đã chạy thật trên nó (báo cáo lấy GPU của máy chạy stage train).
    env = files.load(run_dir / "d2s" / "env.json", EnvRecord)
    assert env.machines[-1].stages == [s.stage_id for s in record.stages]

    kinds = [event["event"] for event in events]
    assert kinds[0] == "status" and kinds[-1] == "done"
    assert {"progress", "metric"} <= set(kinds)


def test_quick_flag_written_to_run_json(workdir: Workdir) -> None:
    scene = workdir.load_scene(MANIFEST["scene_id"])
    split = workdir.load_split(MANIFEST["scene_id"], SPLIT["split_id"])
    plan = resolve(
        Approach.model_validate(APPROACH), scene.manifest, split, registry=make_registry()
    )
    plan.quick = True
    run_dir = create_run(plan, workdir, scene, split)
    record = files.load(run_dir / "d2s" / "run.json", RunRecord)
    assert record.approach.quick is True
    assert record.schema_version == "d2s-run/0.4"


def test_cache_shared_between_runs(workdir: Workdir) -> None:
    registry = make_registry()
    first = execute_run(new_run(workdir, registry), workdir, registry)
    record = execute_run(new_run(workdir, registry), workdir, registry)
    assert CALLS == {"init.toy": 1, "train.toy": 2}
    assert record.stages[0].cache_hit is True
    assert record.stages[0].duration_s == 0
    # run sau ghi thời gian lần chạy gốc, đọc từ artifact.json trong cache
    original = record.stages[0].reused_duration_s
    assert original is not None and 0 <= original <= first.stages[0].duration_s


def test_cache_key_changes_with_params(workdir: Workdir) -> None:
    registry = make_registry()
    first = execute_run(new_run(workdir, registry), workdir, registry)
    approach = copy.deepcopy(APPROACH)
    approach["stages"][0]["params"]["num_points"] = 5
    second = execute_run(new_run(workdir, registry, approach), workdir, registry)
    assert first.stages[0].cache_key != second.stages[0].cache_key
    assert CALLS["init.toy"] == 2


def test_failure_then_resume(workdir: Workdir) -> None:
    registry = make_registry()
    run_dir = new_run(workdir, registry)
    BEHAVIOUR["fail"] = True
    record = execute_run(run_dir, workdir, registry)
    assert record.status == "failed"
    assert record.stages[1].status == "failed"
    assert record.stages[1].error.code == "stage_failed"
    assert "boom" in record.stages[1].error.message
    assert "RuntimeError: boom" in (run_dir / "d2s" / "log.txt").read_text()
    assert not (run_dir / "d2s" / "stages" / "train.toy" / "done").exists()
    init_duration = record.stages[0].duration_s
    failed_train_duration = record.stages[1].duration_s

    BEHAVIOUR.clear()
    record = execute_run(run_dir, workdir, registry)
    assert record.status == "succeeded"
    assert record.stages[1].error is None
    assert CALLS == {"init.toy": 1, "train.toy": 2}
    # stage đã xong ở lần trước giữ nguyên số đo
    assert record.stages[0].duration_s == init_duration
    # stage chạy lại cộng dồn thời gian của lần lỗi và lần chạy tiếp
    assert record.stages[1].duration_s >= failed_train_duration
    assert record.stages[0].cache_hit is False


def test_done_stage_skipped_on_resume(workdir: Workdir) -> None:
    registry = make_registry()
    run_dir = new_run(workdir, registry)
    execute_run(run_dir, workdir, registry)
    execute_run(run_dir, workdir, registry)
    assert CALLS == {"init.toy": 1, "train.toy": 1}


def test_wrong_outputs_fail_the_stage(workdir: Workdir) -> None:
    registry = make_registry()
    BEHAVIOUR["wrong_output"] = True
    record = execute_run(new_run(workdir, registry), workdir, registry)
    assert record.status == "failed"
    assert "khai báo" in record.stages[1].error.message


def test_interrupt_marks_cancelled(workdir: Workdir) -> None:
    registry = make_registry()
    run_dir = new_run(workdir, registry)
    BEHAVIOUR["interrupt"] = True
    with pytest.raises(KeyboardInterrupt):
        execute_run(run_dir, workdir, registry)
    record = files.load(run_dir / "d2s" / "run.json", RunRecord)
    assert record.status == "cancelled"
    assert record.stages[1].status == "cancelled"


def test_failed_cacheable_stage_leaves_no_partial(workdir: Workdir) -> None:
    registry = make_registry()

    def broken(*args: object) -> dict[str, Path]:
        raise ValueError("bad init")

    registry.get("init.toy").run = broken  # type: ignore[method-assign]
    record = execute_run(new_run(workdir, registry), workdir, registry)
    assert record.stages[0].status == "failed"
    assert list(workdir.cache_dir.rglob("*.partial")) == []


def test_cache_store_busy_and_stale(tmp_path: Path) -> None:
    store = CacheStore(tmp_path)
    key = "nuscenes_scene-0061/init.toy@0.1.0-0123abcd"
    partial = store.begin(key)
    # tiến trình khác còn sống đang giữ khoá
    (partial / ".owner").write_text(str(os.getppid()))
    with pytest.raises(CacheBusyError):
        store.begin(key)
    # tiến trình đã chết: thư mục .partial bỏ dở được dọn và tạo lại
    (partial / ".owner").write_text("999999999")
    (partial / "junk").write_text("x")
    partial = store.begin(key)
    assert not (partial / "junk").exists()
    (partial / "artifact.json").write_text(json.dumps({}))
    final = store.commit(partial)
    assert store.lookup(key) == final
    assert not (final / ".owner").exists()


def test_workdir_lookups(workdir: Workdir) -> None:
    registry = make_registry()
    run_dir = new_run(workdir, registry)
    assert workdir.find_run(run_dir.name) == run_dir
    with pytest.raises(WorkdirError):
        workdir.find_run("20260101-000000-toy-ffff")
    with pytest.raises(WorkdirError, match="ingest"):
        workdir.load_scene("nuscenes_scene-9999")
    with pytest.raises(WorkdirError, match="split create"):
        workdir.load_split(MANIFEST["scene_id"], "every4_front1")


def test_cancel_before_start_and_resume(workdir: Workdir) -> None:
    registry = make_registry()
    run_dir = new_run(workdir, registry)
    run_record = request_cancel(run_dir)
    assert run_record.status == "pending"  # chưa chạy: yêu cầu nằm chờ trong d2s/cancel
    record = execute_run(run_dir, workdir, registry)
    assert record.status == "cancelled"
    assert CALLS == {}
    assert not (run_dir / "d2s" / "cancel").exists()
    assert not (run_dir / "d2s" / "pid").exists()
    assert execute_run(run_dir, workdir, registry).status == "succeeded"


def test_cancel_stops_running_subprocess(workdir: Workdir) -> None:
    registry = make_registry()

    def slow(self: Stage, ctx: StageContext, inputs: dict, params: BaseModel) -> dict:
        (ctx.output_dir / ".." / ".." / "cancel").resolve().write_text("now")
        run_logged(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            ctx.output_dir / "log.txt",
            should_stop=ctx.should_stop,
        )
        return {}

    registry.get("train.toy").run = slow  # type: ignore[method-assign]
    run_dir = new_run(workdir, registry)
    started = time.monotonic()
    record = execute_run(run_dir, workdir, registry)
    assert time.monotonic() - started < 15
    assert record.status == "cancelled"
    assert record.stages[1].status == "cancelled"
    assert "đã dừng" in (run_dir / "d2s" / "stages" / "train.toy" / "log.txt").read_text()


def test_cancel_stale_running_run(workdir: Workdir) -> None:
    registry = make_registry()
    run_dir = new_run(workdir, registry)
    record = files.load(run_dir / "d2s" / "run.json", RunRecord)
    record.status = "running"
    record.stages[0].status = "running"
    files.dump(record, run_dir / "d2s" / "run.json")
    (run_dir / "d2s" / "pid").write_text("999999999")  # tiến trình đã chết
    assert not run_is_active(run_dir)
    cancelled = request_cancel(run_dir)
    assert cancelled.status == "cancelled" and cancelled.stages[0].status == "cancelled"


def test_reset_stage_reruns_only_that_stage(workdir: Workdir) -> None:
    registry = make_registry()
    run_dir = new_run(workdir, registry)
    execute_run(run_dir, workdir, registry)
    reset_stage(run_dir, "train.toy", registry)
    first = files.load(run_dir / "d2s" / "run.json", RunRecord).stages[1].duration_s
    record = execute_run(run_dir, workdir, registry)
    assert record.status == "succeeded"
    assert CALLS == {"init.toy": 1, "train.toy": 2}
    # chạy lại từ đầu thì đo lại, không cộng dồn với lần trước (mỗi lần xuất lại không làm tăng
    # thời gian dựng cảnh)
    assert record.stages[1].duration_s < first * 1.9 + 0.05


def test_lost_cache_is_not_recomputed_when_no_later_stage_runs(workdir: Workdir) -> None:
    """Cache prep bị dọn: chạy lại run đã xong không tính lại prep (như chỉ xuất lại một stage)."""
    registry = make_registry()
    run_dir = new_run(workdir, registry)
    execute_run(run_dir, workdir, registry)
    shutil.rmtree(workdir.cache_dir)
    record = execute_run(run_dir, workdir, registry)
    assert record.status == "succeeded"
    assert CALLS == {"init.toy": 1, "train.toy": 1}


def test_lost_cache_is_recomputed_when_a_later_stage_needs_it(workdir: Workdir) -> None:
    """Cache prep bị dọn và stage sau phải chạy lại: prep được tính lại để có đầu vào."""
    registry = make_registry()
    run_dir = new_run(workdir, registry)
    execute_run(run_dir, workdir, registry)
    shutil.rmtree(workdir.cache_dir)
    reset_stage(run_dir, "train.toy", registry)
    record = execute_run(run_dir, workdir, registry)
    assert record.status == "succeeded"
    assert CALLS == {"init.toy": 2, "train.toy": 2}


def test_pid_from_another_machine_is_not_active(workdir: Workdir) -> None:
    """File pid kéo về từ Kaggle (máy khác) không làm run bị coi là đang chạy."""
    run_dir = new_run(workdir, make_registry())
    pid_file = run_dir / "d2s" / "pid"
    pid_file.write_text(f"{os.getpid()} {platform.node()}\n")
    assert run_is_active(run_dir)  # đúng máy này, tiến trình còn sống
    pid_file.write_text(f"{os.getpid()} kaggle-host\n")
    assert not run_is_active(run_dir)


def test_execute_refuses_a_run_already_running(workdir: Workdir) -> None:
    """Hai tiến trình không được chạy cùng một run."""
    registry = make_registry()
    run_dir = new_run(workdir, registry)
    (run_dir / "d2s" / "pid").write_text(f"{os.getpid()} {platform.node()}\n")
    with pytest.raises(RunActiveError):
        execute_run(run_dir, workdir, registry=registry)


def test_broken_run_json_does_not_break_listing(workdir: Workdir) -> None:
    from drive2sim.engine.run import list_runs

    registry = make_registry()
    good = new_run(workdir, registry)
    bad = workdir.runs_dir / MANIFEST["scene_id"] / "toy" / "20260101-000000-toy-dead" / "d2s"
    bad.mkdir(parents=True)
    (bad / "run.json").write_text("{not json")
    assert [r.run_id for r in list_runs(workdir)] == [good.name]


def test_cancel_file_does_not_outlive_the_run(workdir: Workdir) -> None:
    registry = make_registry()
    run_dir = new_run(workdir, registry)
    execute_run(run_dir, workdir, registry)
    (run_dir / "d2s" / "cancel").write_text("late\n")  # huỷ đến muộn, sau khi stage cuối xong
    reset_stage(run_dir, "train.toy", registry)
    assert execute_run(run_dir, workdir, registry).status == "cancelled"
    assert not (run_dir / "d2s" / "cancel").exists()
    reset_stage(run_dir, "train.toy", registry)
    assert execute_run(run_dir, workdir, registry).status == "succeeded"


def test_invalid_params_fail_the_run_instead_of_leaving_it_running(workdir: Workdir) -> None:
    registry = make_registry()
    run_dir = new_run(workdir, registry)
    record = files.load(run_dir / "d2s" / "run.json", RunRecord)
    record.stages[1].params = {"not_a_param": 1}  # code của stage đã đổi từ lúc tạo run
    files.dump(record, run_dir / "d2s" / "run.json")
    result = execute_run(run_dir, workdir, registry)
    assert result.status == "failed" and result.stages[1].status == "failed"
    assert files.load(run_dir / "d2s" / "run.json", RunRecord).status == "failed"


def test_begin_or_wait_uses_result_of_other_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Có D2S_CACHE_WAIT_S: khoá đang bị tiến trình khác ghi thì chờ, xong thì dùng lại kết quả."""
    from drive2sim.engine import run as run_module

    store = CacheStore(tmp_path)
    key = "nuscenes_scene-0061/init.toy@0.1.0-0123abcd"
    partial = store.begin(key)
    (partial / ".owner").write_text(str(os.getppid()))  # tiến trình khác còn sống
    with pytest.raises(CacheBusyError):  # không đặt biến: lỗi ngay như trước
        run_module._begin_or_wait(store, key)

    def other_finishes(_seconds: float) -> None:
        (partial / "artifact.json").write_text("{}")
        store.commit(partial)

    monkeypatch.setenv(run_module.CACHE_WAIT_ENV, "3600")
    monkeypatch.setattr(run_module.time, "sleep", other_finishes)
    assert run_module._begin_or_wait(store, key) is None
    assert store.lookup(key) is not None


@pytest.mark.skipif(not Path("/proc/self/cmdline").exists(), reason="cần /proc")
def test_execute_run_stops_viewer_gpu_process_first(workdir: Workdir) -> None:
    """Trang Xem 3D còn giữ tiến trình GPU thì run trên máy tắt nó trước khi chạy stage."""
    import subprocess

    from drive2sim.engine import gpu_process

    marker = "d2s_fake_frame_server"
    process = subprocess.Popen(
        [sys.executable, "-c", f"import time; time.sleep(60)  # {marker}"],
        start_new_session=True,
    )
    try:
        gpu_process.record(workdir, process.pid, marker, "20261116-000000-omnire-abcd")
        events: list[dict] = []
        registry = make_registry()
        record = execute_run(new_run(workdir, registry), workdir, registry, sink=events.append)
        assert record.status == "succeeded"
        assert process.wait(timeout=5) is not None
        assert any(e.get("event") == "log" and marker in e.get("message", "") for e in events)
    finally:
        process.kill()


def test_summary_follows_successful_eval_order(workdir: Workdir) -> None:
    run_dir = new_run(workdir, make_registry())
    record_path = run_dir / "d2s" / "run.json"
    record = files.load(record_path, RunRecord)
    stages = run_dir / "d2s" / "stages"
    assert summary_path(run_dir) is None
    record.stages.extend(
        [
            StageRecord(stage_id="eval.standard", status="succeeded"),
            StageRecord(stage_id="eval.xsim", status="running"),
        ]
    )
    files.dump(record, record_path)
    assert summary_path(run_dir) == stages / "eval.standard" / "summary.json"
    record.stages[-1].status = "succeeded"
    files.dump(record, record_path)
    assert summary_path(run_dir) == stages / "eval.xsim" / "summary.json"


def test_reset_stage_overrides_params(workdir: Workdir) -> None:
    """``d2s export video --fps 30``: tham số mới ghép lên tham số đã lưu, rồi kiểm tra lại."""
    from drive2sim.engine.resolve import ResolveError

    registry = make_registry()
    run_dir = new_run(workdir, registry)
    execute_run(run_dir, workdir, registry)
    record = reset_stage(run_dir, "init.toy", registry, params={"num_points": 7})
    assert record.stages[0].params["num_points"] == 7
    assert execute_run(run_dir, workdir, registry).status == "succeeded"
    with pytest.raises(ResolveError):
        reset_stage(run_dir, "init.toy", registry, params={"bogus": 1})


def test_insert_stage_reruns_only_stages_that_use_it(workdir: Workdir) -> None:
    """Stage chèn giữa run: đứng ngay sau ``after``, stage dùng kết quả của nó chạy lại."""

    def refine_run(
        self: Stage, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        CALLS["train.toy_refine"] = CALLS.get("train.toy_refine", 0) + 1
        source = (inputs["points"] / "points_init.npz").read_text()
        (ctx.output_dir / "points_init.npz").write_text(f"refined {source}")
        return {"points": ctx.output_dir}

    registry = make_registry()
    body = {
        "version": "0.1.0",
        "inputs": {"points": "points_init"},
        "outputs": {"points": "points_init"},
        "run": refine_run,
    }
    registry.register("train.toy_refine")(type("TrainToyRefineStage", (Stage,), body))
    run_dir = new_run(workdir, registry)
    execute_run(run_dir, workdir, registry)
    with pytest.raises(ResolveError):
        insert_stage(run_dir, "train.toy_refine", "missing.toy", registry)
    record = insert_stage(run_dir, "train.toy_refine", "init.toy", registry)
    assert [s.stage_id for s in record.stages] == ["init.toy", "train.toy_refine", "train.toy"]
    assert [s.status for s in record.stages] == ["succeeded", "pending", "pending"]
    record = execute_run(run_dir, workdir, registry)
    assert record.status == "succeeded"
    assert CALLS == {"init.toy": 1, "train.toy_refine": 1, "train.toy": 2}
    model = (run_dir / "d2s" / "stages" / "train.toy" / "model.txt").read_text()
    assert model.startswith("trained on refined ")


def test_summary_skips_auxiliary_eval_without_summary(workdir: Workdir) -> None:
    run_dir = new_run(workdir, make_registry())
    record_path = run_dir / "d2s" / "run.json"
    record = files.load(record_path, RunRecord)
    record.stages.extend(
        [
            StageRecord(stage_id="eval.xsim", status="succeeded"),
            StageRecord(stage_id="eval.ply", status="succeeded"),
        ]
    )
    files.dump(record, record_path)
    native = run_dir / "d2s" / "stages" / "eval.xsim" / "summary.json"
    native.parent.mkdir(parents=True)
    native.write_text("{}")
    assert summary_path(run_dir) == native


def test_saved_mask_changes_cache_and_runs_keep_their_snapshot(workdir: Workdir) -> None:
    from drive2sim.engine.run import plan_cache_keys

    registry = make_registry()
    scene = workdir.load_scene(MANIFEST["scene_id"])
    split = workdir.load_split(scene.scene_id, SPLIT["split_id"])
    masks = scene.root / "ego_masks"
    masks.mkdir()
    mask = masks / f"{scene.manifest.cameras[0].camera_id}.png"
    mask.write_bytes(b"first mask")
    plan = resolve(Approach.model_validate(APPROACH), scene.manifest, split, registry=registry)
    preview = plan_cache_keys(plan, scene, split, registry)
    first = new_run(workdir, registry)
    mask.write_bytes(b"second mask")
    second = new_run(workdir, registry)
    old = execute_run(first, workdir, registry)
    new = execute_run(second, workdir, registry)
    assert old.status == new.status == "succeeded"
    assert old.stages[0].cache_key == preview[0]
    assert old.stages[0].cache_key != new.stages[0].cache_key
    assert old.scene_mask_digest != new.scene_mask_digest
    assert (first / "d2s" / "scene_masks" / mask.name).read_bytes() == b"first mask"
    assert (
        workdir.root / ".runtime" / old.run_id / "scene_view" / "000" / "ego_masks" / mask.name
    ).read_bytes() == b"first mask"


def test_remote_bundle_carries_masks_even_when_scene_dataset_is_old(
    workdir: Workdir, tmp_path: Path
) -> None:
    from drive2sim.ingest.ego_masks import mask_digest
    from drive2sim.kaggle.bundle import materialize, write_bundle

    registry = make_registry()
    scene = workdir.load_scene(MANIFEST["scene_id"])
    (scene.root / "ego_masks").mkdir()
    name = scene.manifest.cameras[0].camera_id + ".png"
    (scene.root / "ego_masks" / name).write_bytes(b"local correction")
    run = new_run(workdir, registry)
    bundle = write_bundle(run, workdir, "alice/old-dataset")
    (scene.root / "ego_masks" / name).write_bytes(b"old dataset mask")
    remote = Workdir(tmp_path / "remote")
    target = materialize(bundle, remote, workdir.data_dir)
    assert (target / "d2s" / "scene_masks" / name).read_bytes() == b"local correction"
    record = execute_run(target, remote, registry)
    assert record.status == "succeeded"
    view = remote.root / ".runtime" / record.run_id / "scene_view" / "000"
    assert mask_digest(view, scene.manifest) == record.scene_mask_digest


def test_registry_rejects_cacheable_with_keep_outputs() -> None:
    registry = StageRegistry()

    class PrepBadStage(Stage):
        version = "0.1.0"
        cacheable = True
        keep_outputs = True
        inputs = {"scene": "scene"}
        outputs = {"masks": "masks"}

        def run(
            self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
        ) -> dict[str, Path]:
            return {"masks": ctx.output_dir}

    with pytest.raises(ValueError, match="keep_outputs"):
        registry.register("prep.bad")(PrepBadStage)


def test_keep_outputs_preserves_subdirs_and_insert_clears_them(workdir: Workdir) -> None:
    class KeepParams(BaseModel):
        render_id: str = "r1"

    def keep_run(
        self: Stage, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        assert isinstance(params, KeepParams)
        sub = ctx.output_dir / params.render_id
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "novel.mp4").write_text(params.render_id)
        return {"videos": ctx.output_dir}

    def refine_run(
        self: Stage, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        (ctx.output_dir / "model.txt").write_text("refined")
        return {"model": ctx.output_dir}

    registry = make_registry()
    registry.register("render.keep")(
        type(
            "RenderKeepStage",
            (Stage,),
            {
                "version": "0.1.0",
                "keep_outputs": True,
                "inputs": {"model": "model"},
                "outputs": {"videos": "videos"},
                "Params": KeepParams,
                "run": keep_run,
            },
        )
    )
    registry.register("train.refine")(
        type(
            "TrainRefineStage",
            (Stage,),
            {
                "version": "0.1.0",
                "inputs": {"model": "model"},
                "outputs": {"model": "model"},
                "run": refine_run,
            },
        )
    )

    run_dir = new_run(workdir, registry)
    execute_run(run_dir, workdir, registry)

    # Hai lần reset_stage trên stage keep_outputs: cả hai thư mục con đều còn nguyên.
    reset_stage(run_dir, "render.keep", registry, params={"render_id": "first"})
    assert execute_run(run_dir, workdir, registry).status == "succeeded"
    reset_stage(run_dir, "render.keep", registry, params={"render_id": "second"})
    assert execute_run(run_dir, workdir, registry).status == "succeeded"
    stage_dir = run_dir / "d2s" / "stages" / "render.keep"
    assert (stage_dir / "first" / "novel.mp4").read_text() == "first"
    assert (stage_dir / "second" / "novel.mp4").read_text() == "second"

    # Stage thường (keep_outputs = False) vẫn bị xoá khi reset_stage.
    marker = run_dir / "d2s" / "stages" / "train.toy" / "old.txt"
    marker.write_text("old")
    reset_stage(run_dir, "train.toy", registry)
    assert not marker.exists()
    assert execute_run(run_dir, workdir, registry).status == "succeeded"

    # Chèn stage đổi model phía trước -> insert_stage xoá toàn bộ thư mục render.keep.
    insert_stage(run_dir, "train.refine", "train.toy", registry)
    assert not (stage_dir / "first").exists()
    assert not (stage_dir / "second").exists()


def test_auxiliary_stage_failure_or_cancel_keeps_run_succeeded(workdir: Workdir) -> None:
    """Stage có ``affects_run_status = False`` lỗi hoặc huỷ không kéo run đã xong sang lỗi."""
    from drive2sim.engine.stage import StageCancelledError

    class AuxParams(BaseModel):
        mode: str = "fail"

    def aux_run(
        self: Stage, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        assert isinstance(params, AuxParams)
        if params.mode == "cancel":
            raise StageCancelledError("cancelled")
        raise RuntimeError("hết VRAM")

    registry = make_registry()
    registry.register("render.aux")(
        type(
            "RenderAuxStage",
            (Stage,),
            {
                "version": "0.1.0",
                "keep_outputs": True,
                "affects_run_status": False,
                "inputs": {"model": "model"},
                "outputs": {"videos": "videos"},
                "Params": AuxParams,
                "run": aux_run,
            },
        )
    )

    run_dir = new_run(workdir, registry)
    assert execute_run(run_dir, workdir, registry).status == "succeeded"

    # 1. Stage phụ lỗi: bản thân stage là failed + có error, nhưng run vẫn succeeded.
    events_fail: list[dict] = []
    reset_stage(run_dir, "render.aux", registry, params={"mode": "fail"})
    rec_fail = execute_run(run_dir, workdir, registry, sink=events_fail.append)
    assert rec_fail.status == "succeeded"
    aux_stage = rec_fail.stages[-1]
    assert aux_stage.stage_id == "render.aux"
    assert aux_stage.status == "failed"
    assert aux_stage.error is not None and "hết VRAM" in aux_stage.error.message
    done_fail = [e for e in events_fail if e["event"] == "done"]
    assert done_fail and done_fail[-1]["status"] == "succeeded"

    # 2. Stage phụ bị huỷ: stage là cancelled, nhưng run vẫn succeeded.
    events_cancel: list[dict] = []
    reset_stage(run_dir, "render.aux", registry, params={"mode": "cancel"})
    rec_cancel = execute_run(run_dir, workdir, registry, sink=events_cancel.append)
    assert rec_cancel.status == "succeeded"
    assert rec_cancel.stages[-1].status == "cancelled"
    done_cancel = [e for e in events_cancel if e["event"] == "done"]
    assert done_cancel and done_cancel[-1]["status"] == "succeeded"

    # 2b. Huỷ khi stage phụ còn đang pending (trước khi duyệt tới nó): run vẫn succeeded.
    events_queued: list[dict] = []
    reset_stage(run_dir, "render.aux", registry, params={"mode": "fail"})
    (run_dir / "d2s" / "cancel").write_text("cancel\n", encoding="utf-8")
    rec_queued = execute_run(run_dir, workdir, registry, sink=events_queued.append)
    assert rec_queued.status == "succeeded"
    assert rec_queued.stages[-1].status == "cancelled"
    assert not (run_dir / "d2s" / "cancel").exists()
    done_queued = [e for e in events_queued if e["event"] == "done"]
    assert done_queued and done_queued[-1]["status"] == "succeeded"

    # 3. Stage thường (affects_run_status = True) lỗi vẫn chuyển cả run sang failed.
    BEHAVIOUR["fail"] = True
    bad_run = new_run(workdir, registry)
    rec_bad = execute_run(bad_run, workdir, registry)
    assert rec_bad.status == "failed"
