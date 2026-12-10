"""Tạo một run và chạy lần lượt các stage của nó.

Một *run* là một lần chạy một approach trên một cảnh, với một split và một bộ tham số (SPEC
mục 3). File này làm bước 3–5 của engine (ARCHITECTURE mục 4.5): tạo thư mục run, ghi
``d2s/run.json``, rồi chạy từng stage và cập nhật trạng thái.

File này chứa:
- ``create_run``: nhận ``Plan`` từ ``resolve.py``, tạo thư mục
  ``runs/<scene_id>/<approach_id>/<run_id>/`` và ghi ``d2s/run.json`` (mọi stage ở trạng thái
  ``pending``) cùng ``d2s/env.json``.
- ``execute_run``: chạy hoặc chạy tiếp một run đã tạo. Stage có cache thì tìm trong ``cache/``
  trước; stage không cache thì ghi vào ``d2s/stages/<stage_id>/`` và đánh dấu xong bằng file
  ``done``. Mỗi khi một stage đổi trạng thái, ``run.json`` được ghi lại và một sự kiện được phát
  ra cho CLI hoặc Studio.
- ``list_runs``, ``load_summary``, ``summary_path``: đọc các run đã có và kết quả đánh giá.
- ``request_cancel``, ``run_is_active``: huỷ một run, biết run còn chạy không.
- ``reset_stage``: chạy lại hoặc thêm một stage (cho ``d2s export``).
- ``EventSink``: kiểu của hàm nhận sự kiện tiến độ (cùng dạng với sự kiện SSE, CONTRACTS mục
  11.4).

Nhờ cache và file ``done``, chạy lại một run dở (``d2s run resume``, hoặc phiên Kaggle bị ngắt)
chỉ làm tiếp phần còn thiếu. Stage lỗi làm run dừng ở trạng thái ``failed``, lỗi ghi vào
``run.json`` và traceback ghi vào ``d2s/log.txt``. Định dạng các file ở CONTRACTS mục 5 và 6.
"""

import functools
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from drive2sim import paths
from drive2sim.core import files, identifiers
from drive2sim.core.schema import (
    SCHEMA_VERSIONS,
    Approach,
    ArtifactRecord,
    EnvRecord,
    ErrorInfo,
    Machine,
    Producer,
    RunApproach,
    RunRecord,
    Split,
    StageRecord,
    Summary,
)
from drive2sim.engine import gpu_process
from drive2sim.engine.cache import (
    ARTIFACT_FILE,
    CacheBusyError,
    CacheStore,
    input_key_for_run_stage,
    input_key_for_scene,
    input_key_for_split,
)
from drive2sim.engine.environment import MissingModuleError
from drive2sim.engine.machine import current_machine, package_versions, same_machine
from drive2sim.engine.registry import REGISTRY, StageRegistry
from drive2sim.engine.resolve import (
    Plan,
    ResolveError,
    require_enabled,
    validate_params,
    wire_inputs,
)
from drive2sim.engine.stage import SCENE_INPUT, Scene, StageCancelledError
from drive2sim.engine.workdir import KAGGLE_SCENE_FILE, Workdir, WorkdirError
from drive2sim.ingest.ego_masks import mask_digest, snapshot_masks

D2S_DIR = "d2s"
RUN_FILE = "run.json"
ENV_FILE = "env.json"
DONE_FILE = "done"
LOG_FILE = "log.txt"
CANCEL_FILE = "cancel"  # có file này trong d2s/ nghĩa là người dùng yêu cầu huỷ run
# "<pid> <tên máy>" của tiến trình đang chạy run; có file chưa chắc run còn chạy (run_is_active)
PID_FILE = "pid"


CACHE_WAIT_ENV = "D2S_CACHE_WAIT_S"
"""Số giây tối đa chờ khi tiến trình khác đang ghi cùng khoá cache; không đặt thì báo lỗi ngay.

Notebook Kaggle chạy hai run song song (mỗi run một GPU, CONTRACTS mục 9.2) đặt biến này: hai run
cùng cảnh cần cùng mask, SMPL thì run sau chờ run trước ghi xong rồi dùng lại, thay vì lỗi.
"""
CACHE_WAIT_POLL_S = 30


def _begin_or_wait(cache: CacheStore, key: str) -> Optional[Path]:
    """``cache.begin(key)``; khoá đang được tiến trình khác ghi thì chờ theo ``CACHE_WAIT_ENV``.

    Returns:
        Thư mục ``.partial`` để ghi, hoặc ``None`` khi tiến trình kia đã ghi xong trong lúc chờ.

    Raises:
        CacheBusyError: Khi không được chờ, hoặc chờ quá thời gian.
    """
    deadline = time.monotonic() + float(os.environ.get(CACHE_WAIT_ENV, "") or 0)
    while True:
        try:
            return cache.begin(key)
        except CacheBusyError:
            if time.monotonic() >= deadline:
                raise
        time.sleep(CACHE_WAIT_POLL_S)
        if cache.lookup(key) is not None:
            return None


class RunActiveError(RuntimeError):
    """Run đang được một tiến trình khác chạy; không chạy thêm lần nữa cùng lúc."""


# Nhận một sự kiện dạng {"event": ..., "run_id": ..., ...} như SSE (CONTRACTS mục 11.4).
EventSink = Callable[[dict[str, object]], None]


def _ignore_event(event: dict[str, object]) -> None:
    """Nhận một sự kiện và bỏ qua nó; là giá trị mặc định khi không ai theo dõi run.

    Args:
        event: Sự kiện tiến độ.
    """


def _now_utc() -> datetime:
    """Trả về thời điểm hiện tại theo giờ UTC, dùng cho các trường ``*_utc`` (CONTRACTS 10.3)."""
    return datetime.now(timezone.utc)


@functools.lru_cache(maxsize=1)
def code_commit() -> str:
    """Đọc commit hiện tại của repo chứa package, để ghi vào ``env.json`` và ``artifact.json``.

    Ghi commit giúp biết kết quả được tạo bằng phiên bản code nào, để chạy lại được. Kết quả được
    nhớ sau lần gọi đầu, vì commit không đổi trong lúc chạy.

    Returns:
        Mã commit ngắn, ví dụ ``"35bc590"``; ``"unknown"`` nếu không có git hoặc không phải repo.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(paths.PACKAGE_DIR), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _peak_vram_mb() -> int:
    """Đọc lượng VRAM cao nhất đã dùng từ lần gọi trước, rồi đặt lại bộ đếm.

    Engine gọi hàm này trước mỗi stage (để đặt lại) và sau mỗi stage (để đọc), nên giá trị đọc
    được là VRAM cao nhất của riêng stage đó. Hàm chỉ dùng PyTorch nếu stage đã import nó, để
    engine không phải nạp PyTorch khi chạy các stage không cần GPU.

    Returns:
        VRAM cao nhất tính bằng megabyte; ``0`` nếu không có PyTorch hoặc không có GPU.
    """
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return 0
    peak = int(torch.cuda.max_memory_allocated() // (1024 * 1024))
    torch.cuda.reset_peak_memory_stats()
    return peak


def _artifact_duration(output_dir: Path) -> Optional[float]:
    """Đọc thời gian lần chạy gốc trong ``artifact.json`` của một kết quả trong cache.

    Returns:
        Số giây; ``None`` nếu file không ghi (cache tạo trước ``d2s-artifact/0.2``) hoặc lỗi.
    """
    try:
        return files.load(output_dir / ARTIFACT_FILE, ArtifactRecord).duration_s
    except (OSError, ValueError):
        return None


def _env_record(executor: str) -> EnvRecord:
    """Thu thập thông tin môi trường đang chạy run, để ghi vào ``d2s/env.json``.

    Thông tin này giúp chạy lại run trên máy khác (SPEC mục 11). Trường nào không đọc được, ví
    dụ phiên bản PyTorch khi PyTorch chưa được import, thì để trống (CONTRACTS mục 6.4).

    Args:
        executor: Nơi chạy, ``local``, ``kaggle`` hoặc ``colab``.

    Returns:
        Bản ghi ``env.json``.
    """
    return EnvRecord(
        schema_version=SCHEMA_VERSIONS["env"],
        code_commit=code_commit(),
        python=platform.python_version(),
        executor=executor,
        **package_versions(),
    )


def record_machine(run_dir: Path) -> Machine:
    """Cập nhật ``d2s/env.json`` theo máy đang bắt đầu chạy (hoặc chạy tiếp) run.

    Phiên bản code, Python, gói và tên GPU lấy theo máy này; máy chưa có trong ``machines`` thì
    được thêm vào cuối. Gọi ở đầu ``execute_run``, nên với run Kaggle đây là máy của notebook.

    Args:
        run_dir: Thư mục run.

    Returns:
        Máy đang chạy, để ghi các stage chạy trên nó (``record_stage_machine``).
    """
    path = run_dir / D2S_DIR / ENV_FILE
    try:
        previous = files.load(path, EnvRecord)
    except (OSError, ValueError):
        previous = None
    machine = current_machine()
    env = _env_record(previous.executor if previous else "local")
    env.seed = previous.seed if previous else None
    env.machines = list(previous.machines) if previous else []
    if not any(same_machine(machine, seen) for seen in env.machines):
        env.machines.append(machine.model_copy(update={"first_seen_utc": _now_utc()}))
    env.gpu = machine.gpu
    files.dump(env, path)
    return machine


def record_stage_machine(run_dir: Path, machine: Machine, stage_id: str) -> None:
    """Ghi stage vừa chạy thật vào ``stages`` của máy đang chạy trong ``d2s/env.json``.

    Một run có thể chạy ở nhiều máy (train trên Kaggle, xuất lại gói xem trước trên máy cá nhân);
    báo cáo lấy GPU của máy đã chạy stage train, không gộp mọi máy (``report.train_gpu``).
    """
    path = run_dir / D2S_DIR / ENV_FILE
    try:
        env = files.load(path, EnvRecord)
    except (OSError, ValueError):
        return
    for seen in env.machines:
        if same_machine(machine, seen):
            if stage_id not in seen.stages:
                seen.stages.append(stage_id)
            files.dump(env, path)
            return


def create_run(
    plan: Plan,
    workdir: Workdir,
    scene: Scene,
    split: Split,
    executor: str = "local",
    run_id: Optional[str] = None,
) -> Path:
    """Tạo thư mục cho một run mới và ghi ``d2s/run.json``, ``d2s/env.json``.

    ``run.json`` lưu đầy đủ lựa chọn của các mục cấu hình và tham số đã gộp của từng stage, để
    ``execute_run`` chạy hoặc chạy tiếp mà không cần đọc lại file approach (file approach có
    thể đã bị sửa sau đó). Hàm này chưa chạy stage nào; gọi ``execute_run`` sau đó.

    Args:
        plan: Kết quả của ``resolve``.
        workdir: Thư mục làm việc.
        scene: Cảnh của run.
        split: Split của run.
        executor: Nơi chạy, ``local``, ``kaggle`` hoặc ``colab``.
        run_id: Định danh run; mặc định sinh mới dạng
            ``YYYYMMDD-HHMMSS-<approach_id>-<4 hex>`` (CONTRACTS mục 10.1).

    Returns:
        Thư mục run vừa tạo, ví dụ ``runs/nuscenes_scene-0061/omnire/20261112-081000-omnire-a1b2``.

    Raises:
        FileExistsError: Nếu thư mục run đã tồn tại.
        WorkdirError: Nếu cảnh chỉ có trên Kaggle mà ``executor`` không phải ``kaggle``.
    """
    if executor != "kaggle" and (scene.root / KAGGLE_SCENE_FILE).is_file():
        raise WorkdirError(
            f"cảnh {scene.scene_id} chỉ có trên Kaggle (ingest bằng d2s kaggle ingest, máy không "
            "có ảnh và LiDAR); chạy run bằng --executor kaggle"
        )
    run_id = run_id or identifiers.make_run_id(plan.approach_id)
    run_dir = workdir.run_dir(scene.scene_id, plan.approach_id, run_id)
    (run_dir / D2S_DIR).mkdir(parents=True, exist_ok=False)
    record = RunRecord(
        schema_version=SCHEMA_VERSIONS["run"],
        run_id=run_id,
        scene_id=scene.scene_id,
        scene_mask_digest=snapshot_masks(
            scene.root, scene.manifest, run_dir / D2S_DIR / "scene_masks"
        ),
        split_id=split.split_id,
        approach=RunApproach(
            approach_id=plan.approach_id,
            version=plan.approach_version,
            preset=plan.preset,
            options=plan.options,
            quick=plan.quick,
        ),
        level=plan.level,
        executor=executor,
        status="pending",
        created_utc=_now_utc(),
        lidar_usage=plan.lidar_usage,
        stages=[
            StageRecord(stage_id=stage.stage_id, status="pending", params=stage.params)
            for stage in plan.stages
        ],
    )
    files.dump(record, run_dir / D2S_DIR / RUN_FILE)
    files.dump(_env_record(executor), run_dir / D2S_DIR / ENV_FILE)
    return run_dir


def plan_cache_keys(
    plan: Plan, scene: Scene, split: Split, registry: StageRegistry = REGISTRY
) -> list[Optional[str]]:
    """Khoá cache mà từng stage của một run sẽ dùng, tính giống hệt lúc chạy thật.

    Args:
        plan: Kế hoạch đã resolve.
        scene: Cảnh của run.
        split: Split của run.
        registry: Bảng stage.

    Returns:
        Mỗi stage một khoá, cùng thứ tự với ``plan.stages``; ``None`` cho stage không cache, hoặc
        stage cache nhận đầu vào từ stage không cache (khoá phụ thuộc ``run_id`` chưa có).
    """
    keys: list[Optional[str]] = []
    for stage in plan.stages:
        input_keys: list[Optional[str]] = []
        for source in stage.input_sources.values():
            if source == SCENE_INPUT:
                input_keys.append(
                    input_key_for_scene(
                        scene.scene_id,
                        scene.manifest.source.converter_version,
                        mask_digest(scene.root, scene.manifest),
                    )
                )
            elif isinstance(source, int):
                input_keys.append(keys[source])
            else:
                content = split if registry.get(stage.stage_id).split_content_key else None
                input_keys.append(input_key_for_split(split.split_id, content))
        key = None
        if stage.cacheable and None not in input_keys:
            key = identifiers.make_cache_key(
                scene.scene_id,
                stage.stage_id,
                registry.get(stage.stage_id).version,
                stage.params,
                [k for k in input_keys if k is not None],
            )
        keys.append(key)
    return keys


def preview_reuse(
    plan: Plan, scene: Scene, split: Split, workdir: Workdir, registry: StageRegistry = REGISTRY
) -> list[bool]:
    """Đoán trước stage nào của một run mới sẽ dùng lại kết quả có sẵn trong cache.

    Dùng cho ``d2s approach check`` và màn hình chọn approach của Studio, để người dùng biết
    trước phần nào chạy lại, phần nào không. Khoá cache được tính giống hệt lúc chạy thật
    (``identifiers.make_cache_key`` trên tham số và khoá đầu vào). Stage không cache luôn chạy
    trong run mới; stage có cache nhận đầu vào từ một stage không cache thì khoá phụ thuộc
    ``run_id`` chưa có, nên cũng tính là sẽ chạy.

    Args:
        plan: Kết quả của ``resolve``.
        scene: Cảnh của run.
        split: Split của run.
        workdir: Thư mục làm việc, để tìm trong ``cache/``.
        registry: Bảng stage.

    Returns:
        Mỗi stage một giá trị, cùng thứ tự với ``plan.stages``: ``True`` nếu sẽ dùng lại cache.
    """
    cache = CacheStore(workdir.cache_dir)
    keys = plan_cache_keys(plan, scene, split, registry)
    reused = [key is not None and cache.lookup(key) is not None for key in keys]
    return reused


@dataclass
class _StageContext:
    """Ngữ cảnh engine đưa cho một stage đang chạy (cài interface ``StageContext``).

    Khi stage gọi ``progress`` hoặc ``log_metric``, lớp này gắn thêm ``run_id`` và ``stage_id``
    rồi chuyển thành sự kiện cho ``sink`` (CONTRACTS mục 11.4).

    Attributes:
        output_dir: Thư mục stage ghi kết quả vào.
        scene: Cảnh của run.
        split: Split của run.
        run_id: Run đang chạy.
        stage_id: Stage đang chạy.
        sink: Hàm nhận sự kiện.
        cancel_file: File ``d2s/cancel`` của run; có file này là người dùng đã yêu cầu huỷ.
        workdir: Thư mục làm việc (``Workdir.root``).
        peak_vram_mb: VRAM cao nhất stage tự báo (``report_peak_vram``), megabyte.
    """

    output_dir: Path
    scene: Scene
    split: Split
    run_id: str
    stage_id: str
    sink: EventSink
    cancel_file: Path
    workdir: Path
    peak_vram_mb: int = 0

    def should_stop(self) -> bool:
        """Cho biết người dùng đã yêu cầu huỷ run chưa (có file ``d2s/cancel``)."""
        return self.cancel_file.exists()

    def progress(self, fraction: float, message: str = "") -> None:
        """Phát sự kiện ``progress`` của stage.

        Args:
            fraction: Phần đã xong, từ 0 đến 1; giá trị ngoài khoảng bị kẹp lại.
            message: Mô tả ngắn việc đang làm.
        """
        self.sink(
            {
                "event": "progress",
                "run_id": self.run_id,
                "stage_id": self.stage_id,
                "fraction": min(max(float(fraction), 0.0), 1.0),
                "message": message,
            }
        )

    def report_peak_vram(self, megabytes: int) -> None:
        """Nhận VRAM cao nhất do stage báo (tiến trình con); ``run_stage`` ghi vào ``run.json``."""
        self.peak_vram_mb = max(self.peak_vram_mb, int(megabytes))

    def log_metric(self, name: str, value: float, step: int) -> None:
        """Phát sự kiện ``metric`` của stage.

        Args:
            name: Tên metric, ví dụ ``"loss"``.
            value: Giá trị.
            step: Bước (iteration) ứng với giá trị.
        """
        self.sink(
            {
                "event": "metric",
                "run_id": self.run_id,
                "stage_id": self.stage_id,
                "name": name,
                "value": float(value),
                "step": int(step),
            }
        )


@dataclass
class _Runner:
    """Giữ trạng thái và làm các việc cụ thể trong lúc chạy một run.

    Chỉ dùng bên trong file này; bên ngoài gọi ``execute_run``. Khi tạo, lớp đọc manifest và
    split của run từ thư mục làm việc.

    Attributes:
        run_dir: Thư mục run.
        record: Nội dung ``run.json``, được sửa dần trong lúc chạy và ghi lại sau mỗi thay đổi.
        workdir: Thư mục làm việc.
        registry: Bảng stage.
        sink: Hàm nhận sự kiện.
        scene: Cảnh của run.
        split: Split của run.
        machine: Máy đang chạy (``record_machine``); stage chạy thật được ghi vào máy này.
    """

    run_dir: Path
    record: RunRecord
    workdir: Workdir
    registry: StageRegistry
    sink: EventSink
    scene: Scene = field(init=False)
    split: Split = field(init=False)
    machine: Optional[Machine] = None

    def __post_init__(self) -> None:
        """Đọc cảnh và split của run sau khi dataclass gán xong các trường."""
        self.scene = self.workdir.load_scene(self.record.scene_id)
        self.split = self.workdir.load_split(self.record.scene_id, self.record.split_id)
        if self.record.scene_mask_digest is not None:
            from drive2sim.stages.scene_view import build_view

            masks = self.run_dir / D2S_DIR / "scene_masks"
            if not masks.is_dir():
                raise ValueError("run thiếu bản chụp mask d2s/scene_masks")
            view = build_view(
                self.scene.root,
                self.workdir.root / ".runtime" / self.record.run_id / "scene_view",
                extra={"ego_masks": masks},
            )
            if mask_digest(view, self.scene.manifest) != self.record.scene_mask_digest:
                raise ValueError("bản chụp mask không khớp scene_mask_digest của run")
            self.scene = Scene(self.scene.scene_id, view, self.scene.manifest)

    def save(self) -> None:
        """Ghi ``record`` hiện tại ra ``d2s/run.json`` để Studio và CLI đọc được trạng thái mới."""
        files.dump(self.record, self.run_dir / D2S_DIR / RUN_FILE)

    def emit_status(self, stage_id: Optional[str], status: str) -> None:
        """Phát sự kiện ``status`` khi run hoặc một stage đổi trạng thái.

        Args:
            stage_id: Stage đổi trạng thái, hoặc ``None`` khi là trạng thái của cả run.
            status: Trạng thái mới, ví dụ ``"running"``, ``"succeeded"``.
        """
        self.sink(
            {
                "event": "status",
                "run_id": self.record.run_id,
                "stage_id": stage_id,
                "status": status,
            }
        )

    def input_key(self, kind: str, split_content_key: bool) -> str:
        """Tạo khoá cache cho đầu vào ``"scene"`` hoặc ``"split"`` của run này.

        Args:
            kind: ``"scene"`` hoặc ``"split"``.
            split_content_key: Băm nội dung split khi stage cần từng cặp ảnh.

        Returns:
            Khoá do ``input_key_for_scene`` hoặc ``input_key_for_split`` tạo.
        """
        if kind == SCENE_INPUT:
            return input_key_for_scene(
                self.scene.scene_id,
                self.scene.manifest.source.converter_version,
                self.record.scene_mask_digest,
            )
        return input_key_for_split(self.split.split_id, self.split if split_content_key else None)

    def write_artifact(
        self,
        output_dir: Path,
        stage_id: str,
        stage_record: StageRecord,
        input_keys: list[str],
        output_paths: dict[str, Path],
        duration_s: Optional[float] = None,
    ) -> None:
        """Kiểm tra đầu ra stage trả về, rồi ghi ``artifact.json`` mô tả kết quả.

        Đầu ra phải đúng tên đã khai báo, phải tồn tại và phải nằm trong ``output_dir``; sai một
        điều thì stage bị coi là lỗi. ``artifact.json`` ghi loại artifact, khoá cache, stage và
        phiên bản đã tạo ra nó, tham số, khoá các đầu vào và danh sách file (CONTRACTS mục 5.3).

        Args:
            output_dir: Thư mục kết quả của stage.
            stage_id: Stage vừa chạy.
            stage_record: Bản ghi của stage trong ``run.json``.
            input_keys: Khoá của các đầu vào.
            output_paths: Kết quả ``Stage.run`` trả về: tên đầu ra → đường dẫn.
            duration_s: Thời gian ``Stage.run`` đã chạy, giây.

        Raises:
            RuntimeError: Nếu đầu ra sai tên, không tồn tại, hoặc nằm ngoài ``output_dir``.
        """
        cls = self.registry.get(stage_id)
        if set(output_paths) != set(cls.outputs):
            raise RuntimeError(
                f"stage {stage_id} trả về đầu ra {sorted(output_paths)}, "
                f"nhưng khai báo {sorted(cls.outputs)}"
            )
        relative_files = []
        for name, path in output_paths.items():
            path = Path(path).resolve()
            if not path.exists():
                raise RuntimeError(f"stage {stage_id}: đầu ra {name!r} không tồn tại: {path}")
            try:
                relative_files.append(path.relative_to(output_dir.resolve()).as_posix())
            except ValueError:
                raise RuntimeError(
                    f"stage {stage_id}: đầu ra {name!r} nằm ngoài thư mục của stage: {path}"
                ) from None
        record = ArtifactRecord(
            schema_version=SCHEMA_VERSIONS["artifact"],
            artifact_type=next(iter(cls.outputs.values())),
            cache_key=stage_record.cache_key,
            producer=Producer(stage_id=stage_id, version=cls.version, code_commit=code_commit()),
            params=stage_record.params,
            inputs=sorted(input_keys),
            created_utc=_now_utc(),
            files=relative_files,
            duration_s=duration_s,
        )
        files.dump(record, output_dir / ARTIFACT_FILE)

    def run_stage(
        self,
        stage_record: StageRecord,
        output_dir: Path,
        inputs: dict[str, Path],
        input_keys: list[str],
    ) -> None:
        """Gọi ``run`` của stage để ghi kết quả vào ``output_dir``, rồi ghi ``artifact.json``.

        Args:
            stage_record: Bản ghi của stage trong ``run.json``, chứa tham số đã gộp.
            output_dir: Thư mục stage ghi kết quả vào (``.partial`` của cache, hoặc thư mục
                stage trong run).
            inputs: Tên đầu vào → thư mục artifact của stage nguồn.
            input_keys: Khoá của các đầu vào, ghi vào ``artifact.json``.
        """
        cls = self.registry.get(stage_record.stage_id)
        params = cls.Params.model_validate(stage_record.params)
        ctx = _StageContext(
            output_dir,
            self.scene,
            self.split,
            self.record.run_id,
            stage_record.stage_id,
            self.sink,
            self.run_dir / D2S_DIR / CANCEL_FILE,
            self.workdir.root,
        )
        started = time.monotonic()
        output_paths = cls().run(ctx, inputs, params)
        # VRAM stage tự báo (GPU chạy ở tiến trình con, engine không đo được); finish_stage giữ
        # giá trị lớn hơn giữa số này và số engine tự đo.
        stage_record.peak_vram_mb = max(stage_record.peak_vram_mb, ctx.peak_vram_mb)
        self.write_artifact(
            output_dir,
            stage_record.stage_id,
            stage_record,
            input_keys,
            output_paths,
            round(time.monotonic() - started, 3),
        )

    def execute(self) -> RunRecord:
        """Chạy lần lượt mọi stage của run, bỏ qua stage đã có kết quả.

        Với mỗi stage: lấy thư mục và khoá của các đầu vào từ stage nguồn; nếu stage có cache thì
        tính khoá cache và dùng lại kết quả nếu đã có, chưa có thì chạy vào thư mục ``.partial``
        rồi ``commit``; nếu stage không cache thì bỏ qua khi đã có file ``done``, chưa có thì
        chạy rồi ghi ``done``. Stage đã ``succeeded`` từ lần chạy trước giữ nguyên thời gian và
        VRAM đã đo.

        Returns:
            ``run.json`` sau khi chạy: ``succeeded`` nếu mọi stage xong, ``failed`` nếu một stage
            lỗi (các stage sau không chạy).

        Raises:
            KeyboardInterrupt: Khi người dùng ngắt; run và stage đang chạy được ghi
                ``cancelled`` trước khi ném lại lỗi.
        """
        stage_ids = [stage.stage_id for stage in self.record.stages]
        wiring = wire_inputs(stage_ids, self.registry)
        cache = CacheStore(self.workdir.cache_dir)
        artifact_dirs: list[Optional[Path]] = [None] * len(stage_ids)
        artifact_keys: list[Optional[str]] = [None] * len(stage_ids)

        pid_file = self.run_dir / D2S_DIR / PID_FILE
        # Hai tiến trình cùng chạy một run (Studio và lệnh d2s, hay hai lệnh) sẽ cùng ghi
        # run.json và thư mục stage; tiến trình xong trước còn xoá file pid của tiến trình kia.
        if run_is_active(self.run_dir):
            raise RunActiveError(f"run {self.record.run_id} đang chạy ở tiến trình khác")
        pid_file.write_text(f"{os.getpid()} {platform.node()}\n")
        try:
            return self._execute_stages(wiring, cache, artifact_dirs, artifact_keys)
        finally:
            pid_file.unlink(missing_ok=True)
            # Yêu cầu huỷ chỉ dành cho lần chạy này. Còn sót (huỷ lúc stage cuối không kiểm tra
            # huỷ và vẫn xong, hoặc stage lỗi trước khi kịp đọc) thì lần chạy sau (xuất lại, chạy
            # tiếp) bị huỷ ngay mà không rõ lý do.
            (self.run_dir / D2S_DIR / CANCEL_FILE).unlink(missing_ok=True)

    def _needed_stages(self, wiring: list[dict[str, object]]) -> set[int]:
        """Chỉ số các stage phải chạy, cùng mọi stage nguồn mà chúng cần đầu vào.

        Stage phải chạy là stage chưa ``succeeded``, hoặc stage không cache chưa có file ``done``.
        Từ đó lần ngược theo ``wiring``: nguồn của một stage phải chạy cũng cần thư mục kết quả.
        Stage có cache đã ``succeeded`` mà nằm ngoài tập này thì không phải tính lại khi cache của
        nó đã bị dọn.

        Args:
            wiring: Đầu vào của từng stage, như ``wire_inputs`` trả về.

        Returns:
            Tập chỉ số stage.
        """
        pending: list[int] = []
        for index, stage in enumerate(self.record.stages):
            if stage.status != "succeeded":
                pending.append(index)
                continue
            cls = self.registry.get(stage.stage_id) if stage.stage_id in self.registry else None
            done = self.run_dir / D2S_DIR / "stages" / stage.stage_id / DONE_FILE
            if cls is None or (not cls.cacheable and not done.is_file()):
                pending.append(index)
        needed: set[int] = set()
        while pending:
            index = pending.pop()
            if index in needed:
                continue
            needed.add(index)
            pending.extend(source for source in wiring[index].values() if isinstance(source, int))
        return needed

    def _execute_stages(
        self,
        wiring: list[dict[str, object]],
        cache: CacheStore,
        artifact_dirs: list[Optional[Path]],
        artifact_keys: list[Optional[str]],
    ) -> RunRecord:
        """Phần thân của ``execute``: chạy từng stage; tách ra để ``execute`` lo file ``pid``."""
        self.record.status = "running"
        self.save()
        self.emit_status(None, "running")
        # Tiến trình GPU của trang Xem 3D còn giữ model trong VRAM thì tắt trước khi chạy stage,
        # để train trên cùng GPU không hết bộ nhớ (engine/gpu_process.py).
        if any(stage.status != "succeeded" for stage in self.record.stages):
            stopped = gpu_process.stop_recorded(self.workdir)
            if stopped:
                self.sink(
                    {
                        "event": "log",
                        "run_id": self.record.run_id,
                        "stage_id": None,
                        "level": "info",
                        "message": f"đã tắt {stopped} của trang Xem 3D để giải phóng VRAM",
                    }
                )
        needed = self._needed_stages(wiring)
        for index, stage_record in enumerate(self.record.stages):
            stage_id = stage_record.stage_id
            if (self.run_dir / D2S_DIR / CANCEL_FILE).exists():
                not_done = [stage for stage in self.record.stages if stage.status != "succeeded"]
                if not_done and all(
                    stage.stage_id in self.registry
                    and not self.registry.get(stage.stage_id).affects_run_status
                    for stage in not_done
                ):
                    for aux_stage in not_done:
                        aux_stage.status = "cancelled"
                        self.emit_status(aux_stage.stage_id, "cancelled")
                    return self.cancel(not_done[-1])
                return self.cancel(None)
            # Kiểm tra lại tham số: code của stage có thể đã đổi từ lúc tạo run. Lỗi ở đây (stage
            # không còn, tham số không hợp lệ) phải kết thúc run ở "failed": nếu để lỗi bay ra
            # ngoài, run.json kẹt ở "running" mà không còn tiến trình nào chạy.
            try:
                cls = self.registry.get(stage_id)
                stage_record.params = validate_params(stage_id, stage_record.params, self.registry)
            except Exception as error:
                self.fail_stage(stage_record, error, time.monotonic())
                return self.record
            inputs: dict[str, Path] = {}
            input_keys: list[str] = []
            for input_name, source in wiring[index].items():
                if isinstance(source, int):
                    source_dir, source_key = artifact_dirs[source], artifact_keys[source]
                    assert source_key is not None
                    # Nguồn bị bỏ qua (cache đã mất, không stage nào cần chạy lại) chỉ có khoá:
                    # stage này khi đó cũng không chạy (xem _needed_stages).
                    if source_dir is not None:
                        inputs[input_name] = source_dir
                    input_keys.append(source_key)
                else:
                    input_keys.append(self.input_key(str(source), cls.split_content_key))

            started = time.monotonic()
            _peak_vram_mb()  # đặt lại bộ đếm VRAM trước stage
            ran = False
            try:
                if cls.cacheable:
                    key = identifiers.make_cache_key(
                        self.scene.scene_id, stage_id, cls.version, stage_record.params, input_keys
                    )
                    output_dir = cache.lookup(key)
                    if (
                        output_dir is None
                        and index not in needed
                        and stage_record.status == "succeeded"
                        and stage_record.cache_key == key
                    ):
                        # Kết quả cache đã bị dọn nhưng không stage nào phía sau còn phải chạy
                        # (ví dụ chỉ xuất lại export.preview): không tính lại, giữ khoá cho các
                        # stage sau.
                        artifact_keys[index] = key
                        continue
                    if output_dir is None:
                        stage_record.cache_key, stage_record.cache_hit = key, False
                        self.start_stage(stage_record)
                        partial = _begin_or_wait(cache, key)
                        if partial is None:
                            # Tiến trình khác vừa ghi xong đúng khoá này trong lúc chờ: dùng lại.
                            output_dir = cache.lookup(key)
                            assert output_dir is not None
                            stage_record.cache_hit = True
                            stage_record.reused_duration_s = _artifact_duration(output_dir)
                        else:
                            try:
                                self.run_stage(stage_record, partial, inputs, input_keys)
                            except BaseException:
                                cache.abort(partial)
                                raise
                            output_dir = cache.commit(partial)
                            ran = True
                    elif stage_record.cache_key != key or stage_record.status != "succeeded":
                        # Kết quả cache do tiến trình khác ghi: kể cả khi lần trước của chính
                        # stage này lỗi với cùng khoá (ví dụ CacheBusyError trong lúc tiến trình
                        # kia đang ghi), giờ là dùng lại cache; bỏ lỗi cũ của lần thử trước.
                        stage_record.cache_key, stage_record.cache_hit = key, True
                        stage_record.reused_duration_s = _artifact_duration(output_dir)
                        stage_record.error = None
                    artifact_keys[index] = key
                else:
                    output_dir = self.run_dir / D2S_DIR / "stages" / stage_id
                    done = output_dir / DONE_FILE
                    if not done.is_file():
                        self.start_stage(stage_record)
                        output_dir.mkdir(parents=True, exist_ok=True)
                        self.run_stage(stage_record, output_dir, inputs, input_keys)
                        done.write_text(_now_utc().isoformat() + "\n")
                        ran = True
                    artifact_keys[index] = input_key_for_run_stage(self.record.run_id, stage_id)
            except KeyboardInterrupt:
                self.finish_stage(stage_record, "cancelled", started, measured=True)
                run_status = self._status_after_stage_stop(stage_record, "cancelled")
                self.record.status = run_status  # type: ignore[assignment]
                self.save()
                self.emit_status(None, run_status)
                raise
            except StageCancelledError:
                self.finish_stage(stage_record, "cancelled", started, measured=True)
                return self.cancel(stage_record)
            except Exception as error:
                self.fail_stage(stage_record, error, started)
                return self.record
            artifact_dirs[index] = output_dir
            if ran or stage_record.status != "succeeded":
                # Stage đã xong ở lần chạy trước giữ nguyên thời gian và VRAM đã đo.
                self.finish_stage(stage_record, "succeeded", started, measured=ran)

        self.record.status = "succeeded"
        self.save()
        self.emit_status(None, "succeeded")
        self.sink({"event": "done", "run_id": self.record.run_id, "status": "succeeded"})
        return self.record

    def _status_after_stage_stop(self, stage_record: Optional[StageRecord], fallback: str) -> str:
        """Tính trạng thái của run sau khi một stage lỗi hoặc bị huỷ (CONTRACTS mục 6.2).

        Với stage có ``affects_run_status = False`` (ví dụ ``render.novel``), trạng thái của run
        được tính lại từ các stage còn lại: mọi stage khác đã ``succeeded`` thì run giữ
        ``succeeded``; ngược lại giữ ``fallback`` (``failed`` hoặc ``cancelled``).
        """
        if stage_record is not None and stage_record.stage_id in self.registry:
            if not self.registry.get(stage_record.stage_id).affects_run_status:
                others = [
                    stage
                    for stage in self.record.stages
                    if stage is not stage_record
                    and (
                        stage.stage_id not in self.registry
                        or self.registry.get(stage.stage_id).affects_run_status
                    )
                ]
                if others and all(stage.status == "succeeded" for stage in others):
                    return "succeeded"
        return fallback

    def cancel(self, stage_record: Optional[StageRecord]) -> RunRecord:
        """Kết thúc run theo yêu cầu huỷ của người dùng.

        Xoá file ``d2s/cancel`` để lần chạy tiếp sau không bị huỷ ngay, tính trạng thái run (giữ
        ``succeeded`` nếu chỉ stage có ``affects_run_status = False`` bị huỷ và mọi stage khác đã
        xong), ghi ``run.json`` và phát sự kiện ``status``, ``done``.

        Args:
            stage_record: Stage đang chạy khi bị huỷ (đã được ghi ``cancelled``), hoặc ``None``
                nếu huỷ trước khi bắt đầu stage tiếp theo.

        Returns:
            ``run.json`` sau khi huỷ.
        """
        (self.run_dir / D2S_DIR / CANCEL_FILE).unlink(missing_ok=True)
        run_status = self._status_after_stage_stop(stage_record, "cancelled")
        self.record.status = run_status  # type: ignore[assignment]
        self.save()
        self.emit_status(None, run_status)
        self.sink({"event": "done", "run_id": self.record.run_id, "status": run_status})
        return self.record

    def start_stage(self, stage_record: StageRecord) -> None:
        """Đánh dấu một stage bắt đầu chạy thật, tức là không dùng lại kết quả cũ.

        Xoá lỗi của lần chạy trước (nếu có), ghi ``run.json`` và phát sự kiện ``running``.

        Args:
            stage_record: Bản ghi của stage trong ``run.json``.
        """
        stage_record.status = "running"
        stage_record.error = None
        stage_record.started_utc = _now_utc()
        self.save()
        self.emit_status(stage_record.stage_id, "running")

    def finish_stage(
        self, stage_record: StageRecord, status: str, started: float, measured: bool
    ) -> None:
        """Ghi trạng thái cuối của một stage, kèm thời gian chạy và VRAM, rồi phát sự kiện.

        Args:
            stage_record: Stage trong ``run.json``.
            status: Trạng thái cuối.
            started: Thời điểm bắt đầu theo ``time.monotonic``.
            measured: ``True`` khi stage chạy thật lần này: cộng thời gian lần này vào
                ``duration_s`` và giữ VRAM lớn nhất; ``False`` khi dùng lại kết quả cũ: giữ nguyên.
        """
        stage_record.status = status  # type: ignore[assignment]
        if measured and self.machine is not None:
            record_stage_machine(self.run_dir, self.machine, stage_record.stage_id)
        if measured:
            # Cộng dồn: một stage bị ngắt rồi chạy tiếp có thời gian của mọi lần chạy.
            elapsed = time.monotonic() - started
            stage_record.duration_s = round(stage_record.duration_s + elapsed, 3)
            stage_record.peak_vram_mb = max(stage_record.peak_vram_mb, _peak_vram_mb())
        self.save()
        self.emit_status(stage_record.stage_id, status)

    def fail_stage(self, stage_record: StageRecord, error: Exception, started: float) -> None:
        """Ghi lại một stage bị lỗi và chuyển cả run sang ``failed``.

        Lỗi ghi vào ``run.json`` với mã ``stage_failed`` và thông báo tiếng Việt cho người dùng;
        traceback đầy đủ ghi nối vào ``d2s/log.txt`` cho người sửa lỗi. Lệnh con của stage thiếu
        gói Python (``MissingModuleError``) thì ghi mã ``env_missing`` và chỉ câu hướng dẫn cài
        môi trường, không kèm tên lớp lỗi. Sau đó phát sự kiện ``log``, ``status`` và ``done``.

        Args:
            stage_record: Bản ghi của stage trong ``run.json``.
            error: Lỗi stage ném ra.
            started: Thời điểm stage bắt đầu, theo ``time.monotonic``.
        """
        stage_id = stage_record.stage_id
        if isinstance(error, MissingModuleError):
            code, message = "env_missing", f"stage {stage_id} không chạy được: {error}"
        else:
            code = "stage_failed"
            message = f"stage {stage_id} lỗi: {type(error).__name__}: {error}"
        stage_record.error = ErrorInfo(
            code=code, message=message, details={"log": f"{D2S_DIR}/{LOG_FILE}"}
        )
        log_path = self.run_dir / D2S_DIR / LOG_FILE
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(f"[{_now_utc().isoformat()}] stage {stage_id} failed\n")
            log_file.write(
                "".join(traceback.format_exception(type(error), error, error.__traceback__))
            )
        self.sink(
            {
                "event": "log",
                "run_id": self.record.run_id,
                "stage_id": stage_id,
                "level": "error",
                "message": stage_record.error.message,
            }
        )
        self.finish_stage(stage_record, "failed", started, measured=True)
        run_status = self._status_after_stage_stop(stage_record, "failed")
        self.record.status = run_status  # type: ignore[assignment]
        self.save()
        self.emit_status(None, run_status)
        self.sink({"event": "done", "run_id": self.record.run_id, "status": run_status})


def execute_run(
    run_dir: Path,
    workdir: Workdir,
    registry: StageRegistry = REGISTRY,
    sink: EventSink = _ignore_event,
) -> RunRecord:
    """Chạy, hoặc chạy tiếp, một run đã tạo bằng ``create_run``.

    Đây là hàm CLI (``d2s run start``, ``d2s run resume``) và Studio gọi để chạy run. Stage đã
    xong được bỏ qua: stage có cache nhận lại thư mục cache, stage khác nhận lại thư mục có file
    ``done``. Stage lỗi làm run dừng ở ``failed``; gọi lại hàm này sau khi sửa lỗi thì run chạy
    tiếp từ stage lỗi.

    Args:
        run_dir: Thư mục run.
        workdir: Thư mục làm việc.
        registry: Bảng stage; mặc định là bảng chung.
        sink: Hàm nhận sự kiện tiến độ dạng ``{"event": ..., "run_id": ..., ...}`` (CONTRACTS
            mục 11.4); mặc định bỏ qua sự kiện.

    Returns:
        Nội dung ``run.json`` sau khi chạy, với ``status`` là ``succeeded`` hoặc ``failed``.

    Raises:
        KeyboardInterrupt: Khi người dùng ngắt; run được ghi ``cancelled`` trước.
        ResolveError: Nếu tham số đã lưu không còn hợp lệ với code hiện tại của stage, hoặc
            approach của run đã bị tắt (``ApproachDisabledError``).
    """
    record = files.load(Path(run_dir) / D2S_DIR / RUN_FILE, RunRecord)
    require_enabled_approach(record.approach.approach_id)
    runner = _Runner(Path(run_dir), record, workdir, registry, sink)
    runner.machine = record_machine(Path(run_dir))
    return runner.execute()


def require_enabled_approach(approach_id: str) -> None:
    """Từ chối chạy tiếp run của approach bị tắt (``disabled``); run cũ vẫn xem, tải được.

    ``execute_run`` gọi hàm này; nơi sửa ``run.json`` trước khi chạy (đặt lại, chèn stage để xuất
    lại kết quả) gọi nó trước khi sửa, để run cũ không bị đổi trạng thái rồi mới bị từ chối.

    Run có ``approach_id`` không còn file approach (run thử, approach đã gỡ) không bị chặn ở đây.
    """
    path = paths.APPROACHES_DIR / f"{approach_id}.yaml"
    if path.is_file():
        require_enabled(files.load(path, Approach))


def list_runs(workdir: Workdir, scene_id: Optional[str] = None) -> list[RunRecord]:
    """Đọc ``run.json`` của mọi run trong thư mục làm việc, mới nhất trước.

    Args:
        workdir: Thư mục làm việc.
        scene_id: Chỉ lấy run của cảnh này; mặc định lấy mọi cảnh.

    Returns:
        Các run, sắp theo ``run_id`` giảm dần (``run_id`` bắt đầu bằng thời điểm tạo).
    """
    pattern = f"{scene_id or '*'}/*/*/{D2S_DIR}/{RUN_FILE}"
    records = []
    for path in workdir.runs_dir.glob(pattern):
        # Một run.json hỏng (sửa tay, tải Kaggle dở, schema khác) chỉ bỏ qua run đó; trước đây
        # nó làm hỏng mọi danh sách run, bảng so sánh và dọn cache.
        try:
            records.append(files.load(path, RunRecord))
        except (OSError, ValueError) as error:
            sys.stderr.write(f"bỏ qua {path}: {error}\n")
    return sorted(records, key=lambda record: record.run_id, reverse=True)


def summary_path(run_dir: Path, record: Optional[RunRecord] = None) -> Optional[Path]:
    """Chọn báo cáo của stage eval thành công cuối cùng theo thứ tự pipeline.

    Args:
        run_dir: Thư mục run cần đọc.
        record: Bản ghi đã đọc nếu nơi gọi đang có.

    Returns:
        Đường dẫn dự kiến của báo cáo hoặc None nếu chưa có eval thành công.
        Run cũ thiếu danh sách stage dùng vị trí lịch sử của eval.standard.
    """
    directory = Path(run_dir) / D2S_DIR
    record_path = directory / RUN_FILE
    if record is None and record_path.is_file():
        record = files.load(record_path, RunRecord)
    if record and record.stages:
        candidates = [
            directory / "stages" / stage.stage_id / "summary.json"
            for stage in reversed(record.stages)
            if stage.stage_id.startswith("eval.") and stage.status == "succeeded"
        ]
        # Một stage đánh giá bổ sung có thể chỉ ghi báo cáo riêng, như export gap.
        # Chọn summary đã tồn tại trước, giữ đường dẫn dự kiến khi chưa có file nào.
        return next((path for path in candidates if path.is_file()), next(iter(candidates), None))
    default = directory / "stages" / "eval.standard" / "summary.json"
    if default.is_file():
        return default
    return next(iter(sorted((directory / "stages").glob("eval.*/summary.json"))), default)


def load_summary(run_dir: Path, record: Optional[RunRecord] = None) -> Optional[Summary]:
    """Đọc ``summary.json`` của một run nếu đã có.

    Args:
        run_dir: Thư mục run.
        record: Bản ghi dùng để chọn stage trong cùng lần đọc của Studio hoặc report.

    Returns:
        Kết quả đánh giá, hoặc ``None`` nếu run chưa tới bước đánh giá.
    """
    path = summary_path(run_dir, record)
    return files.load(path, Summary) if path is not None and path.is_file() else None


def load_env(run_dir: Path) -> Optional[EnvRecord]:
    """Đọc ``d2s/env.json`` của một run: phiên bản gói và các máy đã chạy run.

    Returns:
        Bản ghi, hoặc ``None`` nếu không có hoặc đọc lỗi.
    """
    try:
        return files.load(Path(run_dir) / D2S_DIR / ENV_FILE, EnvRecord)
    except (OSError, ValueError):
        return None


def run_is_active(run_dir: Path) -> bool:
    """Cho biết run có đang được một tiến trình còn sống chạy không.

    Engine ghi pid vào ``d2s/pid`` khi bắt đầu chạy và xoá khi xong. File còn nhưng tiến trình đã
    chết (máy tắt, tiến trình bị kill) thì run không còn chạy, dù ``run.json`` có thể vẫn ghi
    ``running``.

    Args:
        run_dir: Thư mục run.

    Returns:
        ``True`` nếu có tiến trình còn sống đang chạy run.
    """
    pid_file = Path(run_dir) / D2S_DIR / PID_FILE
    try:
        fields = pid_file.read_text().split()
        pid = int(fields[0])
    except (OSError, ValueError, IndexError):
        return False
    # File pid ghi trên máy khác (ví dụ notebook Kaggle bị ngắt rồi output được tải về): pid đó
    # không nói gì về máy này; trước đây nó trùng một tiến trình bất kỳ ở đây và run bị coi là
    # đang chạy mãi.
    if len(fields) > 1 and fields[1] != platform.node():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def request_cancel(run_dir: Path) -> RunRecord:
    """Yêu cầu huỷ một run.

    Nếu run đang chạy, ghi file ``d2s/cancel``: engine dừng trước stage tiếp theo, và stage đang
    chạy lệnh ngoài dừng lệnh đó trong khoảng một giây. Nếu run không chạy (chờ trong hàng đợi
    sẽ bị huỷ khi tới lượt, còn run ghi ``running`` nhưng tiến trình đã chết) thì ghi luôn
    ``cancelled`` vào ``run.json``.

    Args:
        run_dir: Thư mục run.

    Returns:
        ``run.json`` sau khi ghi yêu cầu.
    """
    run_dir = Path(run_dir)
    record = files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)
    if record.status in ("succeeded", "failed", "cancelled"):
        return record
    (run_dir / D2S_DIR / CANCEL_FILE).write_text(_now_utc().isoformat() + "\n")
    if not run_is_active(run_dir) and record.status == "running":
        cancelled_running: list[StageRecord] = []
        for stage in record.stages:
            if stage.status == "running":
                stage.status = "cancelled"
                cancelled_running.append(stage)
        only_aux = bool(cancelled_running) and all(
            s.stage_id in REGISTRY and not REGISTRY.get(s.stage_id).affects_run_status
            for s in cancelled_running
        )
        others = [s for s in record.stages if s not in cancelled_running]
        if only_aux and others and all(s.status == "succeeded" for s in others):
            record.status = "succeeded"
        else:
            record.status = "cancelled"
        (run_dir / D2S_DIR / CANCEL_FILE).unlink(missing_ok=True)
        files.dump(record, run_dir / D2S_DIR / RUN_FILE)
    return record


# Stage tự ghi ``scene.ply`` ở hệ world của cảnh thay cho ``export.ply_world`` (stage đó đọc
# checkpoint train, mà approach này không có).
PLY_EXPORT_OVERRIDES = ("export.nurec_ply",)


def ply_export_stage(stage_ids: list[str]) -> str:
    """Stage ghi scene.ply của run: export.nurec_ply nếu có, không thì export.ply_world."""
    return next((s for s in PLY_EXPORT_OVERRIDES if s in stage_ids), "export.ply_world")


NUREC_FULL_TRAIN = "train.nurec_full"
# Run Hybrid "Instant NuRec + NuRec": model là USDZ của NuRec, không có PLY hay checkpoint.
NUREC_FULL_EXPORTS = {"render.nurec_video": "render.nurec_full_video"}
NUREC_FULL_NO_PLY = ("export.ply_world", "export.nurec_ply", "export.preview", "render.carla")


def export_stage_for(stage_id: str, stage_ids: list[str]) -> str:
    """Stage thật sự chạy khi xuất lại ``stage_id`` cho run có các stage ``stage_ids``.

    ``export.ply_world`` của run Instant NuRec là ``export.nurec_ply``. Run có
    ``train.nurec_full`` ra USDZ: video là ``render.nurec_full_video``; PLY, gói xem trước, CARLA
    cần PLY hoặc checkpoint nên bị từ chối thay vì chạy rồi lỗi.

    Raises:
        ValueError: Run không xuất được loại này.
    """
    if NUREC_FULL_TRAIN in stage_ids:
        if stage_id in NUREC_FULL_EXPORTS:
            return NUREC_FULL_EXPORTS[stage_id]
        if stage_id in NUREC_FULL_NO_PLY:
            raise ValueError(
                f"run Instant NuRec + NuRec ra USDZ của NuRec, không có PLY hay checkpoint: không "
                f"chạy được {stage_id} (đổi Gaussian của NuRec sang PLY chưa làm)"
            )
    if stage_id == "export.ply_world":
        return ply_export_stage(stage_ids)
    return stage_id


def insert_stage(
    run_dir: Path,
    stage_id: str,
    after: str,
    registry: StageRegistry = REGISTRY,
    params: Optional[dict] = None,
) -> RunRecord:
    """Chèn một stage vào run ngay sau ``after`` (hoặc chạy lại nó) và các stage dùng nó.

    Dùng cho bước tối ưu thêm vào run đã xong, ví dụ ``train.nurec_refine`` sau
    ``train.nurec``: stage mới tạo artifact cùng loại (``model``), nên các stage đứng sau cần
    loại đó (chấm điểm, PLY, video) phải chạy lại để dùng kết quả mới; stage không dùng tới thì
    giữ nguyên. Đầu vào được nối lại khi chạy (``wire_inputs``), nên stage đứng sau tự nhận
    artifact của stage mới.

    Args:
        run_dir: Thư mục run.
        stage_id: Stage cần chèn.
        after: Stage của run mà stage mới đứng ngay sau (khi stage đã có thì không dùng).
        registry: Bảng stage.
        params: Tham số của stage, ghép lên tham số đã lưu nếu stage đã có.

    Returns:
        ``run.json`` sau khi sửa.

    Raises:
        KeyError: Nếu stage chưa đăng ký.
        ValueError: Nếu ``params`` không hợp lệ.
        ResolveError: Nếu run không có ``after`` hoặc thiếu đầu vào của stage.
    """
    run_dir = Path(run_dir)
    cls = registry.get(stage_id)
    record = files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)
    ids = [stage.stage_id for stage in record.stages]
    if stage_id in ids:
        position = ids.index(stage_id)
        stage = record.stages[position]
        stage.params = validate_params(stage_id, {**stage.params, **(params or {})}, registry)
    else:
        if after not in ids:
            raise ResolveError(f"run không có stage {after} để đặt {stage_id} phía sau")
        position = ids.index(after) + 1
        record.stages.insert(
            position,
            StageRecord(
                stage_id=stage_id,
                status="pending",
                params=validate_params(stage_id, dict(params or {}), registry),
            ),
        )
        wire_inputs([stage.stage_id for stage in record.stages], registry)
    changed = set(cls.outputs.values())  # loại artifact có kết quả mới
    for index, stage in enumerate(record.stages[position:], start=position):
        stage_cls = registry.get(stage.stage_id) if stage.stage_id in registry else None
        if index > position and (
            stage_cls is None or not changed & set(stage_cls.inputs.values())
        ):
            continue
        stage.status = "pending"
        stage.error = None
        if stage_cls is not None:
            changed |= set(stage_cls.outputs.values())
            if not stage_cls.cacheable:
                shutil.rmtree(run_dir / D2S_DIR / "stages" / stage.stage_id, ignore_errors=True)
                stage.duration_s = 0
                stage.peak_vram_mb = 0
    record.status = "pending"
    files.dump(record, run_dir / D2S_DIR / RUN_FILE)
    return record


def reset_stage(
    run_dir: Path,
    stage_id: str,
    registry: StageRegistry = REGISTRY,
    params: Optional[dict] = None,
) -> RunRecord:
    """Chuẩn bị chạy lại một stage của run, hoặc thêm stage đó vào cuối run nếu chưa có.

    Dùng cho ``d2s export ply|preview <run_id>``: stage export được chạy lại mà không chạy lại
    train. Stage không cache bị xoá thư mục kết quả (kể cả file ``done``); stage có cache chỉ được
    đặt lại trạng thái, vì kết quả cache dùng chung. Sau đó gọi ``execute_run`` để chạy: các stage
    khác đã xong được bỏ qua.

    Args:
        run_dir: Thư mục run.
        stage_id: Stage cần chạy lại hoặc thêm, ví dụ ``export.ply_world``.
        registry: Bảng stage.
        params: Tham số đổi cho lần chạy này, ghép lên tham số đã lưu của stage rồi kiểm tra lại
            (ví dụ ``{"fps": 30}`` cho ``render.nurec_video``); ``None`` giữ nguyên.

    Returns:
        ``run.json`` sau khi sửa.

    Raises:
        KeyError: Nếu ``stage_id`` chưa đăng ký.
        ValueError: Nếu ``params`` không hợp lệ với stage.
        ResolveError: Nếu stage cần một đầu vào mà không stage nào của run tạo ra.
    """
    run_dir = Path(run_dir)
    cls = registry.get(stage_id)
    record = files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)
    existing = [stage for stage in record.stages if stage.stage_id == stage_id]
    if existing:
        stage = existing[0]
        stage.status = "pending"
        stage.error = None
        if params:
            stage.params = validate_params(stage_id, {**stage.params, **params}, registry)
        if not cls.cacheable:
            stage_dir = run_dir / D2S_DIR / "stages" / stage_id
            if cls.keep_outputs:
                # Stage giữ lại các lần chạy trước (ví dụ render.novel/<render_id>/): chỉ xoá dấu
                # hoàn thành để engine chạy lại với tham số mới.
                (stage_dir / DONE_FILE).unlink(missing_ok=True)
                (stage_dir / ARTIFACT_FILE).unlink(missing_ok=True)
            else:
                shutil.rmtree(stage_dir, ignore_errors=True)
            # Kết quả cũ bị xoá (hoặc chạy lần render mới): đo lại thời gian và VRAM. Không đặt
            # lại thì finish_stage cộng thời gian mới vào thời gian cũ (cộng dồn chỉ dành cho stage
            # bị ngắt rồi chạy tiếp, CONTRACTS mục 6.2), và mỗi lần xuất lại "Dựng cảnh" tăng lên.
            stage.duration_s = 0
            stage.peak_vram_mb = 0
    else:
        record.stages.append(
            StageRecord(
                stage_id=stage_id,
                status="pending",
                params=validate_params(stage_id, dict(params or {}), registry),
            )
        )
        wire_inputs([stage.stage_id for stage in record.stages], registry)
    record.status = "pending"
    files.dump(record, run_dir / D2S_DIR / RUN_FILE)
    return record
