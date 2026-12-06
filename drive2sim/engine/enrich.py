"""Dịch vụ làm giàu dữ liệu cấp cảnh (Scene Enrichment, Tầng 2) dùng chung với engine.

File này chứa:
- ``EnrichmentResult``: kết quả sau khi chạy hoặc tái sử dụng cache của một stage cấp cảnh.
- ``SceneEnricher``: chạy các stage ``prep.*`` / ``init.*`` ở mức một cảnh (``scene_id``) mà
  không cần tạo ``RunRecord``, ghi kết quả nguyên tử vào ``CacheStore`` theo đúng khoá cache và
  ``artifact.json`` của ``engine/run.py``, đồng thời báo cáo trạng thái 6 lớp dữ liệu của cảnh
  (``ego_masks``, ``instances``, ``sky_masks``, ``smpl``, ``road``).

Trang Cảnh, CLI (``d2s scene prepare``) và luồng mô phỏng CARLA gọi ``SceneEnricher`` trực tiếp;
``execute_run`` trong ``drive2sim/engine/run.py`` dùng chung cùng ``CacheStore`` và khoá cache,
nên kết quả chạy ở trang Cảnh được mọi run sau dùng lại ngay. Xem ARCHITECTURE mục 3 và 4.5.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from drive2sim.core import files, identifiers
from drive2sim.core.schema import SCHEMA_VERSIONS, ArtifactRecord, Producer
from drive2sim.engine.cache import ARTIFACT_FILE, CacheStore, input_key_for_scene
from drive2sim.engine.registry import REGISTRY, StageRegistry
from drive2sim.engine.resolve import SCENE_INPUT, SPLIT_INPUT, validate_params
from drive2sim.engine.stage import Scene, StageContext
from drive2sim.engine.workdir import Workdir
from drive2sim.ingest.ego_masks import camera_states
from drive2sim.ingest.ego_masks import mask_digest as scene_mask_digest

EventSink = Callable[[dict[str, object]], None]


def _noop_sink(event: dict[str, object]) -> None:
    """Sink mặc định bỏ qua sự kiện khi người gọi không truyền ``sink``."""


def _now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _artifact_duration(artifact_dir: Path) -> Optional[float]:
    """Đọc ``duration_s`` từ ``artifact.json`` trong thư mục cache nếu có."""
    path = artifact_dir / ARTIFACT_FILE
    if not path.is_file():
        return None
    try:
        return files.load(path, ArtifactRecord).duration_s
    except Exception:  # noqa: BLE001
        return None


@dataclass(frozen=True)
class EnrichmentResult:
    """Kết quả thực thi một stage làm giàu dữ liệu cấp cảnh.

    Attributes:
        scene_id: Định danh cảnh đã xử lý.
        stage_id: Định danh stage (ví dụ ``prep.autolabel``, ``prep.road``).
        cache_key: Khoá cache dùng để lưu và tra cứu trong ``cache/``.
        output_dir: Thư mục artifact chính thức trong ``cache/``.
        cache_hit: ``True`` nếu tái sử dụng kết quả đã có sẵn trong cache.
        duration_s: Thời gian chạy thực tế (giây) hoặc thời gian của lần chạy gốc khi hit cache.
    """

    scene_id: str
    stage_id: str
    cache_key: str
    output_dir: Path
    cache_hit: bool
    duration_s: Optional[float]


class _SceneStageContext(StageContext):
    """Ngữ cảnh nhẹ cho stage chạy độc lập ở cấp cảnh (không gắn với ``RunRecord``)."""

    def __init__(
        self,
        output_dir: Path,
        scene: Scene,
        stage_id: str,
        sink: EventSink,
        workdir: Path,
        should_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.output_dir = output_dir
        self.scene = scene
        self.split = None  # type: ignore[assignment]
        self.run_id = f"scene:{scene.scene_id}"
        self.workdir = workdir
        self._stage_id = stage_id
        self._sink = sink
        self._should_stop_fn = should_stop_fn
        self.peak_vram_mb = 0

    def progress(self, fraction: float, message: str = "") -> None:
        """Phát sự kiện tiến độ ở cấp cảnh."""
        self._sink(
            {
                "event": "progress",
                "scene_id": self.scene.scene_id,
                "stage_id": self._stage_id,
                "fraction": max(0.0, min(1.0, float(fraction))),
                "message": message,
            }
        )

    def log_metric(self, name: str, value: float, step: int) -> None:
        """Phát sự kiện metric ở cấp cảnh."""
        self._sink(
            {
                "event": "metric",
                "scene_id": self.scene.scene_id,
                "stage_id": self._stage_id,
                "name": name,
                "value": float(value),
                "step": int(step),
            }
        )

    def report_peak_vram(self, megabytes: int) -> None:
        """Lưu đỉnh VRAM mà tiến trình con báo về."""
        self.peak_vram_mb = max(self.peak_vram_mb, int(megabytes))

    def should_stop(self) -> bool:
        """Kiểm tra cờ yêu cầu dừng nếu người gọi cung cấp."""
        return bool(self._should_stop_fn and self._should_stop_fn())


class SceneEnricher:
    """Chạy và theo dõi các bước làm giàu dữ liệu cấp cảnh (Tầng 2) dùng chung với ``CacheStore``.

    Attributes:
        workdir: Thư mục làm việc chứa ``data/`` và ``cache/``.
        registry: Bảng stage đã đăng ký.
        cache: Kho cache dùng chung với ``engine/run.py``.
    """

    def __init__(self, workdir: Workdir, registry: StageRegistry = REGISTRY) -> None:
        """Khởi tạo dịch vụ làm giàu dữ liệu cho ``workdir``.

        Args:
            workdir: Thư mục làm việc của tool.
            registry: Bảng stage; mặc định dùng ``REGISTRY`` toàn cục.
        """
        self.workdir = workdir
        self.registry = registry
        self.cache = CacheStore(workdir.cache_dir)

    def _load_scene(self, scene_id: str) -> Scene:
        return self.workdir.load_scene(scene_id)

    def cache_key(
        self,
        scene: Scene,
        stage_id: str,
        params: Optional[dict[str, object]] = None,
        extra_input_keys: Sequence[str] = (),
        mask_digest: Optional[str] = None,
    ) -> str:
        """Tính khoá cache cho một stage cấp cảnh, khớp tuyệt đối với ``engine/run.py``.

        Args:
            scene: Cảnh cần xử lý.
            stage_id: Định danh stage.
            params: Tham số của stage (được chuẩn hoá qua ``validate_params``).
            extra_input_keys: Khoá cache của các artifact đầu vào phía trước nếu có.
            mask_digest: Dấu vân tay ego mask của cảnh (tuỳ chọn).

        Returns:
            Khoá cache dạng ``<scene_id>/<stage_id>@<version>-<hash8>``.
        """
        cls = self.registry.get(stage_id)
        validated = validate_params(stage_id, params or {}, self.registry)
        digest = (
            scene_mask_digest(scene.root, scene.manifest) if mask_digest is None else mask_digest
        )
        input_keys = list(extra_input_keys)
        input_keys.extend(
            input_key_for_scene(scene.scene_id, scene.manifest.source.converter_version, digest)
            for kind in cls.inputs.values()
            if kind == SCENE_INPUT
        )
        return identifiers.make_cache_key(
            scene.scene_id, stage_id, cls.version, validated, input_keys
        )

    def lookup(
        self,
        scene_id: str,
        stage_id: str,
        params: Optional[dict[str, object]] = None,
        extra_input_keys: Sequence[str] = (),
    ) -> Optional[Path]:
        """Tìm thư mục kết quả đã có trong cache cho một stage cấp cảnh."""
        scene = self._load_scene(scene_id)
        key = self.cache_key(scene, stage_id, params, extra_input_keys)
        return self.cache.lookup(key)

    def resolve_inputs(
        self, scene_id: str, stage_id: str, input_keys: dict[str, str]
    ) -> dict[str, tuple[Path, str]]:
        """Nối đầu vào được chọn tường minh với artifact hoàn chỉnh của cùng cảnh.

        Args:
            scene_id: Cảnh sẽ chạy stage.
            stage_id: Stage nhận artifact.
            input_keys: Tên đầu vào của stage ánh xạ tới khoá cache bất biến.

        Returns:
            Đường dẫn và khoá của từng artifact, để truyền vào ``run_stage``.

        Raises:
            ValueError: Nếu đầu vào sai tên, sai loại, thuộc cảnh khác hoặc chưa hoàn tất.
        """
        stage = self.registry.get(stage_id)
        resolved: dict[str, tuple[Path, str]] = {}
        for name, key in input_keys.items():
            kind = stage.inputs.get(name)
            if kind is None or kind in (SCENE_INPUT, SPLIT_INPUT):
                raise ValueError(f"stage {stage_id} không nhận artifact ở đầu vào {name!r}")
            if not key.startswith(scene_id + "/"):
                raise ValueError(f"artifact {key!r} không thuộc cảnh {scene_id}")
            path = self.cache.lookup(key)
            if path is None:
                raise ValueError(f"artifact {key!r} chưa hoàn tất hoặc không tồn tại")
            record = files.load(path / ARTIFACT_FILE, ArtifactRecord)
            if record.cache_key != key or record.artifact_type != kind:
                raise ValueError(f"artifact {key!r} không đúng loại {kind} cho {name}")
            resolved[name] = (path, key)
        return resolved

    def run_stage(
        self,
        scene_id: str,
        stage_id: str,
        params: Optional[dict[str, object]] = None,
        extra_inputs: Optional[dict[str, tuple[Path, str]]] = None,
        sink: Optional[EventSink] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        code_commit: str = "",
    ) -> EnrichmentResult:
        """Chạy một stage cấp cảnh độc lập (không cần ``RunRecord``) và lưu vào ``cache/``.

        Stage phải có ``cacheable = True`` và không nhận đầu vào ``"split"``. Nếu kết quả ứng với
        cùng khoá cache đã tồn tại, trả về ngay mà không chạy lại.

        Args:
            scene_id: Định danh cảnh cần xử lý.
            stage_id: Định danh stage đã đăng ký trong ``registry``.
            params: Tham số cho stage; thiếu trường nào dùng mặc định của ``Stage.Params``.
            extra_inputs: Ánh xạ ``tên_đầu_vào → (thư_mục_artifact, cache_key)`` cho các đầu vào
                từ stage khác (ví dụ truyền artifact ``instances`` cho ``prep.masks_segformer``).
            sink: Hàm nhận sự kiện tiến độ (tuỳ chọn).
            should_stop: Hàm trả ``True`` nếu người dùng huỷ (tuỳ chọn).
            code_commit: Hash commit hiện tại ghi vào ``artifact.json`` (tuỳ chọn).

        Returns:
            ``EnrichmentResult`` chứa khoá cache, thư mục artifact và cờ ``cache_hit``.

        Raises:
            ValueError: Nếu stage không cache được, đòi đầu vào ``split``, thiếu đầu vào bắt buộc
                hoặc không khả dụng trên cảnh này.
            RuntimeError: Nếu stage trả về đầu ra sai tên, không tồn tại hoặc nằm ngoài thư mục.
        """
        cls = self.registry.get(stage_id)
        if not cls.cacheable:
            raise ValueError(f"stage {stage_id} không có cache nên không chạy ở cấp cảnh")
        if SPLIT_INPUT in cls.inputs.values():
            raise ValueError(f"stage {stage_id} phụ thuộc split nên không chạy ở cấp cảnh")

        scene = self._load_scene(scene_id)
        reason = cls.unavailable_reason(scene.manifest, None)
        if reason:
            raise ValueError(reason)
        validated = validate_params(stage_id, params or {}, self.registry)
        if cls.lidar_used(validated) and not scene.manifest.available.lidar:
            raise ValueError(f"{stage_id} cần LiDAR nhưng cảnh {scene_id} không có LiDAR")

        extra = extra_inputs or {}
        inputs: dict[str, Path] = {}
        input_keys: list[str] = []
        digest = scene_mask_digest(scene.root, scene.manifest)
        for input_name, kind in cls.inputs.items():
            if kind == SCENE_INPUT:
                input_keys.append(
                    input_key_for_scene(
                        scene.scene_id, scene.manifest.source.converter_version, digest
                    )
                )
            elif input_name in extra:
                artifact_dir, artifact_key = extra[input_name]
                inputs[input_name] = artifact_dir
                input_keys.append(artifact_key)
            elif input_name in cls.optional_inputs:
                continue
            else:
                raise ValueError(
                    f"stage {stage_id} thiếu đầu vào bắt buộc {input_name!r} ({kind})"
                )

        key = identifiers.make_cache_key(
            scene.scene_id, stage_id, cls.version, validated, input_keys
        )
        existing = self.cache.lookup(key)
        if existing is not None:
            return EnrichmentResult(
                scene_id=scene.scene_id,
                stage_id=stage_id,
                cache_key=key,
                output_dir=existing,
                cache_hit=True,
                duration_s=_artifact_duration(existing),
            )

        partial = self.cache.begin(key)
        started = time.monotonic()
        try:
            ctx = _SceneStageContext(
                partial,
                scene,
                stage_id,
                sink or _noop_sink,
                self.workdir.root,
                should_stop_fn=should_stop,
            )
            param_model = cls.Params.model_validate(validated)
            output_paths = cls().run(ctx, inputs, param_model)
            duration_s = round(time.monotonic() - started, 3)
            self._write_artifact(
                partial,
                stage_id,
                key,
                validated,
                input_keys,
                output_paths,
                duration_s,
                code_commit,
            )
        except BaseException:
            self.cache.abort(partial)
            raise
        committed = self.cache.commit(partial)
        return EnrichmentResult(
            scene_id=scene.scene_id,
            stage_id=stage_id,
            cache_key=key,
            output_dir=committed,
            cache_hit=False,
            duration_s=duration_s,
        )

    def _write_artifact(
        self,
        output_dir: Path,
        stage_id: str,
        cache_key: str,
        params: dict[str, object],
        input_keys: list[str],
        output_paths: dict[str, Path],
        duration_s: float,
        code_commit: str,
    ) -> None:
        """Kiểm tra đầu ra stage và ghi ``artifact.json`` theo đúng schema của engine."""
        cls = self.registry.get(stage_id)
        if set(output_paths) != set(cls.outputs):
            raise RuntimeError(
                f"stage {stage_id} trả về đầu ra {sorted(output_paths)}, "
                f"nhưng khai báo {sorted(cls.outputs)}"
            )
        relative_files: list[str] = []
        for name, path in output_paths.items():
            resolved = Path(path).resolve()
            if not resolved.exists():
                raise RuntimeError(f"stage {stage_id}: đầu ra {name!r} không tồn tại: {resolved}")
            try:
                relative_files.append(resolved.relative_to(output_dir.resolve()).as_posix())
            except ValueError:
                raise RuntimeError(
                    f"stage {stage_id}: đầu ra {name!r} nằm ngoài thư mục của stage: {resolved}"
                ) from None
        record = ArtifactRecord(
            schema_version=SCHEMA_VERSIONS["artifact"],
            artifact_type=next(iter(cls.outputs.values())),
            cache_key=cache_key,
            producer=Producer(stage_id=stage_id, version=cls.version, code_commit=code_commit),
            params=params,
            inputs=sorted(input_keys),
            created_utc=_now_utc(),
            files=relative_files,
            duration_s=duration_s,
        )
        files.dump(record, output_dir / ARTIFACT_FILE)

    def _cached_entries(self, scene_id: str, artifact_type: str) -> list[dict[str, object]]:
        """Liệt kê các thư mục cache hoàn chỉnh thuộc ``artifact_type`` của một cảnh."""
        scene_cache = self.workdir.cache_dir / scene_id
        if not scene_cache.is_dir():
            return []
        found: list[dict[str, object]] = []
        for entry in sorted(scene_cache.iterdir()):
            if not entry.is_dir() or entry.name.endswith(".partial"):
                continue
            artifact_file = entry / ARTIFACT_FILE
            if not artifact_file.is_file():
                continue
            try:
                record = files.load(artifact_file, ArtifactRecord)
            except Exception:  # noqa: BLE001
                continue
            if record.artifact_type == artifact_type:
                found.append(
                    {
                        "cache_key": record.cache_key,
                        "stage_id": record.producer.stage_id,
                        "version": record.producer.version,
                        "params": record.params,
                        "path": str(entry),
                    }
                )
        return found

    def status(self, scene_id: str) -> dict[str, dict[str, object]]:
        """Trả về trạng thái 6 lớp dữ liệu làm giàu của một cảnh (cho Studio và CLI).

        Args:
            scene_id: Định danh cảnh.

        Returns:
            Dict gồm ``ego_masks``, ``instances``, ``sky_masks``, ``smpl``, ``road`` và
            ``points_init`` (có danh sách artifact hình học để chọn cho stage khác).
        """
        scene = self._load_scene(scene_id)
        mask_states = camera_states(scene.root, scene.manifest)
        mask_done = sum(1 for item in mask_states if item["state"] != "pending")
        cached_instances = self._cached_entries(scene_id, "instances")
        cached_masks = self._cached_entries(scene_id, "masks")
        cached_smpl = self._cached_entries(scene_id, "smpl")
        cached_road = self._cached_entries(scene_id, "road")
        cached_points = self._cached_entries(scene_id, "points_init")

        has_gt_instances = (scene.root / "instances" / "instances_info.json").is_file()
        has_gt_road = (scene.root / "road").is_dir()
        has_gt_sky = (scene.root / "sky_masks").is_dir()
        has_gt_smpl = (scene.root / "humanpose").is_dir()

        return {
            "points_init": {"ready": bool(cached_points), "cached": cached_points},
            "ego_masks": {
                "ready": mask_done == len(mask_states) and len(mask_states) > 0,
                "done": mask_done,
                "total": len(mask_states),
                "source": "scene",
            },
            "instances": {
                "ready": has_gt_instances or bool(cached_instances),
                "has_gt": has_gt_instances,
                "cached": cached_instances,
                "source": "gt"
                if has_gt_instances
                else ("autolabel" if cached_instances else "none"),
            },
            "sky_masks": {
                "ready": has_gt_sky or bool(cached_masks),
                "has_gt": has_gt_sky,
                "cached": cached_masks,
            },
            "smpl": {
                "ready": has_gt_smpl or bool(cached_smpl),
                "has_gt": has_gt_smpl,
                "cached": cached_smpl,
            },
            "road": {
                "ready": has_gt_road or bool(cached_road),
                "has_gt": has_gt_road,
                "cached": cached_road,
            },
        }
