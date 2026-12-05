"""Kiểm tra ``SceneEnricher`` (làm giàu cấp cảnh) và nối ``instances`` trong ``resolve``."""

import json
from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import BaseModel

from drive2sim.core import files
from drive2sim.core.schema import SCHEMA_VERSIONS, Approach, ArtifactRecord, Manifest, Split
from drive2sim.engine.cache import ARTIFACT_FILE
from drive2sim.engine.enrich import SceneEnricher
from drive2sim.engine.registry import StageRegistry
from drive2sim.engine.resolve import BlockedError, resolve
from drive2sim.engine.run import create_run, execute_run
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.engine.workdir import Workdir
from drive2sim.stages.prep.masks_segformer import PrepMasksSegformerStage
from drive2sim.stages.prep.smpl import PrepSmplStage
from drive2sim.stages.train.drivestudio import (
    TrainDrivestudioStage,
    has_dynamic_masks,
    view_extras,
)
from tests.drive2sim.samples import MANIFEST, SPLIT


class _FakeAutoLabelParams(BaseModel):
    backend: str = "fake_lidar"
    seed: int = 0


class PrepAutolabelStage(Stage):
    """Stage giả lập G3 ``prep.autolabel`` sinh artifact ``instances`` vào cache."""

    stage_id: ClassVar[str] = "prep.autolabel"
    version: ClassVar[str] = "0.1.0"
    cacheable: ClassVar[bool] = True
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {"scene": "scene"}
    outputs: ClassVar[dict[str, str]] = {"instances": "instances"}
    Params: ClassVar[type[BaseModel]] = _FakeAutoLabelParams

    calls: ClassVar[int] = 0

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Ghi thư mục ``instances/`` giả lập để kiểm tra cache và nối artifact."""
        type(self).calls += 1
        inst_dir = ctx.output_dir / "instances"
        inst_dir.mkdir(parents=True, exist_ok=True)
        (inst_dir / "instances_info.json").write_text("{}", encoding="utf-8")
        (inst_dir / "frame_instances.json").write_text("{}", encoding="utf-8")
        return {"instances": inst_dir}


class _EmptyParams(BaseModel):
    pass


class TrainFakeStage(Stage):
    """Stage train giả lập nhận ``instances`` tuỳ chọn từ ``prep.autolabel``."""

    stage_id: ClassVar[str] = "train.fake"
    version: ClassVar[str] = "0.1.0"
    cacheable: ClassVar[bool] = False
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {
        "scene": "scene",
        "split": "split",
        "instances": "instances",
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"instances"})
    outputs: ClassVar[dict[str, str]] = {"model": "model"}
    Params: ClassVar[type[BaseModel]] = _EmptyParams

    seen_instances: ClassVar[list[Path]] = []

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Ghi nhận đường dẫn ``instances`` nhận được và tạo thư mục ``model/`` giả."""
        if "instances" in inputs:
            type(self).seen_instances.append(inputs["instances"])
        out = ctx.output_dir / "model"
        out.mkdir(parents=True, exist_ok=True)
        return {"model": out}


def _setup_scene_without_gt(tmp_path: Path) -> tuple[Workdir, Manifest, Split]:
    workdir = Workdir(tmp_path)
    workdir.data_dir.mkdir(parents=True, exist_ok=True)
    workdir.cache_dir.mkdir(parents=True, exist_ok=True)
    workdir.runs_dir.mkdir(parents=True, exist_ok=True)
    raw_manifest = json.loads(json.dumps(MANIFEST))
    raw_manifest["available"]["cuboids"] = "none"
    manifest = Manifest.model_validate(raw_manifest)
    split = Split.model_validate(SPLIT)
    scene_dir = workdir.scene_dir(manifest.scene_id)
    scene_dir.mkdir(parents=True, exist_ok=True)
    files.dump(manifest, scene_dir / "manifest.yaml")
    splits_dir = scene_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    files.dump(split, splits_dir / f"{split.split_id}.json")
    return workdir, manifest, split


def _make_approach(approach_id: str, stages: list[dict[str, object]]) -> Approach:
    return Approach.model_validate(
        {
            "schema_version": SCHEMA_VERSIONS["approach"],
            "approach_id": approach_id,
            "name": approach_id,
            "version": "0.1.0",
            "codebase": "drivestudio",
            "level": "L2",
            "dynamics": "boxes",
            "kind": "per_scene",
            "requires": {
                "camera_models": ["opencv_pinhole"],
                "cuboids": "required",
                "split_strategies": ["every_nth_frame"],
            },
            "stages": stages,
        }
    )


def _approach_with_autolabel() -> Approach:
    return _make_approach(
        "fake_autolabel",
        [
            {"stage": "prep.autolabel", "params": {"backend": "fake_lidar", "seed": 0}},
            {"stage": "train.fake", "params": {}},
        ],
    )


def test_scene_enricher_runs_independently_and_run_reuses_cache(tmp_path: Path) -> None:
    workdir, manifest, split = _setup_scene_without_gt(tmp_path)
    registry = StageRegistry()
    registry.register("prep.autolabel")(PrepAutolabelStage)
    registry.register("train.fake")(TrainFakeStage)
    PrepAutolabelStage.calls = 0
    TrainFakeStage.seen_instances = []

    enricher = SceneEnricher(workdir, registry=registry)
    before = enricher.status(manifest.scene_id)
    assert before["instances"]["ready"] is False
    assert before["instances"]["source"] == "none"

    first = enricher.run_stage(manifest.scene_id, "prep.autolabel", {"backend": "fake_lidar"})
    assert first.cache_hit is False
    assert PrepAutolabelStage.calls == 1
    assert (first.output_dir / ARTIFACT_FILE).is_file()
    record = files.load(first.output_dir / ARTIFACT_FILE, ArtifactRecord)
    assert record.artifact_type == "instances"

    second = enricher.run_stage(manifest.scene_id, "prep.autolabel", {"backend": "fake_lidar"})
    assert second.cache_hit is True
    assert second.output_dir == first.output_dir
    assert PrepAutolabelStage.calls == 1

    after = enricher.status(manifest.scene_id)
    assert after["instances"]["ready"] is True
    assert after["instances"]["source"] == "autolabel"

    # Tạo run mới trên cùng cảnh không có GT: resolve phải cho phép và execute_run phải hit cache!
    approach = _approach_with_autolabel()
    plan = resolve(approach, manifest, split, registry=registry)
    scene = workdir.load_scene(manifest.scene_id)
    run_dir = create_run(plan, workdir, scene, split)
    result = execute_run(run_dir, workdir, registry=registry)
    assert result.status == "succeeded"
    assert PrepAutolabelStage.calls == 1  # dùng lại 100% cache từ SceneEnricher
    assert len(TrainFakeStage.seen_instances) == 1
    assert TrainFakeStage.seen_instances[0] == first.output_dir


def test_resolve_still_blocks_missing_cuboids_without_instances_stage(tmp_path: Path) -> None:
    _, manifest, split = _setup_scene_without_gt(tmp_path)
    registry = StageRegistry()
    registry.register("train.fake")(TrainFakeStage)
    approach = _make_approach("needs_gt_only", [{"stage": "train.fake", "params": {}}])

    with pytest.raises(BlockedError, match="box 3D"):
        resolve(approach, manifest, split, registry=registry)


def test_cached_instances_artifact_wires_into_prep_and_train_stages(tmp_path: Path) -> None:
    assert "instances" in PrepMasksSegformerStage.optional_inputs
    assert "instances" in PrepSmplStage.optional_inputs
    assert "instances" in TrainDrivestudioStage.optional_inputs

    scene_root = tmp_path / "scene"
    scene_root.mkdir()
    cached_artifact = tmp_path / "cached_autolabel"
    (cached_artifact / "instances").mkdir(parents=True)
    (cached_artifact / "instances" / "instances_info.json").write_text("{}", encoding="utf-8")
    (cached_artifact / "dynamic_masks" / "all").mkdir(parents=True)

    extra = view_extras({"instances": cached_artifact})
    assert extra["instances"] == cached_artifact / "instances"
    assert extra["dynamic_masks"] == cached_artifact / "dynamic_masks"
    assert has_dynamic_masks(scene_root, extra) is True
    assert has_dynamic_masks(scene_root, {}) is False


def test_resolve_selected_artifacts_checks_scene_and_input_type(tmp_path: Path) -> None:
    workdir, manifest, _ = _setup_scene_without_gt(tmp_path)
    registry = StageRegistry()
    registry.register("prep.autolabel")(PrepAutolabelStage)
    registry.register("train.fake")(TrainFakeStage)
    enricher = SceneEnricher(workdir, registry)
    result = enricher.run_stage(manifest.scene_id, "prep.autolabel", {"backend": "fake_lidar"})
    selected = enricher.resolve_inputs(
        manifest.scene_id, "train.fake", {"instances": result.cache_key}
    )
    assert selected == {"instances": (result.output_dir, result.cache_key)}
    with pytest.raises(ValueError, match="không thuộc cảnh"):
        enricher.resolve_inputs("custom_other", "train.fake", {"instances": result.cache_key})
    with pytest.raises(ValueError, match="không nhận artifact"):
        enricher.resolve_inputs(manifest.scene_id, "prep.autolabel", {"scene": result.cache_key})
