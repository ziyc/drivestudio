"""Kiểm tra tracking, chấm điểm theo lớp và backend fixture của prep.autolabel trên CPU."""

import copy
import json
import math
from pathlib import Path

import pytest

from drive2sim.autolabel.backends import BackendContext, GtNoiseBackend, backend_infos, get_backend
from drive2sim.autolabel.detection import Detection, yaw_matrix
from drive2sim.autolabel.evaluate import EvalBox, average_precision, evaluate
from drive2sim.autolabel.tracker import TrackerConfig, track_detections
from drive2sim.core import files
from drive2sim.core.schema import Manifest
from drive2sim.engine.enrich import SceneEnricher
from drive2sim.engine.registry import StageRegistry
from drive2sim.engine.workdir import Workdir
from drive2sim.stages.prep.autolabel import PrepAutolabelStage
from tests.drive2sim.samples import MANIFEST


def _box(frame: int, name: str = "car", track: str = "a", x: float = 0) -> EvalBox:
    return EvalBox(frame, name, (x, 0, 0), (4, 2, 1.5), 0, track)


def test_ap_perfect_empty_and_low_confidence_false_positive() -> None:
    assert average_precision([True, True], 2) == pytest.approx(1)
    assert average_precision([], 2) == 0
    assert average_precision([True, True, False], 2) == pytest.approx(1)
    assert average_precision([False, True, True], 2) < 1


def test_class_mismatch_is_not_tracking_match() -> None:
    result = evaluate([_box(0, "car")], [_box(0, "truck")])
    assert result["mAP"] == 0
    assert result["tracking"]["gt_boxes_matched"] == 0


def test_id_switch_counts_by_class_and_gt_identity() -> None:
    gt = [_box(0), _box(1), _box(2), _box(0, "pedestrian", x=10)]
    pred = [
        _box(0, track="p1"),
        _box(1, track="p2"),
        _box(2, track="p2"),
        _box(0, "pedestrian", track="person", x=10),
    ]
    result = evaluate(gt, pred)
    assert result["tracking"]["id_switches"] == 1
    assert result["tracking"]["gt_boxes_matched"] == 4
    assert set(result["ap"]) == {"car", "pedestrian"}


def test_jitter_ignores_nonconsecutive_frames_and_wraps_yaw() -> None:
    pred = [_box(0, x=0), _box(1, x=1), _box(2, x=2), _box(9, x=100)]
    assert evaluate([], pred)["jitter"]["center_accel_m"] == 0
    crossing = [
        EvalBox(0, "car", (0, 0, 0), (4, 2, 1), math.pi - 0.01, "a"),
        EvalBox(1, "car", (0, 0, 0), (4, 2, 1), -math.pi + 0.01, "a"),
    ]
    assert evaluate([], crossing)["jitter"]["yaw_change_rad"] == pytest.approx(0.02)


def test_tracker_keeps_class_identity_interpolates_short_gap_and_expires() -> None:
    boxes = [
        Detection(frame, name, 0.9, (float(frame), 0, 0), (4, 2, 1), 0)
        for frame, name in [(0, "car"), (2, "car"), (2, "truck"), (8, "car")]
    ]
    result, stats = track_detections(boxes, TrackerConfig(min_hits=1, max_age=2))
    assert stats["boxes_interpolated"] == 1
    car = [box for box in result if box.class_name == "car"]
    assert car[0].track_id == car[2].track_id
    assert car[-1].track_id != car[0].track_id
    assert len({box.track_id for box in result}) == 3


def _scene(tmp_path: Path) -> tuple[Workdir, Manifest]:
    workdir = Workdir(tmp_path)
    manifest = Manifest.model_validate(copy.deepcopy(MANIFEST))
    scene = workdir.scene_dir(manifest.scene_id)
    (scene / "instances").mkdir(parents=True)
    files.dump(manifest, scene / "manifest.yaml")
    (scene / "instances" / "instances_info.json").write_text(
        json.dumps(
            {
                "gt": {
                    "class_name": "vehicle.car",
                    "frame_annotations": {
                        "frame_idx": [0, 1, 2],
                        "obj_to_world": [yaw_matrix(0, (float(i), 0, 0)) for i in range(3)],
                        "box_size": [[4, 2, 1.5]] * 3,
                    },
                }
            }
        )
    )
    return workdir, manifest


def test_gt_noise_is_deterministic_and_explicit_fixture(tmp_path: Path) -> None:
    workdir, manifest = _scene(tmp_path)
    ctx = BackendContext(
        workdir.scene_dir(manifest.scene_id),
        manifest,
        tmp_path,
        tmp_path,
        "fixture",
        {"seed": 7, "drop_rate": 0},
        lambda *_: None,
        lambda: False,
    )
    first = GtNoiseBackend().detect(ctx)
    assert first == GtNoiseBackend().detect(ctx)
    assert all(box.track_id is None for box in first)
    fixture = next(
        item for item in backend_infos(ctx.scene_root, manifest) if item["name"] == "gt_noise"
    )
    assert fixture["fixture_only"] is True
    with pytest.raises(ValueError, match="chưa có"):
        get_backend("unknown")


def test_stage_fixture_writes_cache_and_reuses_it(tmp_path: Path) -> None:
    workdir, manifest = _scene(tmp_path)
    registry = StageRegistry()
    registry.register("prep.autolabel")(PrepAutolabelStage)
    enricher = SceneEnricher(workdir, registry)
    params = {
        "backend": "gt_noise",
        "tracker": "greedy",
        "min_hits": 1,
        "drop_rate": 0,
        "max_range_m": None,
    }
    result = enricher.run_stage(manifest.scene_id, "prep.autolabel", params)
    assert not result.cache_hit
    assert result.cache_key == enricher.cache_key(
        workdir.load_scene(manifest.scene_id), "prep.autolabel", params
    )
    provenance = json.loads((result.output_dir / "provenance.json").read_text())
    assert provenance["fixture_only"] is True
    assert (result.output_dir / "instances" / "instances_info.json").is_file()
    again = enricher.run_stage(manifest.scene_id, "prep.autolabel", params)
    assert again.cache_hit
    assert again.output_dir == result.output_dir
