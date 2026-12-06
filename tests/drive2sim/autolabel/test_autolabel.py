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


def test_fcos3d_camera_box_to_world_and_cross_camera_dedup() -> None:
    from drive2sim.autolabel.camera_worker import camera_box_to_world, dedup_cross_camera_boxes

    # Camera OpenCV nhìn dọc trục +X của world FLU: +Z_cam -> +X_w, +X_cam -> -Y_w, +Y_cam -> -Z_w
    cam_to_world = [
        [0.0, 0.0, 1.0, 1.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 1.5],
        [0.0, 0.0, 0.0, 1.0],
    ]
    # Đáy giữa (0, 1.5, 10) với cao 1.6m -> tâm hình học cam (0, 0.7, 10) -> world (11.0, 0.0, 0.8)
    center_w, size_lwh, yaw_w = camera_box_to_world(
        (0.0, 1.5, 10.0), (4.5, 2.0, 1.6), -math.pi / 2.0, cam_to_world, center_is_bottom=True
    )
    assert center_w == pytest.approx((11.0, 0.0, 0.8), abs=1e-6)
    assert size_lwh == (4.5, 2.0, 1.6)
    # yaw_cam = -pi/2 -> hướng +Z_cam -> hướng +X_w -> yaw_w = 0
    assert yaw_w == pytest.approx(0.0, abs=1e-6)

    # Hai camera cùng thấy 1 xe gần trùng vị trí -> giữ box điểm cao hơn, không xoá xe máy kế bên
    dets = [
        Detection(0, "car", 0.72, (10.0, 0.0, 0.8), (4.5, 2.0, 1.6), 0.0),
        Detection(0, "car", 0.91, (10.2, 0.1, 0.8), (4.5, 2.0, 1.6), 0.0),
        Detection(0, "motorcycle", 0.85, (10.1, 0.0, 0.6), (2.0, 0.8, 1.3), 0.0),
    ]
    kept = dedup_cross_camera_boxes(dets, iou_threshold=0.35)
    assert len(kept) == 2
    cars = [d for d in kept if d.class_name == "car"]
    assert len(cars) == 1 and cars[0].score == 0.91


def test_fcos3d_capabilities_and_mock_worker_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drive2sim.autolabel.backends import (
        AUTOLABEL_CAM_DIR_ENV,
        AUTOLABEL_CAM_PYTHON_ENV,
        FCOS3D_CKPT_NAME,
        FCOS3D_CONFIG_NAME,
        backend_names,
    )

    assert "fcos3d" in backend_names()
    assert PrepAutolabelStage.lidar_used({"backend": "fcos3d"}) is False

    # Cảnh thuần camera pinhole (không LiDAR, không box GT)
    workdir = Workdir(tmp_path / "work")
    raw = copy.deepcopy(MANIFEST)
    raw["available"]["lidar"] = False
    raw["available"]["cuboids"] = "none"
    raw["lidars"] = []
    manifest = Manifest.model_validate(raw)
    scene_dir = workdir.scene_dir(manifest.scene_id)
    scene_dir.mkdir(parents=True)
    files.dump(manifest, scene_dir / "manifest.yaml")

    # Fisheye-only phải bị từ chối rõ
    fisheye_raw = copy.deepcopy(raw)
    for cam in fisheye_raw["cameras"]:
        cam["model"] = "opencv_fisheye"
    fisheye_manifest = Manifest.model_validate(fisheye_raw)
    assert "pinhole" in (PrepAutolabelStage.backend_reason("fcos3d", fisheye_manifest) or "")

    # Tạo môi trường worker giả lập (executable python script) + checkpoint giả
    cam_env = tmp_path / "autolabel_cam"
    (cam_env / "checkpoints").mkdir(parents=True)
    (cam_env / "checkpoints" / FCOS3D_CKPT_NAME).write_bytes(b"fake-ckpt")
    (cam_env / "configs").mkdir()
    (cam_env / "configs" / FCOS3D_CONFIG_NAME).write_text("# fixture config\n")
    fake_py = tmp_path / "fake_cam_python.py"
    fake_py.write_text(
        "#!/usr/bin/env python3\n"
        "import argparse, json\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('-m'); p.add_argument('--job'); p.add_argument('--result')\n"
        "a = p.parse_args()\n"
        "job = json.loads(Path(a.job).read_text())\n"
        "out = Path(a.result).parent / 'detections_raw.json'\n"
        "dets = [{'frame': f, 'class_name': 'motorcycle', 'score': 0.88, "
        "'center': [float(10 + f), 0.0, 0.7], 'size': [2.0, 0.8, 1.3], 'yaw': 0.0, "
        "'track_id': None} for f in range(3)]\n"
        "out.write_text(json.dumps({'detections': dets}))\n"
        "Path(a.result).write_text(json.dumps({'schema_version': 'd2s-result/0.1', "
        "'job_id': job['job_id'], 'status': 'succeeded', 'outputs': {'detections': str(out)}, "
        "'duration_s': 0.01, 'peak_vram_mb': 0}))\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    monkeypatch.setenv(AUTOLABEL_CAM_DIR_ENV, str(cam_env))
    monkeypatch.setenv(AUTOLABEL_CAM_PYTHON_ENV, str(fake_py))

    assert PrepAutolabelStage.backend_reason("fcos3d", manifest, scene_dir) is None
    registry = StageRegistry()
    registry.register("prep.autolabel")(PrepAutolabelStage)
    enricher = SceneEnricher(workdir, registry)
    res = enricher.run_stage(
        manifest.scene_id,
        "prep.autolabel",
        {"backend": "fcos3d", "tracker": "greedy", "min_hits": 1, "max_range_m": None},
    )
    assert res.cache_hit is False
    assert (res.output_dir / "instances" / "instances_info.json").is_file()
    prov = json.loads((res.output_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["backend"] == "fcos3d"
    assert prov["fixture_only"] is False


def test_fcos3d_uses_sensor_intrinsics_and_rejects_distorted_images() -> None:
    from dataclasses import replace

    from drive2sim.autolabel.camera_worker import camera_matrix
    from drive2sim.core.sensors import CameraFrame

    camera = CameraFrame(
        camera_id="front",
        camera_idx=0,
        frame_idx=0,
        image_path=Path("frame.png"),
        size_wh=(640, 480),
        model="opencv_pinhole",
        intrinsics=[500, 510, 320, 240],
        T_cam_world=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    )
    assert camera_matrix(camera) == [[500, 0, 320], [0, 510, 240], [0, 0, 1]]
    with pytest.raises(ValueError, match="khử méo"):
        camera_matrix(replace(camera, intrinsics=[500, 510, 320, 240, 0.1]))


def test_camera_only_evaluation_ignores_gt_outside_the_cameras() -> None:
    """Backend chỉ camera trước không bị tính bỏ sót GT phía sau xe (FCOS3D nuScenes 0061)."""
    from types import SimpleNamespace

    from drive2sim.autolabel.evaluate import EvalBox, evaluate
    from drive2sim.autolabel.postprocess import camera_visibility

    # camera nhìn theo +z của world (T_cam_world = đơn vị), ảnh 100×100, fx = fy = 50
    cam = SimpleNamespace(
        model="opencv_pinhole",
        intrinsics=[50.0, 50.0, 50.0, 50.0],
        T_cam_world=[[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]],
        size_wh=(100, 100),
    )
    reader = SimpleNamespace(read_camera=lambda frame, camera_id: cam)
    visible = camera_visibility(reader, ["CAM_FRONT"])

    def box(z: float, track: str) -> EvalBox:
        return EvalBox(0, "car", (0.0, 0.0, z), (4.0, 2.0, 1.5), 0.0, track)

    front, behind = box(10.0, "a"), box(-10.0, "b")
    assert visible(front) and not visible(behind)
    pred = [EvalBox(0, "car", (0.0, 0.0, 10.0), (4.0, 2.0, 1.5), 0.0, "p", 0.9)]
    every_gt = evaluate([front, behind], pred)
    in_view = evaluate([front, behind], pred, visible=visible, visible_label="cameras:CAM_FRONT")
    assert every_gt["num_gt"] == 2 and in_view["num_gt"] == 1
    assert in_view["gt_filter"] == "cameras:CAM_FRONT"
    assert in_view["map"]["car"] > every_gt["map"]["car"]
