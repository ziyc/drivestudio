"""Kiểm tra đánh giá độ sẵn sàng theo từng phương pháp (``engine/readiness.py``)."""

from datetime import datetime, timezone

from drive2sim.core.schema import (
    CAMERA_TRACK,
    SCHEMA_VERSIONS,
    Check,
    Manifest,
    ReportSummary,
    ValidationReport,
)
from drive2sim.engine.readiness import assess_probe_readiness, assess_scene_readiness


def _manifest(
    camera_models: list[str],
    *,
    num_frames: int = 20,
    lidar: bool = True,
    cuboids: str = "none",
    dataset: str = "custom",
) -> Manifest:
    track = "fisheye" if any(CAMERA_TRACK[m] == "fisheye" for m in camera_models) else "pinhole"
    return Manifest.model_validate(
        {
            "schema_version": SCHEMA_VERSIONS["manifest"],
            "scene_id": f"{dataset}_seq-01",
            "source": {
                "dataset": dataset,
                "sequence_id": "seq-01",
                "converter": dataset,
                "converter_version": "0.1.0",
            },
            "track": track,
            "cameras": [
                {
                    "camera_id": f"cam_{i}",
                    "model": model,
                    "resolution": [1280, 720],
                    "shutter": "GLOBAL",
                }
                for i, model in enumerate(camera_models)
            ],
            "lidars": ["LIDAR"] if lidar else [],
            "timeline": {"reference_sensor": "cam_0", "num_frames": num_frames},
            "available": {"lidar": lidar, "cuboids": cuboids, "egocar_mask": False},
        }
    )


def test_readiness_fisheye_with_lidar_no_boxes() -> None:
    manifest = _manifest(
        ["opencv_pinhole", "opencv_fisheye", "ftheta"], lidar=True, cuboids="none"
    )
    by_id = {item["approach_id"]: item for item in assess_scene_readiness(manifest)}

    assert by_id["pvg"]["status"] == "ready"
    assert by_id["pvg"]["recommended_options"]["renderer"] in ("3dgeer", "3dgut")
    assert by_id["deformablegs"]["status"] == "ready"
    assert by_id["omnire"]["status"] == "blocked"
    assert any("box 3D" in r for r in by_id["omnire"]["reasons"])
    assert by_id["streetgs"]["status"] == "blocked"
    assert by_id["nurec"]["status"] == "blocked"


def test_readiness_camera_only_stereo_enables_mcgs_and_blocks_lidar_methods() -> None:
    manifest = _manifest(
        ["opencv_pinhole", "ideal_pinhole", "opencv_fisheye"], lidar=False, cuboids="none"
    )
    by_id = {item["approach_id"]: item for item in assess_scene_readiness(manifest)}

    # MCGS chạy được trên tập con 2 camera pinhole mà không cần LiDAR
    assert by_id["mcgs"]["status"] == "ready_with_warnings"
    assert by_id["mcgs"]["camera_subset"] == ["cam_0", "cam_1"]
    assert by_id["pvg"]["status"] == "blocked"
    assert any("LiDAR" in r for r in by_id["pvg"]["reasons"])


def test_readiness_blocks_all_enabled_methods_when_validation_has_errors() -> None:
    manifest = _manifest(["opencv_pinhole", "opencv_pinhole"], lidar=True, cuboids="gt")
    report = ValidationReport(
        schema_version=SCHEMA_VERSIONS["report"],
        scene_id=manifest.scene_id,
        created_utc=datetime.now(timezone.utc),
        summary=ReportSummary(errors=1, warnings=0),
        checks=[Check(check_id="pose.invalid", severity="error", message="pose hỏng")],
    )
    results = assess_scene_readiness(manifest, report)
    for item in results:
        if item["status"] != "disabled":
            assert item["status"] == "blocked"
            assert any("lỗi kiểm tra dữ liệu" in r for r in item["reasons"])


def test_assess_probe_readiness_propagates_warnings() -> None:
    items = assess_probe_readiness(
        ["opencv_pinhole", "opencv_pinhole"],
        num_frames=30,
        has_lidar=False,
        has_cuboids=False,
        extra_warnings=["cần xác nhận chiều extrinsics"],
    )
    by_id = {item["approach_id"]: item for item in items}
    assert by_id["mcgs"]["status"] == "ready_with_warnings"
    assert "cần xác nhận chiều extrinsics" in by_id["mcgs"]["warnings"]
