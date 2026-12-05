"""Kiểm tra hợp đồng package, dữ liệu hỏng và tính nhất quán của bộ chọn nguồn CARLA."""

import json
from pathlib import Path

import pytest

from drive2sim.sim.package_validation import validate_package
from drive2sim.stages.render.carla import carla_package
from tests.drive2sim.sim.package_samples import write_package


@pytest.mark.parametrize("schema", ["d2s-preview/0.2", "d2s-preview/0.3", "d2s-preview/0.4"])
def test_compatible_minor_uses_actual_contents(tmp_path: Path, schema: str) -> None:
    package = write_package(tmp_path / "run/d2s/stages/export.preview", schema)
    assert validate_package(package, require_cameras=True).schema_version == schema
    assert carla_package(package.parents[2]) == package


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", "d2s-preview/1.0"),
        ("schema_version", "d2s-run/0.3"),
        ("omitted", ["background_deformation"]),
        ("omitted", ["new_motion_representation"]),
        ("box_only_actors", ["unknown_actor"]),
        ("background_motion", "unknown_motion"),
        ("temporal", {"unused_component": "background.spz"}),
        ("sky", "../outside.jpg"),
        ("sky", "missing.jpg"),
        ("far_plane", 0.01),
    ],
)
def test_reader_and_selector_reject_unsupported_contents(
    tmp_path: Path, field: str, value: object
) -> None:
    package = write_package(tmp_path / "run/d2s/stages/export.preview")
    meta = json.loads((package / "preview.json").read_text())
    meta[field] = value
    (package / "preview.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        validate_package(package, require_cameras=True)
    assert carla_package(package.parents[2]) is None


@pytest.mark.parametrize("stamps", [[100, 100], [300, 100], [100], [True, 300], []])
def test_timeline_is_strict_and_matches_camera_frames(tmp_path: Path, stamps: list) -> None:
    package = write_package(tmp_path / "package")
    (package / "timeline.json").write_text(json.dumps({"timestamps_us": stamps}))
    with pytest.raises(ValueError):
        validate_package(package)


@pytest.mark.parametrize(
    ("field", "value"),
    [("model", "ftheta"), ("width", 0), ("c2w", [[]]), ("K", [[float("nan")] * 9] * 2)],
)
def test_invalid_camera_is_rejected_before_gpu_loading(
    tmp_path: Path, field: str, value: object
) -> None:
    package = write_package(tmp_path / "package")
    data = json.loads((package / "cameras.json").read_text())
    data["cameras"][0][field] = value
    (package / "cameras.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        validate_package(package, require_cameras=True)


def test_empty_actor_table_does_not_invent_zero_frame_scene(tmp_path: Path) -> None:
    package = write_package(tmp_path / "package")
    assert validate_package(package).rigid_actors == []


@pytest.mark.parametrize("field", ["render_mode", "near_plane", "far_plane", "antialiased"])
def test_automatic_source_selection_requires_recorded_render_settings(
    tmp_path: Path, field: str
) -> None:
    package = write_package(tmp_path / "run/d2s/stages/export.preview")
    data = json.loads((package / "preview.json").read_text())
    del data[field]
    (package / "preview.json").write_text(json.dumps(data))
    # Đường đọc legacy vẫn có mặc định; bộ chọn tự động không đoán thiết lập của model gốc.
    assert validate_package(package).source_run == "runs/example"
    assert carla_package(package.parents[2]) is None


def test_pose_table_can_keep_tracks_filtered_out_of_gaussian_export(tmp_path: Path) -> None:
    package = write_package(tmp_path / "package")
    poses = {"track_ids": ["filtered"], "T_object_world": [[None], [None]]}
    (package / "actor_poses.json").write_text(json.dumps(poses))
    assert validate_package(package).rigid_actors == []


def test_package_needs_at_least_one_camera_supported_by_its_rasterizer(tmp_path: Path) -> None:
    package = write_package(tmp_path / "package")
    data = json.loads((package / "cameras.json").read_text())
    data["cameras"][0].update(
        model="opencv_fisheye", distortion={key: 0 for key in ("k1", "k2", "k3", "k4")}
    )
    (package / "cameras.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="renderer"):
        validate_package(package, require_cameras=True)
    meta = json.loads((package / "preview.json").read_text())
    meta["render_mode"] = "ut"
    (package / "preview.json").write_text(json.dumps(meta))
    assert validate_package(package, require_cameras=True).render_mode == "ut"


def test_symlink_reference_must_stay_inside_package(tmp_path: Path) -> None:
    package = write_package(tmp_path / "package")
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"image")
    (package / "sky.jpg").symlink_to(outside)
    data = json.loads((package / "preview.json").read_text())
    data["sky"] = "sky.jpg"
    (package / "preview.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="sky.jpg"):
        validate_package(package)
