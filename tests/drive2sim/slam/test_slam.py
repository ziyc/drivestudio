"""Kiểm tra G1: calibration, đổi pose camera→ego, giới hạn và căn chỉnh ATE/RPE."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Optional

import pytest

from drive2sim.ingest.probe import probe_folder
from drive2sim.ingest.readers.geometry import identity_se3
from drive2sim.slam import SlamError, SlamParams
from drive2sim.slam.colmap_backend import postprocess
from drive2sim.slam.evaluate import trajectory_errors
from drive2sim.slam.geometry import invert_rigid
from drive2sim.slam.runner import run_slam
from drive2sim.slam.source import SlamCamera, SlamSource, colmap_camera, discover_source
from tests.drive2sim.ingest.test_probe import _png


def source(tmp_path: Path, count: int = 4) -> Path:
    root = tmp_path / "raw"
    (root / "cam_front").mkdir(parents=True)
    (root / "calib").mkdir()
    for index in range(count):
        (root / "cam_front" / f"{index:04d}.png").write_bytes(_png())
    (root / "calib" / "camera.json").write_text(
        json.dumps(
            {
                "camera_id": "cam_front",
                "model": "ideal_pinhole",
                "fx": 40,
                "fy": 40,
                "cx": 32,
                "cy": 24,
                "image_width": 64,
                "image_height": 48,
            }
        )
    )
    return root


def pose(x: float, y: float = 0) -> list[list[float]]:
    matrix = identity_se3()
    matrix[0][3], matrix[1][3] = x, y
    return matrix


def test_missing_poses_can_be_discovered_without_modifying_source(tmp_path: Path) -> None:
    root = source(tmp_path)
    assert not probe_folder(root).matched_cameras
    found = discover_source(root)
    assert len(found.cameras) == 1
    assert len(found.cameras[0].image_files) == 4
    assert not found.had_poses
    assert not list(root.glob("*pose*"))


@pytest.mark.parametrize(
    "model,values,expected",
    [
        ("ideal_pinhole", [40, 41, 32, 24], "PINHOLE"),
        ("opencv_pinhole", [40, 41, 32, 24, 0.1, 0.2, 0.3, 0.4, 0.5], "FULL_OPENCV"),
        ("opencv_fisheye", [40, 41, 32, 24, 0.1, 0.2, 0.3, 0.4], "OPENCV_FISHEYE"),
    ],
)
def test_colmap_models_preserve_calibration(
    model: str, values: list[float], expected: str
) -> None:
    camera = SlamCamera("front", [], (64, 48), model, values, identity_se3(), True)
    result_model, params = colmap_camera(camera)
    assert result_model == expected
    assert params[:4] == values[:4]
    if expected == "FULL_OPENCV":
        assert params[8] == 0.5


def test_unsupported_ftheta_fails_explicitly() -> None:
    camera = SlamCamera("front", [], (64, 48), "ftheta", [], identity_se3(), True)
    with pytest.raises(SlamError, match="ftheta"):
        colmap_camera(camera)


def test_multicamera_missing_extrinsics_is_rejected(tmp_path: Path) -> None:
    root = source(tmp_path)
    (root / "cam_side").mkdir()
    for path in (root / "cam_front").iterdir():
        (root / "cam_side" / path.name).write_bytes(path.read_bytes())
    with pytest.raises(SlamError, match="extrinsics"):
        discover_source(root)


def test_postprocessing_inverts_colmap_and_records_interpolation(tmp_path: Path) -> None:
    camera = SlamCamera(
        "front", [], (64, 48), "ideal_pinhole", [40, 40, 32, 24], identity_se3(), True
    )
    result = {
        "images": {
            f"{i:06d}.png": {"cam_from_world": invert_rigid(pose(float(i)))} for i in (0, 1, 3)
        }
    }
    report = postprocess(camera, result, SlamParams(), tmp_path, 4)
    assert report["registered_ratio"] == 0.75
    assert report["interpolated_frames"] == [2]
    rows = [
        [float(v) for v in line.split()]
        for line in Path(report["poses_file"]).read_text().splitlines()
    ]
    assert [row[3] for row in rows] == [0, 1, 2, 3]
    assert report["path_length_m"] is None


def test_low_registration_does_not_export_poses(tmp_path: Path) -> None:
    camera = SlamCamera(
        "front", [], (64, 48), "ideal_pinhole", [40, 40, 32, 24], identity_se3(), True
    )
    with pytest.raises(SlamError, match="đăng ký"):
        postprocess(camera, {"images": {}}, SlamParams(), tmp_path, 4)
    assert not (tmp_path / "poses.txt").exists()


def test_sfm_scale_never_claims_metric_trajectory() -> None:
    estimated = [pose(0), pose(2), pose(4, 2), pose(6, 4)]
    truth = [pose(10, 5), pose(11, 5), pose(12, 6), pose(13, 7)]
    result = trajectory_errors(estimated, truth)
    assert result["sim3"]["scale"] == pytest.approx(0.5)
    assert result["sim3"]["ate_m"]["rmse"] < 1e-8
    assert result["se3"]["ate_m"]["rmse"] > 0.5


def test_alignment_handles_world_rotation_and_translation() -> None:
    estimated = [pose(0), pose(1), pose(1, 2), pose(3, 4)]
    truth = [pose(-p[1][3] + 4, p[0][3] + 5) for p in estimated]
    for matrix in truth:
        matrix[0][:3] = [0, -1, 0]
        matrix[1][:3] = [1, 0, 0]
    result = trajectory_errors(estimated, truth)
    assert result["sim3"]["ate_m"]["rmse"] < 1e-8
    assert result["sim3"]["rpe_trans_m"]["rmse"] < 1e-8
    assert result["sim3"]["rpe_rot_deg"]["rmse"] < 1e-8


@pytest.mark.parametrize(
    "options",
    [
        {"scale": "lidar"},
        {"min_registered_ratio": 0},
        {"max_frames": 2},
        {"num_threads": 0},
        {"timeout_s": 0},
    ],
)
def test_invalid_parameters_fail_before_worker(options: dict) -> None:
    with pytest.raises(SlamError):
        SlamParams.from_dict(options)


def test_delta_is_validated() -> None:
    with pytest.raises(ValueError, match="delta"):
        trajectory_errors([pose(0)] * 3, [pose(0)] * 3, delta=0)


def test_source_runner_uses_pose_override_from_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = source(tmp_path)
    output = tmp_path / "result"
    seen = []

    def backend(
        camera: SlamCamera,
        source: SlamSource,
        target: Path,
        params: SlamParams,
        progress: Optional[Callable],
    ) -> dict[str, object]:
        seen.append((camera.camera_id, len(camera.image_files)))
        target.mkdir()
        poses = target / "poses.txt"
        poses.write_text(
            "\n".join(" ".join(str(v) for row in pose(i)[:3] for v in row) for i in range(4))
        )
        return {"poses_file": str(poses)}

    monkeypatch.setattr("drive2sim.slam.runner.get_backend", lambda _: backend)
    report = run_slam(root, output)
    assert seen == [("cam_front", 4)]
    ready = probe_folder(root, {"ego_pose": report["poses_file"]})
    assert ready.matched_cameras
