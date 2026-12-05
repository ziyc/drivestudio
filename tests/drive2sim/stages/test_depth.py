"""Kiểm tra G2 bằng hình học giải tích và worker fixture, không tải checkpoint."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from drive2sim.core.schema import Manifest, Split
from drive2sim.core.sensors import CameraFrame
from drive2sim.engine.stage import Scene
from drive2sim.stages.init.depth import InitDepthParams, InitDepthStage, backproject_depth
from tests.drive2sim.samples import MANIFEST, SPLIT

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")


def test_backproject_optical_depth_and_world_translation() -> None:
    pose = np.eye(4)
    pose[:3, 3] = [10, 20, 30]
    camera = CameraFrame(
        "CAM_FRONT", 0, 0, Path("unused"), (2, 2), "ideal_pinhole", [2, 2, 0.5, 0.5], pose.tolist()
    )
    points, rows, columns = backproject_depth(np.array([[2, 0], [np.nan, 4]]), camera)
    np.testing.assert_allclose(points, [[9.5, 19.5, 32], [11, 21, 34]])
    assert rows.tolist() == [0, 1]
    assert columns.tolist() == [0, 1]


def test_fake_worker_artifact_excludes_test_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data" / "nuscenes_scene-0061"
    for name in ("images", "intrinsics", "extrinsics", "ego_pose"):
        (root / name).mkdir(parents=True)
    Image.new("RGB", (32, 16), (255, 64, 0)).save(root / "images/000_0.png")
    (root / "intrinsics/0.txt").write_text("16 16 16 8")
    np.savetxt(root / "extrinsics/0.txt", np.eye(4))
    np.savetxt(root / "ego_pose/000.txt", np.eye(4))
    manifest = Manifest.model_validate(MANIFEST)
    manifest.cameras[0].resolution = (32, 16)
    split = Split.model_validate(SPLIT)
    out = tmp_path / "cache" / "fixture"
    out.mkdir(parents=True)
    context = SimpleNamespace(
        workdir=tmp_path,
        output_dir=out,
        run_id="fixture",
        scene=Scene(manifest.scene_id, root, manifest),
        split=split,
        should_stop=lambda: False,
        report_peak_vram=lambda value: None,
    )
    monkeypatch.setenv("D2S_DEPTH_PYTHON", sys.executable)
    result = InitDepthStage().run(context, {}, InitDepthParams(backend="fake"))
    assert result == {"depth": out}
    with np.load(out / "points_init.npz") as arrays:
        assert arrays["points"].shape[1] == 3
        assert set(arrays["frame_indices"]) == {0}
        np.testing.assert_allclose(arrays["points"][:, 2], 10)
    assert (out / "depth_prior/000_0.npy").is_file()
    assert not (out / "depth_prior/008_0.npy").exists()
    metadata = json.loads((out / "depth_index.json").read_text())
    assert metadata["backend"] == "fake"
    assert metadata["training_pairs_only"]
