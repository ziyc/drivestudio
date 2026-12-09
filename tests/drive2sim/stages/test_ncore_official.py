"""Kiểm tra đường KITTI-360 chính thức của ``prep.ncore`` (không cần pickle ROSA).

- ``raw_kitti360_dir`` nhận thư mục có ``calibration/perspective.txt`` và ``data_poses.zip``.
- ``official_camera_infos`` dựng ``lidar2cam``, ``camera_intrinsic``, ``distortion_coefficients``
  cho bốn camera từ calib chính thức; ``lidar2cam`` nghịch đảo đúng extrinsics của ingest.
- ``official_items`` (công cụ converter) chọn khung có ảnh, LiDAR và pose, từ tên file trong tar.
- ``build_command`` thêm ``--infos`` khi có file thông tin camera.
"""

import json
import shutil
from pathlib import Path

import pytest

from drive2sim.ingest import kitti360 as ingest_kitti360
from drive2sim.stages.prep import ncore as prep_ncore
from tests.drive2sim.ingest.test_kitti360 import SEQ, make_raw


def test_raw_dir_without_rosa_metadata_is_accepted(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    make_raw(root)
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / prep_ncore.RAW_SOURCE_FILE).write_text(json.dumps({"raw_dir": str(root)}))
    assert prep_ncore.raw_kitti360_dir(scene) == root
    assert prep_ncore.has_rosa_metadata(root) == (root / prep_ncore.ROSA_META).is_dir()
    shutil.rmtree(root / prep_ncore.ROSA_META, ignore_errors=True)
    assert not prep_ncore.has_rosa_metadata(root)
    assert prep_ncore.raw_kitti360_dir(scene) == root  # chỉ còn calib chính thức


def test_official_infos_follow_the_ingest_extrinsics(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    root = tmp_path / "raw"
    make_raw(root)
    infos = prep_ncore.official_camera_infos(root)
    cameras = {"CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK_LEFT"}
    assert set(infos) == cameras | {prep_ncore.LIDAR_TO_POSE_KEY}
    calib = ingest_kitti360.read_calibration(root)
    extrinsics = ingest_kitti360.rig_extrinsics(calib)
    for camera, key in prep_ncore.INFO_KEYS.items():
        lidar_to_camera = np.array(infos[key]["lidar2cam"])
        assert np.allclose(lidar_to_camera @ np.array(extrinsics[camera]), np.eye(4), atol=1e-9)
    front = infos["CAM_FRONT"]
    assert front["camera_intrinsic"][0][0] == pytest.approx(552.5)
    assert front["camera_intrinsic"][0][2] == pytest.approx(682.0)
    fisheye = infos["CAM_BACK_RIGHT"]
    k1, k2, p1, p2, xi = fisheye["distortion_coefficients"]
    mei = calib.mei["image_02"]
    assert (k1, k2, xi) == (mei["k1"], mei["k2"], mei["xi"])
    assert fisheye["camera_intrinsic"][0][0] == pytest.approx(mei["gamma1"])
    assert fisheye["camera_intrinsic"][1][2] == pytest.approx(mei["v0"])


def test_official_items_keep_frames_with_image_lidar_and_pose(tmp_path: Path) -> None:
    from drive2sim.external.nurec.tools import official_infos

    root = tmp_path / "raw"
    make_raw(root)
    infos = prep_ncore.official_camera_infos(root)
    items = official_infos.official_items(root, SEQ, infos)
    # ảnh và LiDAR có khung 0..13; pose có 0-3, 8-12 (chỗ hở 4-7 vẫn là khung có ảnh)
    assert [item["frame_id"] for item in items] == list(range(14))
    assert all(SEQ in item["lidar_path"] for item in items)
    assert items[0]["images"]["CAM_FRONT"] is infos["CAM_FRONT"]


def test_build_command_passes_infos_file(tmp_path: Path) -> None:
    command = prep_ncore.build_command(
        tmp_path, tmp_path / "out", SEQ, 0, 10, ["image_00"], prep_ncore.PrepNcoreParams(), "seq",
        infos=tmp_path / "official_infos.json",
    )  # fmt: skip
    assert command[command.index("--infos") + 1].endswith("official_infos.json")
    plain = prep_ncore.build_command(
        tmp_path, tmp_path / "out", SEQ, 0, 10, ["image_00"], prep_ncore.PrepNcoreParams(), "seq"
    )
    assert "--infos" not in plain


def test_official_infos_carry_lidar_to_pose(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    root = tmp_path / "raw"
    make_raw(root)
    infos = prep_ncore.official_camera_infos(root)
    calib = ingest_kitti360.read_calibration(root)
    expected = np.array(ingest_kitti360.T_velo_pose(calib))
    assert np.allclose(np.array(infos[prep_ncore.LIDAR_TO_POSE_KEY]), expected)


def test_build_command_passes_the_rig_frame(tmp_path: Path) -> None:
    def command(params: prep_ncore.PrepNcoreParams) -> list[str]:
        return prep_ncore.build_command(
            tmp_path, tmp_path / "out", SEQ, 0, 10, ["image_00"], params, "seq_0_9"
        )

    default = command(prep_ncore.PrepNcoreParams())
    assert default[default.index("--rig-frame") + 1] == "pose"
    old = command(prep_ncore.PrepNcoreParams(rig_frame="camera"))
    assert old[old.index("--rig-frame") + 1] == "camera"
    # clip cũ (rig nghiêng; 0.3.0: xoay chưa trực chuẩn; 0.3.1: pose float64) không dùng lại
    assert prep_ncore.PrepNcoreStage.version == "0.3.2"
