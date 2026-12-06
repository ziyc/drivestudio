"""Kiểm tra phần gói xem trước 0.3 của ``export_preview``: mốc thời gian, cách vẽ, nền PVG.

Dùng checkpoint giả nhỏ (CPU) của PVG: nền có ``_taus``, ``_betas``, ``_velocity``; một Gaussian
mờ bị bỏ để kiểm tra tham số thời gian ghi đúng thứ tự Gaussian trong ``background.spz``.
"""

import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from drive2sim.recon.tools import export_preview  # noqa: E402

NUM_FRAMES = 4


def _pvg_checkpoint(model_dir: Path) -> Path:
    """Ghi checkpoint PVG 3 Gaussian (giữa gần trong suốt), ``config.yaml``, ``cameras.json``."""
    background = {
        "_means": torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]]),
        "_scales": torch.full((3, 3), -3.0),
        "_quats": torch.tensor([[1.0, 0, 0, 0]]).repeat(3, 1),
        "_features_dc": torch.rand(3, 3),
        "_features_rest": torch.zeros(3, 3, 3),
        "_opacities": torch.tensor([[2.0], [-10.0], [2.0]]),
        "_taus": torch.tensor([[0.0], [0.5], [0.04]]),
        "_betas": torch.log(torch.tensor([[0.2], [0.3], [0.1]])),
        "_velocity": torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]),
    }
    model_dir.mkdir(parents=True)
    ckpt = model_dir / "checkpoint_final.pth"
    torch.save({"models": {"Background": background}, "step": 1}, ckpt)
    config = {
        "data": {"start_timestep": 2},
        "trainer": {"render": {"render_mode": "ut", "near_plane": 0.2, "antialiased": True}},
        "render": {"fps": 10},  # cấu hình quay video, không phải cách vẽ của model
        "model": {"Background": {"ctrl": {"cycle_length": 0.2, "time_interval": 0.02}}},
    }
    (model_dir / "config.yaml").write_text(yaml.safe_dump(config))
    camera = {"name": "front", "c2w": [np.eye(4).tolist()] * NUM_FRAMES}
    (model_dir / "cameras.json").write_text(json.dumps({"cameras": [camera]}))
    return ckpt


def _run(ckpt: Path, out: Path, scene_dir: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    argv = ["x", "--ckpt", str(ckpt), "--out", str(out), "--source_run", "runs/s/pvg/r"]
    monkeypatch.setattr(sys, "argv", argv + ["--scene_dir", str(scene_dir)])
    export_preview.main()
    return json.loads((out / "preview.json").read_text())


def test_preview_writes_pvg_temporal_in_background_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = _pvg_checkpoint(tmp_path / "model")
    preview = _run(ckpt, tmp_path / "out", tmp_path / "scene", monkeypatch)
    assert preview["schema_version"] == "d2s-preview/0.3"
    assert preview["background_motion"] == "pvg"
    assert preview["temporal"] == {"background": "temporal/background.npz"}
    with np.load(tmp_path / "out" / "temporal" / "background.npz") as temporal:
        # Gaussian giữa bị bỏ vì quá mờ: còn Gaussian 0 và 2, đúng thứ tự
        assert temporal["taus"].tolist() == pytest.approx([0.0, 0.04])
        assert temporal["betas"].tolist() == pytest.approx([0.2, 0.1])
        assert temporal["velocity"].tolist() == [[1.0, 0, 0], [0, 0, 1.0]]
        assert float(temporal["cycle_length"]) == pytest.approx(0.2)
        assert float(temporal["time_interval"]) == pytest.approx(0.02)


def test_preview_records_render_settings_and_timeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = _pvg_checkpoint(tmp_path / "model")
    scene_dir = tmp_path / "scene"
    scene_dir.mkdir()
    (scene_dir / "timestamps.txt").write_text("\n".join(str(100 + 7 * i) for i in range(8)))
    preview = _run(ckpt, tmp_path / "out", scene_dir, monkeypatch)
    assert preview["render_mode"] == "ut" and preview["antialiased"] is True
    assert preview["near_plane"] == pytest.approx(0.2)
    assert preview["far_plane"] == pytest.approx(1e10)  # thiếu trong config: mặc định DriveStudio
    assert preview["timeline"] == "timeline.json"
    timeline = json.loads((tmp_path / "out" / "timeline.json").read_text())
    assert timeline == {"timestamps_us": [114, 121, 128, 135]}  # bắt đầu từ start_timestep 2


def test_preview_without_timestamps_has_no_timeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = _pvg_checkpoint(tmp_path / "model")
    preview = _run(ckpt, tmp_path / "out", tmp_path / "missing", monkeypatch)
    assert preview["timeline"] is None
    assert not (tmp_path / "out" / "timeline.json").exists()


def test_sh_is_cut_to_degree_the_model_renders_at_checkpoint_step() -> None:
    models = {
        "Background": {"_features_rest": torch.zeros(5, 15, 3)},
        "SMPLNodes": {"_features_rest": torch.zeros(2, 3, 3)},
        "Sky": {"base": torch.zeros(6, 4, 4, 3)},
    }
    # khoảng chung ở trainer (như config PVG), node có ctrl riêng thì ghi đè
    config = {
        "trainer": {"gaussian_ctrl_general_cfg": {"sh_degree_interval": 2000}},
        "model": {"SMPLNodes": {"ctrl": {"sh_degree_interval": 1000}}},
    }
    degrees = export_preview._limit_sh_to_active_degree(models, config, step=3000)
    # PVG run nhanh: 3000 // 2000 = bậc 1; người đã đủ bậc 1 của tensor
    assert degrees == {"Background": 1, "SMPLNodes": 1}
    assert models["Background"]["_features_rest"].shape == (5, 3, 3)
    assert models["SMPLNodes"]["_features_rest"].shape == (2, 3, 3)


def test_sh_is_kept_when_step_or_interval_unknown() -> None:
    models = {"Background": {"_features_rest": torch.zeros(5, 15, 3)}}
    assert export_preview._limit_sh_to_active_degree(models, {}, step=3000) == {"Background": 3}
    assert export_preview._limit_sh_to_active_degree(models, {"model": {}}, None) == {
        "Background": 3
    }


def test_sky_is_written_clamped_for_viewer_and_raw_for_server(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    base = torch.full((6, 4, 4, 3), 0.5)
    base[2, 0, 0] = torch.tensor([3.0, -1.5, 0.25])  # mặt +y (hàng 0, cột 2), giá trị ngoài [0, 1]
    names = export_preview._export_sky({"base": base}, str(tmp_path))
    assert names == ("sky_cube.jpg", "sky_cube.npz")
    with np.load(tmp_path / "sky_cube.npz") as raw:
        atlas = raw["atlas"]
    assert atlas.dtype == np.float16 and atlas.shape == (8, 12, 3)
    assert atlas[0, 8].tolist() == [3.0, -1.5, 0.25]  # không kẹp


def test_boxes_follow_object_nodes_like_run_tracks(tmp_path: Path) -> None:
    fv = torch.tensor([[True, False], [True, True]])
    rigid = {
        "instances_trans": torch.tensor([[[1.0, 2, 3], [0, 0, 0]], [[4.0, 5, 6], [7, 8, 9]]]),
        "instances_quats": torch.tensor([[[2.0, 0, 0, 0]] * 2, [[1.0, 0, 0, 0]] * 2]),
        "instances_fv": fv,
        "instances_size": torch.tensor([[4.5, 1.8, 1.5], [12.0, 2.5, 3.5]]),
    }
    models = {"RigidNodes": rigid, "Background": {"_means": torch.zeros(1, 3)}}
    config = {"model": {"RigidNodes": {"type": "drive2sim.recon.models.nodes.RigidNodes"}}}
    assert export_preview._export_boxes(models, config, str(tmp_path)) == "boxes.json"
    boxes = json.loads((tmp_path / "boxes.json").read_text())["boxes"]
    assert [b["track_id"] for b in boxes] == ["RigidNodes_0", "RigidNodes_1"]
    assert boxes[1]["node"] == "RigidNodes" and boxes[1]["size"] == [12.0, 2.5, 3.5]
    assert boxes[1]["T_object_world"][0] is None  # vật 1 vắng ở khung 0
    first = np.array(boxes[0]["T_object_world"][0]).reshape(4, 4)
    assert np.allclose(first[:3, :3], np.eye(3)) and first[:3, 3].tolist() == [1.0, 2.0, 3.0]
    assert export_preview._export_boxes({"Background": {}}, {}, str(tmp_path / "x")) is None


def test_boxes_accept_smpl_root_quats_with_joint_axis(tmp_path: Path) -> None:
    # SMPLNodes lưu quat gốc dạng (khung, người, 1, 4); trước đây làm export.preview lỗi.
    smpl = {
        "instances_trans": torch.tensor([[[1.0, 2, 3]], [[4.0, 5, 6]]]),
        "instances_quats": torch.tensor([[[[1.0, 0, 0, 0]]], [[[0.0, 0, 0, 1]]]]),
        "instances_fv": torch.tensor([[True], [True]]),
        "instances_size": torch.tensor([[0.6, 0.6, 1.7]]),
    }
    config = {"model": {"SMPLNodes": {"type": "drive2sim.recon.models.nodes.SMPLNodes"}}}
    assert export_preview._export_boxes({"SMPLNodes": smpl}, config, str(tmp_path)) == "boxes.json"
    (box,) = json.loads((tmp_path / "boxes.json").read_text())["boxes"]
    assert box["track_id"] == "SMPLNodes_0" and box["node"] == "SMPLNodes"
    second = np.array(box["T_object_world"][1]).reshape(4, 4)
    assert np.allclose(second[:3, :3], np.diag([-1.0, -1.0, 1.0]), atol=1e-6)  # quay 180° quanh z
