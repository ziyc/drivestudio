"""Kiểm tra xuất vật động BezierGS (``BezierNodes``) bằng ``export_preview`` và ``export_ply``.

Dùng một checkpoint giả nhỏ (CPU): vật có file Gaussian và pose theo khung, ẩn ngoài khoảng xuất
hiện, và chỉ vật hiện ở khung được chọn vào ``scene.ply``.
"""

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("plyfile")

from drive2sim.recon.tools import export_ply, export_preview  # noqa: E402

NUM_FRAMES = 10
IDENTITY_TIME_CP = torch.tensor([0.0, 1 / 3, 2 / 3, 1.0])[:, None]


def _gaussian_params(count: int) -> dict:
    return {
        "_scales": torch.full((count, 3), -3.0),
        "_quats": torch.tensor([[1.0, 0, 0, 0]]).repeat(count, 1),
        "_features_dc": torch.rand(count, 3),
        "_features_rest": torch.zeros(count, 15, 3),
        "_opacities": torch.full((count, 1), 2.0),
    }


def _checkpoint(path: Path) -> None:
    """Nền 20 Gaussian; vật 0 đi thẳng theo x suốt cảnh, vật 1 đứng yên ở khung 3–5."""
    times = torch.linspace(0, 1, NUM_FRAMES)
    offsets = torch.randn(10, 3)
    line = torch.stack([torch.tensor([18.0 * k / 3, 0, 0]) for k in range(4)])
    still = torch.tensor([[5.0, 5.0, 0.0]]).repeat(4, 1)
    fv = torch.zeros(NUM_FRAMES, 2, dtype=torch.bool)
    fv[:, 0] = True
    fv[3:6, 1] = True
    bezier = {
        "_control_points": offsets[:, None, :].repeat(1, 4, 1),
        **_gaussian_params(10),
        "traj_control_points": torch.stack([line, still]),
        "time_control_points": torch.stack([IDENTITY_TIME_CP, IDENTITY_TIME_CP]),
        "point_ids": torch.arange(2).repeat_interleave(5)[:, None],
        "exist_range": torch.stack([torch.tensor([0.0, 1.0]), times[[3, 5]]]),
        "instances_fv": fv,
        "instances_size": torch.ones(2, 3),
        "instances_trans": torch.zeros(NUM_FRAMES, 2, 3),
        "normalized_timestamps": times,
    }
    background = {"_means": torch.randn(20, 3), **_gaussian_params(20)}
    torch.save({"models": {"Background": background, "BezierNodes": bezier}, "step": 5}, path)


def test_preview_writes_bezier_actors_with_poses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "checkpoint_final.pth"
    _checkpoint(ckpt)
    out = tmp_path / "preview"
    argv = ["x", "--ckpt", str(ckpt), "--out", str(out), "--source_run", "runs/s/a/r"]
    monkeypatch.setattr(sys, "argv", argv)
    export_preview.main()
    preview = json.loads((out / "preview.json").read_text())
    assert preview["rigid_actors"] == ["bezier_0000", "bezier_0001"]
    assert "bezier_nonrigid_motion" in preview["omitted"]
    assert (out / "actors" / "bezier_0001.spz").is_file()
    poses = json.loads((out / "actor_poses.json").read_text())
    assert poses["track_ids"] == ["bezier_0000", "bezier_0001"]
    table = poses["T_object_world"]
    assert len(table) == NUM_FRAMES and all(len(row) == 2 for row in table)
    assert table[0][1] is None and table[4][1] is not None  # vật 1 chỉ hiện ở khung 3–5
    last = torch.tensor(table[9][0]).reshape(4, 4)
    first = torch.tensor(table[0][0]).reshape(4, 4)
    assert torch.allclose(last[:3, 3] - first[:3, 3], torch.tensor([18.0, 0, 0]), atol=1e-4)


def test_ply_bakes_only_bezier_actors_visible_at_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "checkpoint_final.pth"
    _checkpoint(ckpt)
    for frame, expected in ((9, 5), (4, 10)):
        out = tmp_path / f"ply{frame}"
        argv = ["x", "--ckpt", str(ckpt), "--out", str(out), "--rigid_frame", str(frame)]
        monkeypatch.setattr(sys, "argv", argv)
        export_ply.main()
        sidecar = json.loads((out / "scene.json").read_text())
        assert sidecar["num_gaussians_per_node"][f"BezierNodes@frame{frame}"] == expected
