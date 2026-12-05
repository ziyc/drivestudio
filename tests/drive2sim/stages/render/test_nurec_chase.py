"""Kiểm tra Reality View của ``render.nurec_video`` (``preset: chase``) và ``ncore_render_chase``.

- Tham số: tuỳ chọn chase chỉ dùng với ``preset: chase``.
- Câu lệnh: render chase, thêm hai lệnh Fixer khi ``fixer``.
- Pose chase của NuRec bằng pose của ``render.novel`` cho cùng quỹ đạo nguồn, rig và dời đúng.
- Đọc pose nguồn từ ``views.npz`` và chọn đoạn khung.
"""

from pathlib import Path

import pytest

from drive2sim.stages.render.nurec_video import NurecVideoParams, build_chase_commands


def test_chase_options_need_the_chase_preset() -> None:
    for bad in ({"fixer": True}, {"shift_right_m": 1.5}, {"distance_m": 12}, {"frames": (0, 4)}):
        with pytest.raises(ValueError, match="preset: chase"):
            NurecVideoParams(**bad)
    with pytest.raises(ValueError, match="frames"):
        NurecVideoParams(preset="chase", frames=(5, 2))
    assert NurecVideoParams().preset is None  # video đi dọc mặc định không đổi


def test_chase_commands_pass_rig_and_add_fixer_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drive2sim.external import fixer

    monkeypatch.setattr(fixer, "fixer_command", lambda *args, **kwargs: ["fixer", "run"])
    params = NurecVideoParams(
        preset="chase", distance_m=12, elevation_deg=24, shift_right_m=1.5, frames=(0, 4)
    )
    (render,) = build_chase_commands(
        params, tmp_path / "s.ply", tmp_path / "v.npz", tmp_path / "chase", "front", "rid"
    )
    assert render[2].endswith("ncore_render_chase.py")
    assert render[render.index("--distance-m") + 1] == "12.0"
    assert render[render.index("--elevation-deg") + 1] == "24.0"
    assert render[render.index("--shift-right-m") + 1] == "1.5"
    assert render[render.index("--frames") + 1 :][:2] == ["0", "4"]
    assert "--keep-frames" not in render
    fixer_params = NurecVideoParams(preset="chase", fixer=True, fixer_mode="holes")
    commands = build_chase_commands(
        fixer_params, tmp_path / "s.ply", tmp_path / "v.npz", tmp_path / "chase", "front", "r"
    )
    assert len(commands) == 3 and "--keep-frames" in commands[0]
    assert commands[1] == ["fixer", "run"]
    assert commands[2][-2:] == ["--mode", "holes"]


def _views(count: int = 6) -> dict:
    np = pytest.importorskip("numpy")
    cameras, viewmats, Ks, frames, t_us = [], [], [], [], []
    for i in range(count):
        c2w = np.eye(4)
        c2w[:3, 0], c2w[:3, 1], c2w[:3, 2] = [0, -1, 0], [0, 0, -1], [1, 0, 0]
        c2w[:3, 3] = [float(i) * 2, 0.0, 1.6]
        cameras.append("front")
        viewmats.append(np.linalg.inv(c2w))
        Ks.append(np.array([[100, 0, 64], [0, 100, 36], [0, 0, 1]], dtype=np.float32))
        frames.append(i)
        t_us.append(i * 100_000)
    return {
        "camera": np.array(cameras), "viewmat": np.stack(viewmats), "K": np.stack(Ks),
        "frame": np.array(frames), "t_us": np.array(t_us),
    }  # fmt: skip


def test_source_from_views_selects_camera_and_frame_range() -> None:
    np = pytest.importorskip("numpy")
    from drive2sim.external.nurec.tools import ncore_render_chase as tool

    views = _views()
    source, K, rows = tool.source_from_views(views, "front", (1, 3))
    assert rows == [1, 2, 3] and [f for f, _ in source] == [0, 1, 2]
    assert np.allclose(source[0][1][:3, 3], [2.0, 0.0, 1.6])
    assert K[0, 0] == 100
    with pytest.raises(ValueError):
        tool.source_from_views(views, "other")
    assert tool.hz_from_timestamps(views["t_us"]) == pytest.approx(10.0)


def test_nurec_chase_poses_equal_render_novel_poses_for_same_trajectory() -> None:
    np = pytest.importorskip("numpy")
    from drive2sim.external.nurec.tools import ncore_render_chase as tool
    from drive2sim.sim import chase
    from drive2sim.sim.trajectory import Offset, chase_trajectory

    source, _, _ = tool.source_from_views(_views(), "front")
    ground = np.zeros(len(source))
    up = np.array([0.0, 0.0, 1.0])
    # mặc định: đúng pose của render.novel (render_video gọi chase_trajectory không rig, offset)
    expected = chase_trajectory(source, ground, up, 10.0)
    got = tool.chase_poses_for(source, ground, 10.0, {}, {})
    assert all(np.allclose(a, b) for (_, a), (_, b) in zip(got, expected))
    # rig chưa thấy của notebook 19
    rig = {"distance_m": 12.0, "elevation_deg": 24.0}
    expected = chase_trajectory(
        source, ground, up, 10.0, rig=chase.ChaseRig(**rig), offset=Offset(shift_right_m=1.5)
    )
    got = tool.chase_poses_for(source, ground, 10.0, rig, {"shift_right_m": 1.5})
    assert all(np.allclose(a, b) for (_, a), (_, b) in zip(got, expected))


def test_road_from_depth_recovers_flat_road() -> None:
    np = pytest.importorskip("numpy")
    from drive2sim.external.nurec.tools import ncore_render_chase as tool

    source, _, _ = tool.source_from_views(_views(), "front")
    width, height = 64, 48
    K = np.array([[40.0, 0, 32], [0, 40.0, 24], [0, 0, 1]])
    ys, _ = np.mgrid[0:height, 0:width]
    below = (ys + 0.5 - 24) / 40.0
    depth = np.where(below > 0, 1.6 / np.maximum(below, 1e-6), np.inf).astype(np.float32)
    road, assumed = tool.road_from_depth(source, K, {0: depth, 3: depth})
    assert not assumed and np.allclose(road, 0.0, atol=1e-3)
