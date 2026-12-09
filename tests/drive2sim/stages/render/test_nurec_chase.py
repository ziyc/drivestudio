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


def test_sky_needs_chase_preset_and_adds_two_steps_before_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``sky: true``: xuất pose chase, lấy mẫu trời ở môi trường NuRec, rồi render có ghép trời."""
    from drive2sim.external import nurec

    with pytest.raises(ValueError, match="preset: chase"):
        NurecVideoParams(sky=True)
    monkeypatch.setattr(nurec, "nurec_python", lambda: Path("/nurec/python"))
    params = NurecVideoParams(preset="chase", sky=True, frames=(0, 4))
    args = (params, tmp_path / "s.ply", tmp_path / "v.npz", tmp_path / "chase", "front", "rid")
    with pytest.raises(ValueError, match="sky.npz"):
        build_chase_commands(*args)
    export, sample, render = build_chase_commands(*args, tmp_path / "part00.sky.npz")
    views = str(tmp_path / "chase" / "chase_views.npz")
    sky = str(tmp_path / "chase" / "chase_sky.npz")
    assert export[export.index("--export-views") + 1] == views
    assert export[export.index("--frames") + 1 :][:2] == ["0", "4"]  # cùng tham số với render
    assert sample[0] == "/nurec/python" and sample[2].endswith("ncore_sky_views.py")
    assert sample[3:5] == [views, str(tmp_path / "part00.sky.npz")]
    assert render[render.index("--sky-views") + 1] == sky
    assert "--export-views" not in render


def test_chase_views_and_sky_views_round_trip(tmp_path: Path) -> None:
    """Pose chase ghi đúng định dạng ``ncore_sky_views.py`` đọc; ảnh trời khác cỡ được phóng."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from drive2sim.external.nurec.tools import ncore_render_chase as tool
    from drive2sim.external.nurec.tools.ncore_sky_views import composite_sky, pixel_rays

    K = np.array([[50.0, 0, 32], [0, 50.0, 18], [0, 0, 1]])
    poses = [(i, np.eye(4)) for i in range(3)]
    views = tool.chase_views(poses, K, 64, 36, "front")
    assert list(views["frame"]) == [0, 1, 2] and str(views["camera"][0]) == "front"
    assert (int(views["height"][0]), int(views["width"][0])) == (36, 64)
    rays = pixel_rays(views["viewmat"][0], views["K"][0], views["radial"][0], "pinhole", 64, 36)
    assert rays.shape == (36, 64, 3)
    half = np.empty(3, dtype=object)
    for i in range(3):
        half[i] = np.full((18, 32, 3), 0.5, np.float16)
    affine = np.repeat(np.concatenate([np.eye(3), np.zeros((3, 1))], 1)[None], 3, 0)
    np.savez(tmp_path / "sky.npz", sky=half, affine=affine)
    skies, affines = tool.load_sky_views(tmp_path / "sky.npz", 3, 64, 36)
    assert skies[0].shape == (36, 64, 3) and np.allclose(skies[0], 0.5)
    # pixel trống (alpha 0) lấy màu trời, pixel đặc giữ màu render
    rgb = np.zeros((36, 64, 3), np.float32)
    alpha = np.zeros((36, 64), np.float32)
    rgb[:, :10], alpha[:, :10] = 0.2, 1.0
    out = composite_sky(rgb, alpha, skies[0], affines[0])
    assert np.allclose(out[:, :10], 0.2) and np.allclose(out[:, 20:], 0.5)
    with pytest.raises(ValueError, match="--frames"):
        tool.load_sky_views(tmp_path / "sky.npz", 4, 64, 36)


def test_bad_render_id_is_rejected_before_rendering(tmp_path: Path) -> None:
    """Sai định dạng ``render_id`` thì dừng ngay, không vẽ cả video rồi mới lỗi."""
    pytest.importorskip("numpy")  # script import numpy ngay đầu file
    from drive2sim.external.nurec.tools import ncore_render_chase as tool

    args = ["s.ply", "v.npz", "--out", str(tmp_path), "--camera", "front"]
    with pytest.raises(SystemExit):
        tool.main([*args, "--render-id", "chase-1"])
