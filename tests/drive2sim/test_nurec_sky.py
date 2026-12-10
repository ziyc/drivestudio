"""Kiểm tra ghép bầu trời (cubemap ``*.sky.npz``) vào ảnh render NuRec khi chấm điểm.

- ``pixel_rays``: tia thế giới của pixel (pinhole và fisheye Kannala-Brandt).
- ``composite_sky``: ``A · (rgb + (1 - alpha) · sky) + b`` như ``composite_sky_and_affine`` của
  Instant NuRec; không có alpha thấp thì giữ nguyên ảnh.
- ``nurec_sky_eval.build_commands``: bốn lệnh (xuất view, dựng ảnh trời, chấm không và có trời).
"""

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from drive2sim.external.nurec.tools import ncore_sky_views as tool  # noqa: E402


def test_pinhole_rays_look_along_the_camera_axis_at_the_principal_point() -> None:
    K = np.array([[100.0, 0, 50], [0, 100.0, 40], [0, 0, 1]])
    c2w = np.eye(4)
    c2w[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)  # z camera → +x world
    rays = tool.pixel_rays(np.linalg.inv(c2w), K, np.zeros(4), "pinhole", 100, 80)
    assert rays.shape == (80, 100, 3)
    assert np.allclose(np.linalg.norm(rays, axis=-1), 1.0)
    # pixel gần tâm (u=50, v=40): tia theo +x của world
    assert np.allclose(rays[40, 50], [1, 0, 0], atol=0.01)
    # pixel bên phải ảnh nhìn sang phải của camera = -y world
    assert rays[40, 99, 1] < -0.3


def test_fisheye_rays_invert_the_kannala_brandt_projection() -> None:
    f, cx, cy = 300.0, 400.0, 400.0
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    radial = np.array([0.01, -0.002, 0.0, 0.0], dtype=np.float32)
    rays = tool.pixel_rays(np.eye(4), K, radial, "fisheye", 800, 800)
    theta = 0.9
    r = theta * (1 + radial[0] * theta**2 + radial[1] * theta**4)
    u, v = int(round(cx + f * r)), int(cy)  # trục x của camera
    ray = rays[v, u]
    assert np.arccos(ray[2]) == pytest.approx(theta, abs=0.02)
    assert ray[0] > 0 and abs(ray[1]) < 0.05


def test_composite_adds_sky_where_alpha_is_low_and_applies_affine() -> None:
    from drive2sim.external.nurec.tools.ncore_sky_views import composite_sky

    rgb = np.full((2, 2, 3), 0.2, np.float32)
    alpha = np.array([[1.0, 0.0], [0.5, 1.0]], np.float32)
    sky = np.full((2, 2, 3), 0.8, np.float32)
    identity = np.concatenate([np.eye(3), np.zeros((3, 1))], 1).astype(np.float32)
    out = composite_sky(rgb, alpha, sky, identity)
    assert out[0, 0] == pytest.approx([0.2] * 3)  # alpha 1: không đổi
    assert out[0, 1] == pytest.approx([1.0] * 3)  # alpha 0: 0,2 + 0,8
    assert out[1, 0] == pytest.approx([0.6] * 3)  # alpha 0,5: 0,2 + 0,4
    scaled = identity * 0.5
    scaled[:, 3] = 0.1
    assert composite_sky(rgb, alpha, sky, scaled)[0, 0] == pytest.approx([0.2] * 3)  # 0,1 + 0,1


def test_sky_eval_builds_four_commands(tmp_path: Path) -> None:
    from drive2sim.scripts import nurec_sky_eval

    commands = nurec_sky_eval.build_commands(
        clip_json=tmp_path / "clip.json",
        ply=tmp_path / "scene_nurec.ply",
        sky=tmp_path / "x.sky.npz",
        plan=tmp_path / "views.json",
        work=tmp_path / "work",
        frame_indices=[3, 1, 3],
        sensors=["camera_front_left_00", "camera_front_right_01"],
    )
    export, sky, plain, evaluate = commands
    assert export[export.index("--frame-indices") + 1] == "1,3"
    assert export[export.index("--cameras") + 1] == "camera_front_left_00,camera_front_right_01"
    assert sky[1].endswith("ncore_sky_views.py") or any(
        part.endswith("ncore_sky_views.py") for part in sky
    )
    assert "--sky-views" in evaluate and "--views-json" in evaluate
    assert "--sky-views" not in plain and plain[plain.index("--out") + 1].endswith("nosky")
