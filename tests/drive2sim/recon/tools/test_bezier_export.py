"""Kiểm tra ``recon/tools/bezier_export.py`` và ``check_bezier_motion.summarize``.

Vị trí Gaussian BezierGS đọc từ state checkpoint, khớp pose cứng từng vật theo khung (cho gói xem
trước) và đối chiếu quỹ đạo đã học với box.
"""

import math

import pytest

np = pytest.importorskip("numpy")

from drive2sim.recon.tools import bezier_export as be  # noqa: E402

# Hệ số Bernstein bậc 3 của hàm đồng nhất u = t.
IDENTITY_TIME_CP = np.array([0.0, 1 / 3, 2 / 3, 1.0])[:, None]


def _rotation_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _line_cp(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Control point bậc 3 của đoạn thẳng từ ``start`` tới ``end`` (tham số đều)."""
    return np.stack([start + (end - start) * k / 3 for k in range(4)])


def _state(num_frames: int = 10) -> dict:
    """Hai vật: vật 0 đi thẳng theo x (0 → 18 m) suốt cảnh, vật 1 đứng yên ở khung 3–5.

    Mỗi vật 5 Gaussian với độ lệch không đổi theo thời gian (vật cứng, không xoay).
    """
    rng = np.random.default_rng(0)
    offsets = rng.normal(size=(10, 3))
    control_points = np.repeat(offsets[:, None, :], 4, axis=1)  # [N, 4, 3], không đổi theo u
    traj = np.stack(
        [_line_cp(np.zeros(3), np.array([18.0, 0, 0])), np.repeat([[5.0, 5.0, 0.0]], 4, axis=0)]
    )
    times = np.linspace(0, 1, num_frames)
    fv = np.zeros((num_frames, 2), dtype=bool)
    fv[:, 0] = True
    fv[3:6, 1] = True
    box_trans = np.zeros((num_frames, 2, 3))
    box_trans[:, 0, 0] = 18.0 * times
    box_trans[:, 1] = [5.0, 5.0, 0.0]
    return {
        "_control_points": control_points,
        "point_ids": np.repeat([0, 1], 5)[:, None],
        "traj_control_points": traj,
        "time_control_points": np.stack([IDENTITY_TIME_CP, IDENTITY_TIME_CP]),
        "exist_range": np.array([[0.0, 1.0], [times[3], times[5]]]),
        "instances_fv": fv,
        "instances_trans": box_trans,
        "normalized_timestamps": times,
        "_opacities": np.full((10, 1), 2.0),  # logit; sigmoid ≈ 0.88
    }


def test_bernstein_partition_of_unity_and_identity_map() -> None:
    ts = np.linspace(0, 1, 7)[:, None]
    basis = be.bernstein(ts, 3)
    assert basis.shape == (7, 4)
    assert np.allclose(basis.sum(-1), 1.0)
    assert np.allclose(basis @ IDENTITY_TIME_CP, ts)


def test_timestamps_fall_back_to_linspace_for_old_checkpoints() -> None:
    state = _state()
    del state["normalized_timestamps"]
    assert np.allclose(be.timestamps(state), np.linspace(0, 1, 10))


def test_means_at_follows_trajectory_and_hides_outside_range() -> None:
    state = _state()
    means, valid = be.means_at(state, 0.5)
    offsets = state["_control_points"][:, 0]
    assert np.allclose(means[:5], offsets[:5] + [9.0, 0, 0])
    assert np.allclose(means[5:], offsets[5:] + [5.0, 5.0, 0])
    assert valid.all()
    _, valid_late = be.means_at(state, 0.9)
    assert valid_late[:5].all() and not valid_late[5:].any()


def test_rigid_fit_recovers_rotation_and_translation() -> None:
    rng = np.random.default_rng(1)
    src = rng.normal(size=(20, 3))
    rotation, translation = _rotation_z(0.7), np.array([1.0, -2.0, 0.5])
    dst = src @ rotation.T + translation
    fit_r, fit_t = be.rigid_fit(src, dst)
    assert np.allclose(fit_r, rotation, atol=1e-8)
    assert np.allclose(fit_t, translation, atol=1e-8)


def test_rigid_fit_with_too_few_points_is_translation_only() -> None:
    src = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    fit_r, fit_t = be.rigid_fit(src, src + [3.0, 0, 0])
    assert np.allclose(fit_r, np.eye(3))
    assert np.allclose(fit_t, [3.0, 0, 0])


def test_actor_tracks_pose_maps_local_gaussians_to_world() -> None:
    state = _state()
    tracks = be.actor_tracks(state, min_opacity=0.005)
    assert tracks.track_ids == ["bezier_0000", "bezier_0001"]
    times = state["normalized_timestamps"]
    for frame in range(10):
        means, _ = be.means_at(state, float(times[frame]))
        for actor in range(2):
            pose = tracks.poses[frame][actor]
            if (
                not state["exist_range"][actor, 0]
                <= times[frame]
                <= state["exist_range"][actor, 1]
            ):
                assert pose is None
                continue
            matrix = np.asarray(pose).reshape(4, 4)
            own = state["point_ids"][:, 0] == actor
            local = tracks.local_means[own]
            world = local @ matrix[:3, :3].T + matrix[:3, 3]
            assert np.allclose(world, means[own], atol=1e-6)
    assert max(tracks.rigid_residual) < 1e-6


def test_actor_tracks_ignore_transparent_gaussians_in_fit() -> None:
    state = _state()
    # Gaussian 0 gần trong suốt và tự chạy lệch 10 m theo u: không được làm lệch pose của vật 0.
    state["_control_points"][0] = _line_cp(np.zeros(3), np.array([0.0, 10.0, 0]))
    state["_opacities"][0] = -10.0
    tracks = be.actor_tracks(state, min_opacity=0.005)
    assert tracks.rigid_residual[0] < 1e-6


def test_trajectory_check_matches_boxes() -> None:
    report = be.trajectory_check(_state())
    moving = report[0]
    assert moving["track_id"] == "bezier_0000"
    assert moving["position_error_max_m"] < 1e-6
    assert moving["heading_cos_min"] == pytest.approx(1.0)
    assert moving["speed_ratio_median"] == pytest.approx(1.0)
    assert moving["box_steps"] == 9
    standing = report[1]
    assert standing["box_steps"] == 0  # box đứng yên: không có bước nào để so hướng
    assert standing["heading_cos_min"] is None


def test_trajectory_check_detects_reversed_motion() -> None:
    state = _state()
    state["instances_trans"][:, 0, 0] *= -1  # box đi ngược chiều với quỹ đạo đã học
    moving = be.trajectory_check(state)[0]
    assert moving["heading_cos_mean"] == pytest.approx(-1.0)
    assert moving["position_error_max_m"] == pytest.approx(36.0)


def test_trajectory_check_requires_box_positions() -> None:
    state = _state()
    del state["instances_trans"]
    with pytest.raises(ValueError, match="instances_trans"):
        be.trajectory_check(state)


def test_summary_flags_actor_moving_against_its_box() -> None:
    pytest.importorskip("torch")
    from drive2sim.recon.tools.check_bezier_motion import summarize

    state = _state()
    assert summarize(be.trajectory_check(state))["wrong_heading"] == []
    state["instances_trans"][:, 0, 0] *= -1
    summary = summarize(be.trajectory_check(state))
    assert summary["moving_actors"] == 1
    assert summary["wrong_heading"] == ["bezier_0000"]
    assert summary["position_error_max_m"] == pytest.approx(36.0)
