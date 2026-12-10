"""Test quy tắc của FastGS không cần PyTorch: cấu hình, lịch chạy, cách chọn ảnh.

Phần chấm điểm cần GPU; nó được so với bản cũ trong trainer bằng một script chạy tay trên GPU khi
dời code (B1 trong plan Faster-GS), không nằm trong bộ test này.
"""

from types import SimpleNamespace

import pytest

from drive2sim.recon.speedups.fastgs_rules import (
    FASTGS_DEFAULTS,
    model_schedule,
    parse_config,
    sample_view_ids,
    sample_view_ids_by_camera,
)

CTRL = SimpleNamespace(
    warmup_steps=500, refine_interval=100, reset_alpha_interval=3000, stop_split_at=15000
)


def test_parse_config() -> None:
    assert vars(parse_config(None)) == FASTGS_DEFAULTS
    cfg = parse_config({"enabled": True, "score_thresh": 2.0})
    assert cfg.enabled and cfg.score_thresh == 2.0 and cfg.num_views == 10
    with pytest.raises(AssertionError, match="unknown trainer.fastgs keys"):
        parse_config({"bogus": 1})


@pytest.mark.parametrize(
    "step,expected",
    [
        (500, (False, False)),  # chưa qua warmup
        (650, (False, False)),  # không phải bước refine
        (3100, (False, False)),  # ngay sau reset opacity: phase 100 <= refine_interval
        (1200, (True, False)),  # trong khoảng densify
        (14900, (True, False)),  # phase 2900 nhưng chưa qua prune_from
        (15100, (False, False)),  # đã dừng densify, chưa tới lần refine cuối trước reset
        (17900, (False, True)),  # lần refine cuối trước reset, sau prune_from: prune
        (29900, (False, True)),
    ],
)
def test_model_schedule(step: int, expected: tuple[bool, bool]) -> None:
    cfg = parse_config({"enabled": True})
    assert model_schedule(step, CTRL, 5, cfg, num_iters=30000) == expected


def test_model_schedule_limits() -> None:
    cfg = parse_config({"enabled": True})
    assert model_schedule(29900, CTRL, 5, cfg, num_iters=29900) == (False, False)  # bước cuối
    assert model_schedule(17900, CTRL, 5, parse_config({"prune": False}), 30000) == (False, False)
    # nhiều ảnh train: chờ thấy hết ảnh sau reset mới refine
    assert model_schedule(1200, CTRL, 1500, cfg, 30000) == (False, False)


def test_sample_view_ids() -> None:
    assert sample_view_ids(100, 10, 0.0) == list(range(0, 100, 10))
    ids = sample_view_ids(100, 10, 0.99)
    assert ids == sorted(set(ids)) and len(ids) == 10 and max(ids) <= 99
    assert sample_view_ids(4, 10, 0.5) == [0, 1, 2, 3]  # ít ảnh hơn số cần lấy


def _split(cams: int, frames: int) -> list[int]:
    """Camera của từng ảnh train theo thứ tự DriveStudio (khung trước, camera sau).

    Giữ lại 1/10 khung để test, như split every_nth_frame:10.
    """
    return [c for f in range(frames) if f % 10 for c in range(cams)]


def test_by_camera_matches_old_rule_for_one_camera() -> None:
    for offset in (0.0, 0.37, 0.99):
        new = sample_view_ids_by_camera(_split(1, 200), 10, offset)
        assert new == sample_view_ids(180, 10, offset)


def test_by_camera_sees_every_camera() -> None:
    """Rig 3 camera, 200 khung: luật cũ cho cả lượt rơi vào một camera, luật mới thấy cả ba."""
    cams = _split(3, 200)
    old = {cams[i] for i in sample_view_ids(len(cams), 10, 0.25)}
    assert len(old) == 1
    for offset in (0.0, 0.25, 0.8):
        ids = sample_view_ids_by_camera(cams, 10, offset)
        assert len(ids) == 10 and {cams[i] for i in ids} == {0, 1, 2}
    # nhiều camera hơn số ảnh cần lấy: không lỗi, không trùng
    six = _split(6, 30)
    assert len(sample_view_ids_by_camera(six, 4, 0.5)) == 4


def test_prune_opacity_exclude_defaults_to_no_class() -> None:
    assert FASTGS_DEFAULTS["prune_opacity_exclude"] == []
    assert parse_config({"prune_opacity_exclude": ["RigidNodes"]}).prune_opacity_exclude == [
        "RigidNodes"
    ]


def test_prune_mask_skips_opacity_rule_for_excluded_class() -> None:
    torch = pytest.importorskip("torch")
    from drive2sim.recon.speedups.fastgs_rules import prune_mask

    opacity = torch.tensor([0.05, 0.05, 0.5, 0.5])  # hai Gaussian dưới prune_min_opacity (0,1)
    error = torch.tensor([0.0, 1.0, 0.0, 1.0])  # hai Gaussian trên prune_score_thresh (0,9)
    cfg = parse_config({"prune_opacity_exclude": ["RigidNodes"]})
    plain, plain_low = prune_mask("Background", opacity, error, cfg)
    assert plain.tolist() == [True, True, False, True]
    assert plain_low.tolist() == [True, True, False, False]
    # lớp bị loại: opacity thấp không còn là lý do prune, lỗi cao vẫn là
    excluded, excluded_low = prune_mask("RigidNodes", opacity, error, cfg)
    assert excluded.tolist() == [False, True, False, True]
    assert not excluded_low.any()


def test_prune_mask_unchanged_when_nothing_is_excluded() -> None:
    torch = pytest.importorskip("torch")
    from drive2sim.recon.speedups.fastgs_rules import prune_mask

    opacity = torch.tensor([0.05, 0.5])
    error = torch.tensor([0.0, 1.0])
    mask, low = prune_mask("RigidNodes", opacity, error, parse_config(None))
    assert mask.tolist() == [True, True]
    assert low.tolist() == [True, False]
