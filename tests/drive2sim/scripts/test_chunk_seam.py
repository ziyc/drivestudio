"""Kiểm tra ``drive2sim.scripts.chunk_seam``: đoạn chồng, so ảnh và kết luận nguyên nhân lệch."""

from collections.abc import Callable
from pathlib import Path

import pytest

# chunk_seam import numpy, cv2 ngay đầu file: bỏ qua trước khi import để .venv nhẹ không lỗi.
np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from drive2sim.scripts import chunk_seam  # noqa: E402


def _scene(shift: int = 0) -> "np.ndarray":
    """Ảnh có nhiều cạnh (để phase correlation bắt được độ dịch), dịch ngang ``shift`` pixel."""
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.random((96, 160, 3)).astype(np.float32), (5, 5), 0)
    return np.roll(base, shift, axis=1)


def test_overlaps_give_local_frames_for_each_run() -> None:
    items = chunk_seam.overlaps([(0, 175), (144, 319), (288, 463)])
    assert [(o.frames, o.local_a, o.local_b) for o in items] == [
        ((144, 175), (144, 175), (0, 31)),
        ((288, 319), (144, 175), (0, 31)),
    ]
    with pytest.raises(ValueError, match="không chồng"):
        chunk_seam.overlaps([(0, 10), (20, 30)])


@pytest.mark.parametrize(
    ("b", "verdict"),
    [
        (lambda a: a.copy(), "match"),
        (lambda a: np.clip(a * 0.7 + np.array([0.2, 0.12, 0.05]), 0, 1), "color"),
        (lambda a: _scene(4), "geometry"),
    ],
)
def test_diagnose_tells_color_from_geometry(
    b: "Callable[[np.ndarray], np.ndarray]", verdict: str
) -> None:
    a = _scene()
    rows = [chunk_seam.compare_pair(a, b(a)) for _ in range(3)]
    assert chunk_seam.diagnose(rows)["verdict"] == verdict


def test_shift_is_measured_in_pixels() -> None:
    row = chunk_seam.compare_pair(_scene(), _scene(3))
    assert row["shift_px"] == pytest.approx(3, abs=0.5)


def test_compare_dirs_reads_both_renders(tmp_path: Path) -> None:
    for name, shift in (("a", 0), ("b", 0)):
        render = tmp_path / name / chunk_seam.RENDER_DIR
        render.mkdir(parents=True)
        for i in range(2):
            image = (_scene(shift) * 255).astype(np.uint8)
            cv2.imwrite(str(render / f"{i:06d}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    result = chunk_seam.compare_dirs(tmp_path / "a", tmp_path / "b")
    assert result["summary"]["verdict"] == "match" and len(result["frames"]) == 2
    (tmp_path / "b" / chunk_seam.RENDER_DIR / "000001.png").unlink()
    with pytest.raises(ValueError, match="cùng đoạn chồng"):
        chunk_seam.compare_dirs(tmp_path / "a", tmp_path / "b")


def test_plan_prints_render_commands(capsys: pytest.CaptureFixture[str]) -> None:
    chunk_seam.main(
        ["plan", "--chunk", "0-175", "--chunk", "144-319", "--run", "r1", "--run", "r2"]
    )
    out = capsys.readouterr().out
    assert "d2s render novel r1 --preset chase --frames 144,175 --keep-frames" in out
    assert "d2s render novel r2 --preset chase --frames 0,31 --keep-frames" in out
