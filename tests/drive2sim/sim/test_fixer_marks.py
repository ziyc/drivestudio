"""Kiểm tra ``drive2sim.sim.fixer_marks``: tô màu và ghép riêng mặt đường."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
imageio = pytest.importorskip("imageio.v2")

from drive2sim.core import files  # noqa: E402
from drive2sim.core.schema import NovelRender  # noqa: E402
from drive2sim.sim import fixer_marks  # noqa: E402
from drive2sim.stages.render.novel import FIXER_DIR, META_FILE  # noqa: E402


def test_mark_only_colors_uncovered_ground() -> None:
    """Chỗ trống hồng, chỗ mỏng cam; đường phủ kín và ngoài mặt đường giữ nguyên."""
    render = np.full((1, 4, 3), 100, np.uint8)
    alpha = np.array([[0.2, 0.7, 1.0, 0.2]], np.float32)
    ground = np.array([[True, True, True, False]])
    out = fixer_marks.mark(render, alpha, ground)
    for column, color in ((0, fixer_marks.HOLE_COLOR), (1, fixer_marks.THIN_COLOR)):
        want = np.round(0.4 * 100 + 0.6 * np.array(color))
        assert np.abs(out[0, column] - want).max() <= 1
    assert (out[0, 2:] == 100).all()


def test_ground_only_keeps_render_outside_ground() -> None:
    """Ngoài mặt đường giữ ảnh render; sâu trong mặt đường là ảnh Fixer."""
    render, fixed = np.full((40, 40, 3), 200, np.uint8), np.zeros((40, 40, 3), np.uint8)
    ground = np.zeros((40, 40), bool)
    ground[20:] = True
    out = fixer_marks.ground_only(render, fixed, ground)
    assert (out[:20] == 200).all()
    assert (out[30:] == 0).all()


def test_write_marks_writes_side_by_side_video(tmp_path: Path) -> None:
    """Ghi video hai ô cạnh nhau, không để lại file tạm."""
    pytest.importorskip("imageio_ffmpeg")
    for sub, shape in (("render", (64, 96, 3)), ("fixed", (128, 192, 3)), ("alpha", (64, 96)),
                       ("ground", (64, 96))):  # fmt: skip
        (tmp_path / FIXER_DIR / sub).mkdir(parents=True)
        for i in range(3):
            imageio.imwrite(
                tmp_path / FIXER_DIR / sub / f"{i:06d}.png", np.full(shape, 200, np.uint8)
            )
    meta = NovelRender(
        render_id="20261207-000000-abcd", created_utc=datetime.now(timezone.utc),
        params={"fps": 5}, num_frames=3, width=96, height=64, model="opencv_pinhole",
        render_ms_mean=1.0, peak_vram_mb=0,
    )  # fmt: skip
    files.dump(meta, tmp_path / META_FILE)
    video = fixer_marks.write_marks(tmp_path)
    assert imageio.get_reader(video).get_data(0).shape == (64, 192, 3)
    assert [path.name for path in tmp_path.glob("*.mp4")] == [fixer_marks.MARKS_VIDEO_FILE]
