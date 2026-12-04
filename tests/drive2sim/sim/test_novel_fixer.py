"""Kiểm tra ``drive2sim.sim.novel_fixer``: trộn theo alpha và ghi ``novel_fixer.mp4``.

Test ghi video bị bỏ qua nếu thiếu ``imageio`` hoặc ffmpeg (môi trường nhẹ không có).
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

imageio = pytest.importorskip("imageio.v2")

from drive2sim.core import files  # noqa: E402
from drive2sim.core.schema import NovelRender  # noqa: E402
from drive2sim.sim import novel_fixer  # noqa: E402
from drive2sim.stages.render.novel import FIXER_DIR, FIXER_VIDEO_FILE, META_FILE  # noqa: E402


def test_blend_keeps_covered_pixels_in_holes_mode() -> None:
    render = np.full((2, 2, 3), 200, dtype=np.uint8)
    fixed = np.zeros((2, 2, 3), dtype=np.uint8)
    alpha = np.array([[1.0, 0.0], [0.5, 1.0]])
    out = novel_fixer.blend(render, fixed, alpha, "holes")
    assert out[0, 0, 0] == 200 and out[0, 1, 0] == 0 and out[1, 0, 0] == 100
    assert np.array_equal(novel_fixer.blend(render, fixed, alpha, "full"), fixed)


def _write_render(render_dir: Path, frames: int) -> None:
    for sub in ("render", "alpha", "fixed"):
        (render_dir / FIXER_DIR / sub).mkdir(parents=True)
    for i in range(frames):
        name = f"{i:05d}.png"
        imageio.imwrite(
            render_dir / FIXER_DIR / "render" / name, np.full((32, 48, 3), 100, np.uint8)
        )
        alpha = np.full((32, 48), 255, np.uint8)
        alpha[:8] = 0
        imageio.imwrite(render_dir / FIXER_DIR / "alpha" / name, alpha)
        imageio.imwrite(
            render_dir / FIXER_DIR / "fixed" / name, np.full((64, 96, 3), 50, np.uint8)
        )
    (render_dir / FIXER_DIR / "fixed" / "fixer_run.json").write_text(
        json.dumps({"dtype": "fp32", "timestep": 250, "seconds_per_image": 1.5})
    )
    meta = NovelRender(
        render_id="20261202-000000-abcd",
        created_utc=datetime.now(timezone.utc),
        params={"fps": 5},
        num_frames=frames,
        width=48,
        height=32,
        model="opencv_pinhole",
        render_ms_mean=1.0,
        peak_vram_mb=0,
    )
    files.dump(meta, render_dir / META_FILE)


def test_finish_fixer_writes_video_and_updates_novel_json(tmp_path: Path) -> None:
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        pytest.skip("thiếu imageio-ffmpeg")
    _write_render(tmp_path, 3)
    result = novel_fixer.finish_fixer(tmp_path, "holes")
    assert (tmp_path / FIXER_VIDEO_FILE).is_file()
    meta = files.load(tmp_path / META_FILE, NovelRender)
    assert meta.fixer == result
    assert result.dtype == "fp32" and result.frames == 3 and result.mode == "holes"
    assert result.mean_delta_hole == pytest.approx(50 / 255, abs=1e-3)
    assert result.mean_delta_covered == pytest.approx(0.0, abs=1e-6)
