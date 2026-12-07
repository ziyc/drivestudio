"""Video đánh dấu chỗ Fixer vá trên mặt đường, từ ảnh đã có của một lần render chase.

Mỗi khung là hai ô. Trái: ảnh trước Fixer, tô hồng chỗ mặt đường trống (alpha < ``HOLE_ALPHA``),
cam chỗ splat phủ mỏng (alpha < ``THIN_ALPHA``). Phải: cả mặt đường thay bằng ảnh Fixer, phần còn
lại giữ nguyên ảnh render. "Mặt đường" là mặt phẳng đường trong 40 m (``coverage.ground_mask``),
nên gồm cả vỉa hè, cỏ và vật che trước mặt phẳng đó.

Cần ``fixer_frames/{render,alpha,ground,fixed}`` (``render.nurec_video`` với ``fixer``,
``keep_frames``); không chạy lại Fixer, không cần GPU.

File này chứa:
- ``mark``: tô màu một khung.
- ``ground_only``: ghép ảnh Fixer vào riêng mặt đường, mép mềm.
- ``write_marks``: ghi ``novel_fixer_marks.mp4``.
- ``main``: ``python -m drive2sim.sim.fixer_marks --dir <thư mục render>``.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2
import imageio.v2 as imageio
import numpy as np

from drive2sim.core import files
from drive2sim.core.schema import NovelRender
from drive2sim.sim.coverage import HOLE_ALPHA, THIN_ALPHA
from drive2sim.stages.render.novel import FIXER_DIR, META_FILE

MARKS_VIDEO_FILE = "novel_fixer_marks.mp4"
HOLE_COLOR = (255, 20, 147)
THIN_COLOR = (255, 140, 0)
TINT = 0.6
FEATHER_PX = 4.0


def mark(render: np.ndarray, alpha: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """Tô hồng chỗ trống, cam chỗ mỏng của mặt đường.

    Args:
        render: Ảnh trước Fixer ``uint8[H, W, 3]``.
        alpha: Độ phủ của splat ``float[H, W]`` trong ``[0, 1]``.
        ground: Mặt nạ mặt đường ``bool[H, W]``.

    Returns:
        Ảnh ``uint8[H, W, 3]``.
    """
    out = render.astype(np.float32)
    hole = ground & (alpha < HOLE_ALPHA)
    thin = ground & (alpha < THIN_ALPHA) & ~hole
    for region, color in ((hole, HOLE_COLOR), (thin, THIN_COLOR)):
        out[region] = (1 - TINT) * out[region] + TINT * np.asarray(color, np.float32)
    return np.round(out).astype(np.uint8)


def ground_only(render: np.ndarray, fixed: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """Ảnh Fixer trong mặt đường, ảnh render ở ngoài; mép chuyển dần ``FEATHER_PX`` pixel."""
    inside = cv2.distanceTransform(ground.astype(np.uint8), cv2.DIST_L2, 3)
    weight = np.clip(inside / FEATHER_PX, 0, 1)[..., None]
    mixed = weight * fixed.astype(np.float32) + (1 - weight) * render.astype(np.float32)
    return np.round(mixed).astype(np.uint8)


def _label(image: np.ndarray, parts: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
    x = 10
    for text, color in parts:
        cv2.putText(out, text, (x, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
        x += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0] + 18
    return out


def compose(
    render: np.ndarray, fixed: np.ndarray, alpha: np.ndarray, ground: np.ndarray
) -> np.ndarray:
    """Một khung của video: ô đánh dấu bên trái, ô chỉ vá mặt đường bên phải."""
    white = (255, 255, 255)
    left = _label(
        mark(render, alpha, ground),
        [
            ("before Fixer", white),
            (f"hole (alpha < {HOLE_ALPHA})", HOLE_COLOR),
            (f"thin (alpha < {THIN_ALPHA})", THIN_COLOR),
        ],
    )
    right = _label(ground_only(render, fixed, ground), [("after Fixer, road only", white)])
    return np.concatenate([left, right], axis=1)


def load_frame(frames_dir: Path, name: str) -> tuple[np.ndarray, ...]:
    """Đọc ``(render, fixed, alpha, ground)`` của một khung, ảnh Fixer đổi về cỡ render."""
    render = np.asarray(imageio.imread(frames_dir / "render" / name))[..., :3]
    height, width = render.shape[:2]
    fixed = np.asarray(imageio.imread(frames_dir / "fixed" / name))[..., :3]
    if fixed.shape[:2] != (height, width):
        fixed = cv2.resize(fixed, (width, height), interpolation=cv2.INTER_AREA)
    alpha = np.asarray(imageio.imread(frames_dir / "alpha" / name), np.float32) / 255
    ground = np.asarray(imageio.imread(frames_dir / "ground" / name)) > 127
    return render, fixed, alpha, ground


def write_marks(render_dir: Path) -> Path:
    """Ghi ``novel_fixer_marks.mp4`` cạnh ``novel_fixer.mp4``.

    Args:
        render_dir: Thư mục có ``novel.json`` và ``fixer_frames/``.

    Returns:
        Đường dẫn video.

    Raises:
        FileNotFoundError: Không có ảnh render, hoặc một khung thiếu ảnh.
    """
    frames_dir = render_dir / FIXER_DIR
    names = sorted(path.name for path in (frames_dir / "render").glob("*.png"))
    if not names:
        raise FileNotFoundError(f"không có ảnh trong {frames_dir / 'render'}")
    fps = float(files.load(render_dir / META_FILE, NovelRender).params.get("fps", 10.0))
    part = render_dir / "novel_fixer_marks.part.mp4"
    try:
        with imageio.get_writer(
            str(part), format="FFMPEG", mode="I", fps=fps, codec="libx264",
            pixelformat="yuv420p", macro_block_size=1,
        ) as writer:  # fmt: skip
            for name in names:
                writer.append_data(compose(*load_frame(frames_dir, name)))
        part.replace(render_dir / MARKS_VIDEO_FILE)
    finally:
        part.unlink(missing_ok=True)
    return render_dir / MARKS_VIDEO_FILE


def main(argv: Optional[list[str]] = None) -> int:
    """Điểm vào dòng lệnh."""
    parser = argparse.ArgumentParser(description="Video đánh dấu chỗ Fixer vá trên mặt đường")
    parser.add_argument("--dir", type=Path, required=True, help="Thư mục có fixer_frames/")
    print(write_marks(parser.parse_args(argv).dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
