"""Bước cuối của vòng Fixer trong ``render.novel``: trộn ảnh đã vá, ghi ``novel_fixer.mp4``.

File này chứa:
- ``blend``: trộn một khung theo chế độ ``full`` (nguyên ảnh Fixer) hoặc ``holes`` (theo alpha
  của splat: ``alpha · render + (1 − alpha) · Fixer``, nên chỗ splat phủ kín giữ nguyên ảnh
  render, kể cả vạch kẻ đường và xe đã dựng).
- ``finish_fixer``: đọc ``fixer_frames/{render,alpha,fixed}``, trộn, ghi video và thêm mục
  ``fixer`` (``NovelFixer``) vào ``novel.json``.
- ``main``: điểm vào ``python -m drive2sim.sim.novel_fixer --dir <render_dir> --mode full|holes``.

Stage ``render.novel`` (``drive2sim/stages/render/novel.py``) chạy module này sau khi
``drive2sim.external.fixer`` vá xong ảnh (venv riêng của Fixer). Lý do ở ARCHITECTURE mục 2.20.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import imageio.v2 as imageio
import numpy as np

from drive2sim.core import files
from drive2sim.core.schema import NovelFixer, NovelRender
from drive2sim.sim.coverage import HOLE_ALPHA
from drive2sim.stages.render.novel import FIXER_DIR, FIXER_VIDEO_FILE, META_FILE


def blend(render: np.ndarray, fixed: np.ndarray, alpha: np.ndarray, mode: str) -> np.ndarray:
    """Trộn một khung.

    Args:
        render: Ảnh render ``uint8[H, W, 3]``.
        fixed: Ảnh Fixer cùng cỡ ``uint8[H, W, 3]``.
        alpha: Độ phủ của splat ``float[H, W]`` trong ``[0, 1]``.
        mode: ``full`` hoặc ``holes``.

    Returns:
        Ảnh ``uint8[H, W, 3]``.
    """
    if mode == "full":
        return fixed
    weight = np.clip(alpha, 0.0, 1.0)[..., None]
    mixed = weight * render.astype(np.float32) + (1.0 - weight) * fixed.astype(np.float32)
    return np.clip(np.round(mixed), 0, 255).astype(np.uint8)


def _resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Đổi cỡ ảnh Fixer về cỡ ảnh render (Fixer làm việc ở 1024×576)."""
    if image.shape[1] == width and image.shape[0] == height:
        return image
    import cv2

    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def finish_fixer(render_dir: Path, mode: str) -> NovelFixer:
    """Trộn mọi khung, ghi ``novel_fixer.mp4`` và cập nhật ``novel.json``.

    Args:
        render_dir: Thư mục ``render.novel/<render_id>/``.
        mode: ``full`` hoặc ``holes``.

    Returns:
        ``NovelFixer`` đã ghi vào ``novel.json``.

    Raises:
        FileNotFoundError: Nếu thiếu ảnh render, alpha hoặc ảnh Fixer của một khung.
    """
    frames_dir = render_dir / FIXER_DIR
    meta = files.load(render_dir / META_FILE, NovelRender)
    run_log = json.loads((frames_dir / "fixed" / "fixer_run.json").read_text(encoding="utf-8"))
    renders = sorted((frames_dir / "render").glob("*.png"))
    if not renders:
        raise FileNotFoundError(f"không có ảnh trong {frames_dir / 'render'}")
    fps = float(meta.params.get("fps", 10.0))
    video_part = render_dir / "novel_fixer.part.mp4"
    writer = imageio.get_writer(
        str(video_part), format="FFMPEG", mode="I", fps=fps, codec="libx264",
        pixelformat="yuv420p", macro_block_size=1,
    )  # fmt: skip
    delta_hole: list[float] = []
    delta_covered: list[float] = []
    try:
        for path in renders:
            render = imageio.imread(path)[..., :3]
            fixed_path = frames_dir / "fixed" / path.name
            alpha_path = frames_dir / "alpha" / path.name
            if not fixed_path.is_file() or not alpha_path.is_file():
                raise FileNotFoundError(f"thiếu ảnh Fixer hoặc alpha của khung {path.stem}")
            height, width = render.shape[:2]
            fixed = _resize(np.asarray(imageio.imread(fixed_path))[..., :3], width, height)
            alpha = np.asarray(imageio.imread(alpha_path), dtype=np.float32) / 255.0
            if alpha.ndim == 3:
                alpha = alpha[..., 0]
            out = blend(render, fixed, alpha, mode)
            writer.append_data(out)
            diff = np.abs(out.astype(np.float32) - render.astype(np.float32)).mean(-1) / 255.0
            hole = alpha < HOLE_ALPHA
            if hole.any():
                delta_hole.append(float(diff[hole].mean()))
            if (~hole).any():
                delta_covered.append(float(diff[~hole].mean()))
    except BaseException:
        writer.close()
        video_part.unlink(missing_ok=True)
        raise
    writer.close()
    video_part.replace(render_dir / FIXER_VIDEO_FILE)

    result = NovelFixer(
        video=FIXER_VIDEO_FILE,
        mode=mode,
        dtype=run_log["dtype"],
        timestep=int(run_log.get("timestep", 250)),
        frames=len(renders),
        seconds_per_image=round(float(run_log.get("seconds_per_image", 0.0)), 3),
        mean_delta_hole=round(float(np.mean(delta_hole)), 4) if delta_hole else None,
        mean_delta_covered=round(float(np.mean(delta_covered)), 4) if delta_covered else None,
    )
    meta.fixer = result
    files.dump(meta, render_dir / META_FILE)
    print(f"[render.novel] Fixer xong: {len(renders)} khung, {result.dtype}, {mode}", flush=True)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    """Điểm vào dòng lệnh ``python -m drive2sim.sim.novel_fixer``."""
    parser = argparse.ArgumentParser(description="Trộn ảnh Fixer và ghi novel_fixer.mp4")
    parser.add_argument("--dir", type=Path, required=True, help="Thư mục render.novel/<id>/")
    parser.add_argument("--mode", choices=("full", "holes"), default="full")
    args = parser.parse_args(argv)
    finish_fixer(args.dir, args.mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
