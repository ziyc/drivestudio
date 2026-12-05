"""Đo chất lượng Reality View không cần ảnh thật (GT): mặt đất trống, mỏng, độ sắc, Fixer.

File này chứa:
- ``ground_sharpness``: trung bình |Laplace| của ảnh xám trên mặt đất (càng nhoè càng nhỏ; ảo giác
  cũng làm nó tăng, nên phải xem cả ảnh). Lấy từ ``dir345.py`` của notebook 19.
- ``frame_metrics``: số đo một khung: ``ground_hole_pct`` (alpha < 0,5 trên mặt đất),
  ``ground_thin_pct`` (alpha < 0,9 trên mặt đất), ``alpha_lt_0_9_pct`` (alpha < 0,9 trên cả
  ảnh), ``sharp_render``, và khi có ảnh đã Fixer: ``sharp_fixed``, ``psnr_render_fixed``,
  ``delta_ground`` (|Δ| trung bình trên mặt đất, thang 0..1).
- ``aggregate``: trung bình các khung; với chunk thêm trung bình của khung trong ±``window`` khung
  quanh chỗ nối (``near_seams``) và phần còn lại (``far_from_seams``).
- ``measure_dir``: đọc thư mục ``render/``, ``alpha/``, tuỳ chọn ``fixed/``, ``ground/`` (đúng
  bố cục ``fixer_frames/`` của ``render.novel``, ``ground/`` do ``ncore_render_chase.py`` ghi).

Dòng lệnh:

    python -m drive2sim.scripts.novel_metrics <thư mục khung> [--seams seams.json]
        [--window 24] [--out novel_metrics.json]

Không có ``ground/`` thì mặt đất xấp xỉ bằng nửa dưới của ảnh và ghi rõ trong kết quả.
``render.novel`` xoá ``fixer_frames/`` khi vòng Fixer xong nên với F0, F1, C3 cần giữ khung
(chưa có tham số cho việc đó; xem báo cáo). Chỉ cần numpy và imageio. Dùng ở mục 5 của
``docs/experiments/long_drive_fullopt_vast.md``.
"""

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import numpy as np

from drive2sim.sim.coverage import HOLE_ALPHA, THIN_ALPHA

DEFAULT_WINDOW = 24
"""Nửa độ rộng vùng quanh chỗ nối, khung video (như ``SEAM_WINDOW_FRAMES``, ``engine/chunked``)."""


def ground_sharpness(rgb: np.ndarray, ground: np.ndarray) -> float:
    """Trung bình |Laplace| của ảnh xám trên mặt đất; ``nan`` nếu không có pixel mặt đất.

    Args:
        rgb: Ảnh ``[H, W, 3]``, ``uint8`` hoặc ``float`` (thang bất kỳ; kết quả theo thang đó).
        ground: Mặt nạ mặt đất ``bool[H, W]``.
    """
    gray = np.asarray(rgb, dtype=np.float64).mean(-1)
    lap = np.abs(
        4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    )
    mask = ground[1:-1, 1:-1]
    return float(lap[mask].mean()) if mask.any() else float("nan")


def frame_metrics(
    render: np.ndarray,
    alpha: np.ndarray,
    fixed: Optional[np.ndarray],
    ground: np.ndarray,
) -> dict[str, float]:
    """Số đo một khung (xem docstring file).

    Args:
        render: Ảnh render ``uint8[H, W, 3]``.
        alpha: Độ phủ splat ``float[H, W]`` trong ``[0, 1]``.
        fixed: Ảnh đã Fixer cùng cỡ, hoặc ``None``.
        ground: Mặt nạ mặt đất ``bool[H, W]``.

    Returns:
        Từ điển các số đo; phần phụ thuộc mặt đất bỏ qua nếu ``ground`` rỗng.
    """
    alpha = np.asarray(alpha, dtype=np.float32)
    row: dict[str, float] = {"alpha_lt_0_9_pct": float(100 * (alpha < THIN_ALPHA).mean())}
    if ground.any():
        total = float(ground.sum())
        row["ground_hole_pct"] = 100 * float((ground & (alpha < HOLE_ALPHA)).sum() / total)
        row["ground_thin_pct"] = 100 * float((ground & (alpha < THIN_ALPHA)).sum() / total)
    row["sharp_render"] = ground_sharpness(render, ground)
    if fixed is not None:
        diff = render.astype(np.float64) - fixed.astype(np.float64)
        mse = float((diff**2).mean())
        row["psnr_render_fixed"] = float("inf") if mse == 0 else 10 * math.log10(255.0**2 / mse)
        row["sharp_fixed"] = ground_sharpness(fixed, ground)
        if ground.any():
            row["delta_ground"] = float(np.abs(diff).mean(-1)[ground].mean() / 255.0)
    return row


def _mean_rows(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    """Trung bình từng số đo trên các khung có số đo đó (bỏ ``nan``); thêm số khung."""
    keys = sorted({key for row in rows for key in row})
    out: dict[str, float] = {"frames": float(len(rows))} if rows else {}
    for key in keys:
        values = [row[key] for row in rows if key in row and not math.isnan(row[key])]
        finite = [v for v in values if not math.isinf(v)]
        if finite:
            out[key] = float(np.mean(finite))
    return out


def aggregate(
    rows: Sequence[dict[str, float]], seams: Sequence[int], window: int = DEFAULT_WINDOW
) -> dict[str, dict[str, float]]:
    """Trung bình các khung, tách khung gần chỗ nối khỏi phần còn lại khi có chỗ nối.

    Args:
        rows: Kết quả ``frame_metrics`` theo thứ tự khung video.
        seams: Chỉ số khung video của chỗ nối (``seams.json``); rỗng thì không tách.
        window: Một khung gần chỗ nối nếu ``seam - window <= chỉ số < seam + window``.

    Returns:
        ``{"all": ..., "near_seams": ..., "far_from_seams": ...}``; hai khoá sau chỉ có khi có
        chỗ nối. ``frames`` trong mỗi nhóm là số khung.
    """
    result = {"all": _mean_rows(rows)}
    if seams:
        near = {i for seam in seams for i in range(seam - window, seam + window)}
        result["near_seams"] = _mean_rows([r for i, r in enumerate(rows) if i in near])
        result["far_from_seams"] = _mean_rows([r for i, r in enumerate(rows) if i not in near])
        result["near_seams"]["frames"] = float(sum(1 for i in range(len(rows)) if i in near))
    for group in result.values():
        if "frames" in group:
            group["frames"] = int(group["frames"])
    return result


def _read(path: Path) -> np.ndarray:
    import imageio.v2 as imageio

    return np.asarray(imageio.imread(path))


def measure_dir(frames_dir: Path, seams: Sequence[int] = (), window: int = DEFAULT_WINDOW) -> dict:
    """Đo mọi khung của ``frames_dir`` (``render/``, ``alpha/``, tuỳ chọn ``fixed/``, ``ground/``).

    Raises:
        FileNotFoundError: Nếu không có ảnh trong ``render/`` hoặc thiếu ``alpha/`` của một khung.
    """
    renders = sorted((frames_dir / "render").glob("*.png"))
    if not renders:
        raise FileNotFoundError(f"không có ảnh trong {frames_dir / 'render'}")
    has_fixed = (frames_dir / "fixed").is_dir()
    has_ground = (frames_dir / "ground").is_dir()
    rows = []
    for path in renders:
        render = _read(path)[..., :3]
        alpha = _read(frames_dir / "alpha" / path.name).astype(np.float32) / 255.0
        if alpha.ndim == 3:
            alpha = alpha[..., 0]
        if has_ground:
            ground = _read(frames_dir / "ground" / path.name) > 0
            if ground.ndim == 3:
                ground = ground[..., 0]
        else:
            ground = np.zeros(render.shape[:2], bool)
            ground[render.shape[0] // 2 :, :] = True  # xấp xỉ: nửa dưới của ảnh chase là mặt đường
        fixed = _read(frames_dir / "fixed" / path.name)[..., :3] if has_fixed else None
        if fixed is not None and fixed.shape != render.shape:
            import cv2

            fixed = cv2.resize(
                fixed, (render.shape[1], render.shape[0]), interpolation=cv2.INTER_AREA
            )
        rows.append(frame_metrics(render, alpha, fixed, ground))
    result = {
        "frames": len(rows),
        "ground_mask": "ground/" if has_ground else "lower_half (xấp xỉ)",
    }
    result.update(aggregate(rows, seams, window))
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm vào dòng lệnh."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("--seams", type=Path, help="seams.json do chunked_novel.py ghi")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--out", type=Path, help="mặc định <thư mục khung>/novel_metrics.json")
    args = parser.parse_args(argv)
    seams = []
    if args.seams:
        seams = json.loads(args.seams.read_text(encoding="utf-8"))["seam_video_frames"]
    result = measure_dir(args.frames_dir, seams, args.window)
    out = args.out or args.frames_dir / "novel_metrics.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["all"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
