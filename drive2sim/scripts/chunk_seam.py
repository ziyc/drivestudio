r"""Kiểm tra chỗ nối chunk: hai model render cùng khung của đoạn chồng, so ảnh xem lệch do đâu.

File này chứa:
- ``Overlap``, ``overlaps``: đoạn chồng của từng cặp chunk kề nhau và ``--frames`` (chỉ số khung
  cục bộ của từng run) để render đoạn đó bằng ``render.novel``.
- ``compare_pair``: so một cặp ảnh: PSNR, PSNR sau khi khớp màu (trung bình, độ lệch chuẩn từng
  kênh), chênh màu trung bình từng kênh, độ dịch ảnh (phase correlation, pixel) và chênh độ phủ.
- ``diagnose``: gom các khung thành kết luận: ``color`` (khớp màu thì PSNR tăng rõ),
  ``geometry`` (ảnh dịch nhau vài pixel: pose hoặc hình học), ``detail`` (còn lại), ``match``.
- ``main``: ``plan`` in lệnh render cho máy thuê; ``compare`` chấm hai thư mục ảnh render.

Dòng lệnh:

    python -m drive2sim.scripts.chunk_seam plan --chunk 0-175 --chunk 144-319 \\
        --run <run c1> --run <run c2>
    python -m drive2sim.scripts.chunk_seam compare --a <render c1> --b <render c2> --out seam.json

``plan`` in lệnh ``d2s render novel <run> --preset chase --frames <đầu>,<cuối> --keep-frames``
cho hai run của mỗi đoạn chồng; mỗi run vẽ đúng các khung đó theo quỹ đạo của chính nó.
``compare`` đọc ``fixer_frames/render/NNNNNN.png`` (và ``alpha/`` nếu có) của hai lần render đó;
hai thư mục phải có cùng số ảnh. Dùng trước khi chọn cách nối (cắt cứng như ``chunked_novel.py``
hay trộn): trộn chỉ giúp khi lệch là màu; lệch hình học thì trộn tạo bóng đôi. Cần numpy, opencv.
"""

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from drive2sim.scripts.chunked_novel import parse_range

RENDER_DIR = Path("fixer_frames") / "render"
ALPHA_DIR = Path("fixer_frames") / "alpha"
COLOR_GAIN_DB = 2.0  # khớp màu làm PSNR tăng hơn mức này: lệch chủ yếu do màu
SHIFT_PX = 1.5  # hai ảnh dịch nhau hơn mức này (pixel): lệch pose hoặc hình học
MATCH_DB = 35.0  # PSNR trên mức này: coi như trùng


@dataclass(frozen=True)
class Overlap:
    """Đoạn chồng của chunk ``a`` và chunk kế tiếp ``b``.

    Attributes:
        a: Chỉ số chunk đầu (theo thứ tự đã xếp).
        b: Chỉ số chunk sau.
        frames: Đoạn chồng trong cảnh, tính cả hai đầu.
        local_a: ``frames`` tính từ khung đầu của chunk ``a`` (``--frames`` của run ``a``).
        local_b: ``frames`` tính từ khung đầu của chunk ``b``.
    """

    a: int
    b: int
    frames: tuple[int, int]
    local_a: tuple[int, int]
    local_b: tuple[int, int]


def overlaps(ranges: Sequence[tuple[int, int]]) -> list[Overlap]:
    """Đoạn chồng của từng cặp chunk kề nhau (đã xếp theo khung đầu).

    Raises:
        ValueError: Hai chunk kề nhau không chồng nhau.
    """
    out = []
    for i in range(len(ranges) - 1):
        (a0, a1), (b0, b1) = ranges[i], ranges[i + 1]
        start, end = max(a0, b0), min(a1, b1)
        if start > end:
            raise ValueError(f"chunk {a0}-{a1} và {b0}-{b1} không chồng nhau")
        out.append(Overlap(i, i + 1, (start, end), (start - a0, end - a0), (start - b0, end - b0)))
    return out


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(1.0 / mse)


def _match_color(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Đổi trung bình và độ lệch chuẩn từng kênh của ``source`` về của ``target``."""
    mean_s, std_s = source.mean((0, 1)), source.std((0, 1)) + 1e-6
    mean_t, std_t = target.mean((0, 1)), target.std((0, 1))
    return np.clip((source - mean_s) / std_s * std_t + mean_t, 0.0, 1.0)


def compare_pair(
    a: np.ndarray,
    b: np.ndarray,
    alpha_a: Optional[np.ndarray] = None,
    alpha_b: Optional[np.ndarray] = None,
) -> dict:
    """So hai ảnh render của cùng một khung.

    Args:
        a: Ảnh của model ``a``, ``float[H, W, 3]`` trong [0, 1].
        b: Ảnh của model ``b``, cùng cỡ.
        alpha_a: Độ phủ của ``a`` trong [0, 1]; có cả hai thì ghi chênh độ phủ.
        alpha_b: Độ phủ của ``b``.

    Returns:
        ``psnr``, ``psnr_color_matched`` (khớp màu ``b`` theo ``a``), ``color_diff`` (trung bình
        ``b - a`` từng kênh), ``shift_px`` (độ dịch ảnh, pixel), ``coverage_diff`` (hoặc ``None``).
    """
    import cv2

    gray_a = cv2.cvtColor(a.astype(np.float32), cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(b.astype(np.float32), cv2.COLOR_RGB2GRAY)
    window = cv2.createHanningWindow(gray_a.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(gray_a, gray_b, window)
    coverage = None
    if alpha_a is not None and alpha_b is not None:
        coverage = float((alpha_b > 0.9).mean() - (alpha_a > 0.9).mean())
    return {
        "psnr": _psnr(a, b),
        "psnr_color_matched": _psnr(a, _match_color(b, a)),
        "color_diff": [float(v) for v in (b - a).mean((0, 1))],
        "shift_px": float(math.hypot(dx, dy)),
        "coverage_diff": coverage,
    }


def diagnose(rows: Sequence[dict]) -> dict:
    """Kết luận cho cả đoạn chồng từ số đo từng khung (trung vị, ít nhạy với khung lỗi).

    Returns:
        ``verdict`` (``match``, ``color``, ``geometry``, ``detail``) và trung vị các số đo.
    """
    finite = [r["psnr"] for r in rows if math.isfinite(r["psnr"])]
    psnr = float(np.median(finite)) if finite else math.inf
    matched = [r["psnr_color_matched"] for r in rows if math.isfinite(r["psnr_color_matched"])]
    psnr_matched = float(np.median(matched)) if matched else math.inf
    shift = float(np.median([r["shift_px"] for r in rows]))
    color = [float(np.median([r["color_diff"][c] for r in rows])) for c in range(3)]
    if psnr >= MATCH_DB:
        verdict = "match"
    elif shift > SHIFT_PX:
        verdict = "geometry"
    elif psnr_matched - psnr > COLOR_GAIN_DB:
        verdict = "color"
    else:
        verdict = "detail"
    return {
        "verdict": verdict,
        "frames": len(rows),
        "psnr": psnr,
        "psnr_color_matched": psnr_matched,
        "shift_px": shift,
        "color_diff": color,
    }


def _read(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image.astype(np.float32) / 255.0


def compare_dirs(dir_a: Path, dir_b: Path) -> dict:
    """So từng khung của hai lần render (``fixer_frames/render`` và ``alpha`` nếu có).

    Raises:
        ValueError: Hai thư mục không cùng số ảnh hoặc không có ảnh.
    """
    files_a = sorted((dir_a / RENDER_DIR).glob("*.png"))
    files_b = sorted((dir_b / RENDER_DIR).glob("*.png"))
    if not files_a or len(files_a) != len(files_b):
        raise ValueError(
            f"{dir_a} có {len(files_a)} ảnh, {dir_b} có {len(files_b)}: render cùng đoạn chồng"
        )
    rows = []
    for n, (fa, fb) in enumerate(zip(files_a, files_b)):
        alpha_a, alpha_b = dir_a / ALPHA_DIR / fa.name, dir_b / ALPHA_DIR / fb.name
        row = compare_pair(
            _read(fa),
            _read(fb),
            _read(alpha_a) if alpha_a.is_file() else None,
            _read(alpha_b) if alpha_b.is_file() else None,
        )
        rows.append({"index": n, **row})
    return {"summary": diagnose(rows), "frames": rows}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm vào dòng lệnh."""
    parser = argparse.ArgumentParser(prog="chunk_seam")
    actions = parser.add_subparsers(dest="action", required=True)
    plan = actions.add_parser("plan", help="in lệnh render đoạn chồng cho từng cặp chunk")
    plan.add_argument("--chunk", action="append", required=True, type=parse_range)
    plan.add_argument("--run", action="append", required=True, help="run của từng chunk")
    compare = actions.add_parser("compare", help="so hai lần render của cùng đoạn chồng")
    compare.add_argument("--a", required=True, type=Path)
    compare.add_argument("--b", required=True, type=Path)
    compare.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.action == "plan":
        if len(args.run) != len(args.chunk):
            parser.error("cần một --run cho mỗi --chunk")
        for item in overlaps(args.chunk):
            print(f"# đoạn chồng {item.frames[0]}-{item.frames[1]}: chunk {item.a} và {item.b}")
            for run, local in ((args.run[item.a], item.local_a), (args.run[item.b], item.local_b)):
                print(
                    f"d2s render novel {run} --preset chase --frames {local[0]},{local[1]} "
                    "--keep-frames"
                )
        return 0
    result = compare_dirs(args.a, args.b)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
