"""Chấm chung camera gốc cho các model trên cảnh dài: cùng khung test, cùng ảnh thật, cùng mặt nạ.

File này chứa:
- ``psnr``, ``ssim``: PSNR và SSIM trên pixel của mặt nạ (SSIM theo cửa sổ Gaussian 11×11).
- ``level_masks``: ba mức mặt nạ: ``full`` (cả ảnh), ``non_sky_body`` (bỏ trời và thân xe),
  ``box`` (vùng box 3D chiếu lên ảnh); thiếu mặt nạ thì mức đó là ``None``.
- ``coverage``: độ phủ, tỉ lệ pixel có alpha > 0,9.
- ``distance_bins``, ``subset_rows``, ``mean_metric``: nhóm theo ô quãng đường, theo đoạn khung.
- ``evaluate_model``: chấm một model từ thư mục ảnh render, ghi số theo từng ảnh.
- ``main``: dòng lệnh ``python -m drive2sim.scripts.compare_long``.

Cùng giao thức cho mọi model: ảnh thật và ảnh render đều đưa về độ phân giải 1/2 của ảnh gốc, cùng
khung test của split ``every8_stereo_long``, cùng ba mức mặt nạ. Ảnh render lấy từ thư mục
``<model>/render/<khung 3 chữ số>_<chỉ số camera>.png`` (cùng tên với ảnh của cảnh), tuỳ chọn
``<model>/alpha/`` cùng tên để tính độ phủ. Camera chỉ test (R2, ``image_01``) được báo riêng.
LPIPS (``lpips_score``) chỉ tính trên cả ảnh (không có phiên bản có mặt nạ) và cần gói ``lpips``
cùng PyTorch; thiếu thì để ``None``.

Chưa có thư mục ảnh render từ ``eval.standard`` hay ``eval.ncore``: hai stage này chưa ghi ảnh
render của khung test (``eval.ncore`` còn xoá ``views.npz``), nên cần bước xuất ảnh riêng trên máy
thuê trước khi chạy script này; xem báo cáo của ``docs/experiments/long_drive_fullopt_vast.md``.
Dùng ở mục 6 của kế hoạch đó. Cần numpy, opencv.
"""

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from drive2sim.engine.chunked import ego_positions

LEVELS = ("full", "non_sky_body", "box")
COVERED_ALPHA = 0.9
SCALE = 0.5
"""Hệ số thu nhỏ ảnh thật so với ảnh gốc của cảnh."""


def psnr(render: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """PSNR (dB, thang 255) trên pixel của mặt nạ; ``nan`` nếu rỗng, ``inf`` nếu giống hệt."""
    if not mask.any():
        return float("nan")
    diff = render.astype(np.float64)[mask] - gt.astype(np.float64)[mask]
    mse = float((diff**2).mean())
    return float("inf") if mse == 0 else 10 * math.log10(255.0**2 / mse)


def ssim(render: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """SSIM trung bình trên pixel của mặt nạ (cửa sổ Gaussian 11×11, σ 1,5); ``nan`` nếu rỗng."""
    if not mask.any():
        return float("nan")
    a, b = render.astype(np.float32) / 255.0, gt.astype(np.float32) / 255.0

    def blur(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b = blur(a * a) - mu_a**2, blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    return float(score.mean(axis=-1)[mask].mean())


def level_masks(
    shape: tuple[int, int],
    sky: Optional[np.ndarray],
    body: Optional[np.ndarray],
    box: Optional[np.ndarray],
) -> dict[str, Optional[np.ndarray]]:
    """Ba mức mặt nạ của một ảnh.

    Args:
        shape: ``(cao, rộng)`` của ảnh.
        sky: Mặt nạ trời ``bool[H, W]`` hoặc ``None``.
        body: Mặt nạ thân xe ``bool[H, W]`` hoặc ``None``.
        box: Vùng box 3D chiếu lên ảnh ``bool[H, W]`` hoặc ``None``.

    Returns:
        ``full`` (cả ảnh); ``non_sky_body`` (không phải trời, không phải thân xe; ``None`` nếu
        thiếu cả hai mặt nạ); ``box`` (``None`` nếu thiếu).
    """
    non_sky_body = None
    if sky is not None or body is not None:
        non_sky_body = np.ones(shape, bool)
        for excluded in (sky, body):
            if excluded is not None:
                non_sky_body &= ~excluded
    return {"full": np.ones(shape, bool), "non_sky_body": non_sky_body, "box": box}


def lpips_score(render: np.ndarray, gt: np.ndarray) -> Optional[float]:
    """LPIPS (mạng AlexNet, mặc định của gói ``lpips``) trên cả ảnh; ``None`` nếu thiếu gói.

    Args:
        render: Ảnh render ``uint8[H, W, 3]`` (BGR như OpenCV đọc).
        gt: Ảnh thật cùng cỡ.
    """
    try:
        import lpips
        import torch
    except ImportError:
        return None
    global _LPIPS_NET
    if _LPIPS_NET is None:
        _LPIPS_NET = lpips.LPIPS(net="alex", verbose=False)

    def tensor(image: np.ndarray) -> "torch.Tensor":
        rgb = image[..., ::-1].astype(np.float32) / 127.5 - 1.0
        return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None]

    with torch.no_grad():
        return float(_LPIPS_NET(tensor(render), tensor(gt)).item())


_LPIPS_NET = None


def coverage(alpha: np.ndarray) -> float:
    """Độ phủ: tỉ lệ pixel có alpha > ``COVERED_ALPHA``."""
    return float((np.asarray(alpha) > COVERED_ALPHA).mean())


def distance_bins(
    positions: Mapping[int, Sequence[float]], frames: Sequence[int], bin_m: float = 100.0
) -> dict[int, int]:
    """Ô quãng đường (0, 1, 2, ...) của từng khung, theo quãng đường xe đi từ khung đầu của cảnh.

    Args:
        positions: ``{khung: (x, y, z)}`` của tâm xe (``engine.chunked.ego_positions``).
        frames: Các khung cần xếp ô.
        bin_m: Độ rộng ô, mét.

    Returns:
        ``{khung: chỉ số ô}``; khung không có vị trí bị bỏ.
    """
    order = sorted(positions)
    travelled, total = {}, 0.0
    for previous, current in zip([None] + order[:-1], order):
        if previous is not None:
            total += float(np.linalg.norm(np.subtract(positions[current], positions[previous])))
        travelled[current] = total
    return {f: int(travelled[f] // bin_m) for f in frames if f in travelled}


def subset_rows(
    rows: Sequence[dict], ranges: Mapping[str, tuple[int, int]]
) -> dict[str, list[dict]]:
    """Tách các dòng theo đoạn khung ``(đầu, cuối)`` (tính cả hai đầu) của từng tập con."""
    return {
        name: [row for row in rows if low <= row["frame"] <= high]
        for name, (low, high) in ranges.items()
    }


def mean_metric(rows: Sequence[dict], key: str) -> Optional[float]:
    """Trung bình ``key`` trên các dòng có giá trị hữu hạn; ``None`` nếu không có."""
    values = [row[key] for row in rows if row.get(key) is not None and math.isfinite(row[key])]
    return float(np.mean(values)) if values else None


def _read(path: Path) -> Optional[np.ndarray]:
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.is_file() else None


def _read_mask(
    directory: Optional[Path], name: str, shape: tuple[int, int]
) -> Optional[np.ndarray]:
    """Mặt nạ ``<thư mục>/<tên>.png`` đưa về cỡ ``shape`` (cao, rộng); ``None`` nếu không có."""
    if directory is None:
        return None
    raw = _read(directory / f"{name}.png")
    if raw is None:
        return None
    if raw.ndim == 3:
        raw = raw[..., 0]
    resized = cv2.resize(raw, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return resized > 0


def evaluate_model(
    model_dir: Path,
    gt_dir: Path,
    names: Sequence[tuple[int, str, str]],
    sky_dir: Optional[Path] = None,
    body_dir: Optional[Path] = None,
    box_dir: Optional[Path] = None,
) -> list[dict]:
    """Chấm một model trên các ảnh test.

    Args:
        model_dir: Thư mục có ``render/`` và tuỳ chọn ``alpha/``.
        gt_dir: Thư mục ảnh thật (``<tên>.png`` hoặc ``.jpg``), đưa về 1/2 độ phân giải.
        names: ``[(khung, tên ảnh, camera_id)]`` của các ảnh test.
        sky_dir: Thư mục mặt nạ trời, tên như ảnh.
        body_dir: Thư mục mặt nạ thân xe.
        box_dir: Thư mục mặt nạ vùng box.

    Returns:
        Mỗi ảnh một dòng: ``frame``, ``camera``, ``coverage`` (hoặc ``None``) và, với mỗi mức,
        ``psnr_<mức>``, ``ssim_<mức>`` (``None`` khi mức không có mặt nạ) và ``lpips_full``; ảnh
        render thiếu thì bỏ.
    """
    rows = []
    for frame, name, camera in names:
        render = _read(model_dir / "render" / f"{name}.png")
        gt = _read(gt_dir / f"{name}.png")
        if gt is None:
            gt = _read(gt_dir / f"{name}.jpg")
        if render is None or gt is None:
            continue
        gt = cv2.resize(gt, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)[..., :3]
        render = render[..., :3]
        if render.shape != gt.shape:
            render = cv2.resize(render, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
        shape = gt.shape[:2]
        levels = level_masks(
            shape,
            _read_mask(sky_dir, name, shape),
            _read_mask(body_dir, name, shape),
            _read_mask(box_dir, name, shape),
        )
        alpha = _read(model_dir / "alpha" / f"{name}.png")
        row: dict = {
            "frame": frame,
            "camera": camera,
            "coverage": coverage(alpha / 255.0) if alpha is not None else None,
        }
        row["lpips_full"] = lpips_score(render, gt)
        for level, mask in levels.items():
            row[f"psnr_{level}"] = psnr(render, gt, mask) if mask is not None else None
            row[f"ssim_{level}"] = ssim(render, gt, mask) if mask is not None else None
        rows.append(row)
    return rows


def summarize(
    rows: Sequence[dict],
    positions: Mapping[int, Sequence[float]],
    ranges: Mapping[str, tuple[int, int]],
    test_only_cameras: Sequence[str],
    bin_m: float = 100.0,
) -> dict:
    """Bảng số của một model: theo tập con và mức, theo ô quãng đường, và R2.

    Args:
        rows: Kết quả ``evaluate_model``.
        positions: Vị trí xe theo khung của cảnh.
        ranges: Các tập con khung, ví dụ ``{"0-319": (0, 319), "0-463": (0, 463)}``.
        test_only_cameras: Camera chỉ test (R2), báo riêng, không vào bảng chính.
        bin_m: Độ rộng ô quãng đường, mét.

    Returns:
        ``{"subsets": ..., "per_100m": ..., "r2": ...}``.
    """
    keys = [f"{metric}_{level}" for metric in ("psnr", "ssim") for level in LEVELS] + [
        "lpips_full"
    ]
    main = [row for row in rows if row["camera"] not in test_only_cameras]
    shifted = [row for row in rows if row["camera"] in test_only_cameras]
    subsets = {}
    for name, part in subset_rows(main, ranges).items():
        subsets[name] = {
            "images": len(part),
            "coverage": mean_metric(part, "coverage"),
            **{key: mean_metric(part, key) for key in keys},
        }
    bins = distance_bins(positions, sorted({row["frame"] for row in main}), bin_m)
    per_bin: dict[int, list[dict]] = {}
    for row in main:
        if row["frame"] in bins:
            per_bin.setdefault(bins[row["frame"]], []).append(row)
    per_100m = {
        f"{index * bin_m:.0f}-{(index + 1) * bin_m:.0f}": {
            "images": len(part),
            "psnr_full": mean_metric(part, "psnr_full"),
        }
        for index, part in sorted(per_bin.items())
    }
    r2 = {"images": len(shifted), **{key: mean_metric(shifted, key) for key in keys}}
    return {"subsets": subsets, "per_100m": per_100m, "r2": r2}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm vào dòng lệnh."""
    from drive2sim.engine.workdir import Workdir

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument(
        "--model", action="append", required=True, help="<tên>=<thư mục ảnh render>"
    )
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--sky-masks", type=Path)
    parser.add_argument("--body-masks", type=Path)
    parser.add_argument("--box-masks", type=Path)
    parser.add_argument("--subset", action="append", default=["0-319", "0-463"])
    parser.add_argument("--bin-m", type=float, default=100.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    workdir = Workdir.from_env(args.workdir)
    split = workdir.load_split(args.scene, args.split)
    manifest_cameras = [c.camera_id for c in workdir.load_scene(args.scene).manifest.cameras]
    index_of = {camera: i for i, camera in enumerate(manifest_cameras)}
    names = sorted(
        {(int(f), f"{int(f):03d}_{index_of[c]}", c) for f, c in split.test if c in index_of}
    )
    ranges = {}
    for text in args.subset:
        low, high = text.split("-")
        ranges[text] = (int(low), int(high))
    positions = ego_positions(workdir.scene_dir(args.scene))
    result = {}
    for spec in args.model:
        label, _, directory = spec.partition("=")
        rows = evaluate_model(
            Path(directory), args.gt_dir, names, args.sky_masks, args.body_masks, args.box_masks
        )
        result[label] = summarize(rows, positions, ranges, split.test_only_cameras, args.bin_m)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"đã ghi {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
