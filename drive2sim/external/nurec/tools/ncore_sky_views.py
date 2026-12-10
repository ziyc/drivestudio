"""(drive2sim) Ảnh bầu trời của Instant NuRec cho từng view chấm điểm, và công thức ghép.

    <python môi trường NuRec> ncore_sky_views.py <views.npz> <part00.sky.npz> --out <sky_views.npz>

Instant NuRec không ghi bầu trời vào PLY mà ghi riêng (``*.sky.npz``: cubemap 6 mặt, mask quan sát,
ma trận affine màu theo camera). Ảnh render từ PLY vì vậy có trời đen. Công thức của repo gốc
(``instant_nurec/predict/render_preview.py``): ``ghép = rgb + (1 - alpha) · trời``, rồi
``A[:, :3] · ghép + A[:, 3]`` (ISP của camera), kẹp [0, 1]; ``trời`` lấy bằng
``sample_sky_cubemap`` theo tia thế giới của pixel (khung ``ncore_world``, cùng khung với PLY).

File này tính ``trời`` cho mọi view của ``views.npz`` (do ``ncore_eval_export.py`` ghi; viewmat là
world → camera, OpenCV) và ghi ``sky``, ``affine`` để ``ncore_eval_render.py --sky-views`` ghép.
``pixel_rays`` hỗ trợ pinhole và fisheye Kannala-Brandt (``radial``) như ``ncore_eval_render.py``.
Phần numpy (``pixel_rays``, ``composite_sky``) không cần PyTorch; lấy mẫu cubemap dùng
``instant_nurec`` trong môi trường NuRec. Chưa kiểm định dạng khi có nhiều ``part*.sky.npz``.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def pixel_rays(
    viewmat: np.ndarray, K: np.ndarray, radial: np.ndarray, model: str, width: int, height: int
) -> np.ndarray:
    """Tia thế giới (vector đơn vị) của từng pixel, ``float32[H, W, 3]``.

    Args:
        viewmat: Ma trận 4×4 world → camera (OpenCV).
        K: Ma trận nội 3×3 (pixel; tâm pixel ở ``+0,5``).
        radial: Hệ số Kannala-Brandt ``k1..k4`` của camera fisheye (bỏ qua với pinhole).
        model: ``pinhole`` hoặc ``fisheye``.
        width: Chiều rộng ảnh, pixel.
        height: Chiều cao ảnh, pixel.
    """
    us, vs = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    x = (us - K[0, 2]) / K[0, 0]
    y = (vs - K[1, 2]) / K[1, 1]
    if model == "fisheye":
        r = np.sqrt(x * x + y * y)
        theta = r.copy()
        k = np.asarray(radial, dtype=np.float64)
        for _ in range(12):  # Newton: r = θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸)
            t2 = theta * theta
            poly = 1 + k[0] * t2 + k[1] * t2**2 + k[2] * t2**3 + k[3] * t2**4
            deriv = 1 + 3 * k[0] * t2 + 5 * k[1] * t2**2 + 7 * k[2] * t2**3 + 9 * k[3] * t2**4
            theta = theta - (theta * poly - r) / np.where(np.abs(deriv) < 1e-9, 1e-9, deriv)
        scale = np.sin(theta) / np.where(r < 1e-9, 1.0, r)
        camera = np.stack([x * scale, y * scale, np.cos(theta)], -1)
    else:
        camera = np.stack([x, y, np.ones_like(x)], -1)
    camera /= np.linalg.norm(camera, axis=-1, keepdims=True)
    c2w = np.linalg.inv(np.asarray(viewmat, dtype=np.float64))
    return (camera @ c2w[:3, :3].T).astype(np.float32)


def composite_sky(
    rgb: np.ndarray, alpha: np.ndarray, sky: np.ndarray, affine: np.ndarray
) -> np.ndarray:
    """``A · (rgb + (1 - alpha) · sky) + b`` kẹp [0, 1] (``composite_sky_and_affine`` của NuRec)."""
    composed = rgb + (1.0 - alpha[..., None]) * sky
    composed = composed @ affine[:, :3].T + affine[:, 3]
    return np.clip(composed, 0.0, 1.0).astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    """Điểm vào dòng lệnh: ghi ``sky`` (object, float16[H, W, 3] mỗi view) và ``affine``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("views")
    parser.add_argument("sky")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-side", type=int, default=1408)
    args = parser.parse_args(argv)

    import torch
    from instant_nurec.utils.cubemap import sample_sky_cubemap

    with np.load(args.views, allow_pickle=True) as npz:
        views = {key: npz[key] for key in npz.files}
    with np.load(args.sky, allow_pickle=True) as npz:
        cubemap = torch.from_numpy(npz["sky_cubemap"].astype(np.float32))
        affines = npz["affine_matrix"].astype(np.float32)
        sensor_ids = [str(s) for s in npz["affine_sensor_ids"]]
    skies = np.empty(len(views["camera"]), dtype=object)
    affine = np.zeros((len(views["camera"]), 3, 4), np.float32)
    for i, camera in enumerate(views["camera"]):
        camera = str(camera)
        if "image" in views:
            height, width = views["image"][i].shape[:2]
        else:  # view chase của ncore_render_chase.py --export-views: không có ảnh
            height, width = int(views["height"][i]), int(views["width"][i])
        scale = min(1.0, args.max_side / max(height, width))
        K = views["K"][i].astype(np.float64).copy()
        if scale < 1:
            width, height = int(width * scale), int(height * scale)
            K[:2] *= scale
        model = str(views["model"][i])
        rays = pixel_rays(views["viewmat"][i], K, views["radial"][i], model, width, height)
        with torch.no_grad():
            sky = sample_sky_cubemap(cubemap, torch.from_numpy(rays))
        skies[i] = sky.numpy().astype(np.float16)
        if camera in sensor_ids:
            affine[i] = affines[sensor_ids.index(camera)]
        else:
            print(f"CẢNH BÁO: {camera} không có affine trong file sky, dùng đơn vị", flush=True)
            affine[i] = np.concatenate([np.eye(3), np.zeros((3, 1))], 1)
    np.savez(args.out, sky=skies, affine=affine)
    print(f"wrote {args.out}: {len(skies)} views")
    return 0


if __name__ == "__main__":
    sys.exit(main())
