"""Xuất ảnh render, ảnh thật và mặt nạ của các khung test của một run DriveStudio ra PNG.

File này chứa:
- ``frame_name``: tên file ảnh ``<khung 3 chữ số>_<chỉ số camera>.png``, đúng tên mà
  ``scripts/compare_long.py`` đọc.
- ``in_owned_range``: kiểm một khung có nằm trong đoạn mà chunk "sở hữu" không.
- ``export_run``: render từng ảnh test của run, ghi ``render/``, ``alpha/`` và tuỳ chọn ``gt/``,
  ``sky/``, ``dynamic/`` vào thư mục đích.
- ``main``: dòng lệnh ``python -m drive2sim.scripts.export_test_frames``.

``eval.standard`` chỉ ghi số đo, không ghi ảnh render của khung test, nên chấm chung nhiều model
trên cùng ảnh (``compare_long.py``, mục 6 của ``docs/experiments/long_drive_fullopt_vast.md``) cần
bước xuất này, chạy trên máy có GPU và checkpoint. Với model chia chunk, chạy một lần cho mỗi
chunk vào cùng thư mục đích với ``--owned <đầu> <cuối>`` (đoạn khung chunk sở hữu, tính bằng
``engine.chunked.owner_ranges``) để ghép các chunk thành một model. Ảnh lưu ở độ phân giải của
dataset khi train; ảnh render đã nhân mặt nạ hợp lệ như ``eval.standard`` (CONTRACTS mục 6.3).
``dynamic/`` là mặt nạ vật động của cảnh (xe, người), dùng thay vùng box 3D chiếu lên ảnh.

Chạy trong môi trường chính (PyTorch, gsplat); các import nặng đặt trong hàm.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Optional


def frame_name(frame: int, camera_index: int) -> str:
    """Tên file ảnh (không đuôi) của một khung và camera, như ``compare_long.py`` đọc.

    Args:
        frame: Chỉ số khung trong cảnh.
        camera_index: Vị trí của camera trong ``manifest.cameras``.

    Returns:
        Chuỗi dạng ``"045_0"``.
    """
    return f"{frame:03d}_{camera_index}"


def in_owned_range(frame: int, owned: Optional[tuple[int, int]]) -> bool:
    """Kiểm khung có nằm trong đoạn ``owned`` (tính cả hai đầu); ``None`` là mọi khung."""
    return owned is None or owned[0] <= frame <= owned[1]


def export_run(
    train_dir: Path,
    workdir: Path,
    out: Path,
    owned: Optional[tuple[int, int]],
    with_gt: bool,
) -> int:
    """Render các ảnh test của run và ghi PNG.

    Args:
        train_dir: Thư mục stage ``train.drivestudio`` của run.
        workdir: Thư mục làm việc chứa ``data/``, ``cache/``, ``runs/``.
        out: Thư mục đích (có ``render/``, ``alpha/``, và tuỳ chọn ``gt/``, ``sky/``,
            ``dynamic/``).
        owned: Đoạn khung ``(đầu, cuối)`` cần xuất; ``None`` là mọi khung test.
        with_gt: Ghi cả ảnh thật và mặt nạ (làm một lần, từ một trong các run).

    Returns:
        Số ảnh đã ghi.
    """
    import cv2
    import numpy as np
    import torch

    from drive2sim.scripts.pseudoview_finetune import Scene

    scene = Scene(train_dir, workdir, None)
    trainer, dataset = scene.trainer, scene.dataset
    start = int(scene.cfg.data.get("start_timestep", 0))
    trainer.set_eval()
    folders = ["render", "alpha"] + (["gt", "sky", "dynamic"] if with_gt else [])
    for folder in folders:
        (out / folder).mkdir(parents=True, exist_ok=True)

    def save(folder: str, name: str, array: "np.ndarray", is_color: bool) -> None:
        image = (np.clip(array, 0, 1) * 255).round().astype(np.uint8)
        if is_color:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out / folder / f"{name}.png"), image)

    written = 0
    downscale = trainer._get_downscale_factor()
    with torch.no_grad():
        for i in range(len(dataset.test_image_set)):
            image_infos, cam_infos = dataset.test_image_set.get_image(i, downscale)
            frame = start + int(image_infos["frame_idx"].flatten()[0])
            if not in_owned_range(frame, owned):
                continue
            for group in (image_infos, cam_infos):
                for key, value in group.items():
                    if isinstance(value, torch.Tensor):
                        group[key] = value.cuda(non_blocking=True)
            results = trainer(image_infos, cam_infos)
            rgb = torch.round(results["rgb"].clamp(0.0, 1.0) * 255.0) / 255.0
            valid = image_infos.get("valid_masks")
            if valid is not None:
                rgb = rgb * valid.bool()[..., None]
            name = frame_name(frame, int(cam_infos["cam_id"].flatten()[0]))
            save("render", name, rgb.cpu().numpy(), True)
            if "opacity" in results:
                save("alpha", name, results["opacity"][..., 0].clamp(0, 1).cpu().numpy(), False)
            if with_gt:
                pixels = image_infos["pixels"]
                if valid is not None:
                    pixels = pixels * valid.bool()[..., None]
                save("gt", name, pixels.cpu().numpy(), True)
                for key, folder in (("sky_masks", "sky"), ("dynamic_masks", "dynamic")):
                    if key in image_infos:
                        save(folder, name, image_infos[key].float().cpu().numpy(), False)
            written += 1
    (out / "export.json").write_text(
        json.dumps({"run": str(train_dir), "owned": owned, "images": written}), encoding="utf-8"
    )
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm vào dòng lệnh.

    Args:
        argv: Đối số dòng lệnh; mặc định lấy từ ``sys.argv``.

    Returns:
        Mã thoát (0 là thành công).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True, help="run_id của run DriveStudio")
    parser.add_argument("--workdir", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--owned", type=int, nargs=2, metavar=("DAU", "CUOI"))
    parser.add_argument("--gt", action="store_true", help="ghi cả ảnh thật và mặt nạ")
    args = parser.parse_args(argv)

    from drive2sim.engine.workdir import Workdir

    run_dir = Workdir(args.workdir).find_run(args.run_id)
    train_dir = run_dir / "d2s" / "stages" / "train.drivestudio"
    owned = tuple(args.owned) if args.owned else None
    count = export_run(train_dir, args.workdir, args.out, owned, args.gt)
    print(f"đã ghi {count} ảnh vào {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
