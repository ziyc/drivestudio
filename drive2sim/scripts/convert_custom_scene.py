"""CLI tiện ích chuyển cảnh dữ liệu tự thu sang định dạng cảnh chuẩn ``custom``.

Phần lõi nằm ở ``drive2sim/ingest/custom.py`` (để ``d2s scene ingest`` và Studio cùng gọi trực
tiếp). File này giữ giao diện dòng lệnh ``python -m drive2sim.scripts.convert_custom_scene`` và
xuất lại ``CameraInput``, ``FrameInput``, ``write_custom_scene``, ``convert_from_spec`` để các
script riêng của người dùng giữ nguyên tương thích. Xem ``docs/datasets/custom.md``.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from drive2sim.ingest.custom import (
    CAMERA_MODELS,
    CONVERTER,
    DATASET,
    CameraInput,
    CustomOptions,
    FrameInput,
    convert_from_spec,
    write_custom_scene,
)

__all__ = [
    "CAMERA_MODELS",
    "CONVERTER",
    "DATASET",
    "CameraInput",
    "CustomOptions",
    "FrameInput",
    "convert_from_spec",
    "main",
    "write_custom_scene",
]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Chạy công cụ chuyển dữ liệu tự thu từ file JSON mô tả (``--spec``)."""
    parser = argparse.ArgumentParser(
        description="Chuyển cảnh tự thu sang định dạng cảnh chuẩn custom của drive2sim"
    )
    parser.add_argument("--spec", type=Path, required=True, help="file JSON mô tả cảnh cần chuyển")
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("."),
        help="thư mục làm việc chứa data/ (mặc định là thư mục hiện tại)",
    )
    parser.add_argument("--scene-id", help="đặt lại scene_id thay cho giá trị trong spec")
    parser.add_argument(
        "--copy", action="store_true", help="chép file thay vì hard link (dùng khi khác phân vùng)"
    )
    parser.add_argument("--overwrite", action="store_true", help="ghi đè nếu cảnh đã tồn tại")
    args = parser.parse_args(argv)

    scene_dir, manifest, report = convert_from_spec(
        args.spec,
        args.workdir,
        scene_id_override=args.scene_id,
        copy_files=args.copy,
        overwrite=args.overwrite,
    )
    print(
        f"Đã ghi cảnh {manifest.scene_id} vào {scene_dir} "
        f"({len(manifest.cameras)} camera, {manifest.timeline.num_frames} khung, "
        f"lỗi={report.summary.errors}, cảnh báo={report.summary.warnings})."
    )
    return 0 if report.summary.errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
