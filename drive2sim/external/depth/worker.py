"""Worker suy depth đơn mắt cho ``init.depth`` theo giao thức job/result (CONTRACTS mục 9.1).

Chạy bằng Python của môi trường depth (``drive2sim.external.depth.depth_python``)::

    python -m drive2sim.external.depth.worker --job job.json --result result.json

``job.params`` gồm:
- ``backend``: tên trong ``backends.BACKENDS``;
- ``items``: danh sách ``{"key": "<khung:03d>_<chỉ số camera>", "image": <đường dẫn ảnh>}``,
  đường dẫn tương đối với ``D2S_WORKDIR`` (hoặc tuyệt đối);
- ``output_max_side``: cạnh dài nhất của bản depth ghi ra (pixel), để artifact nhỏ;
- ``device`` (``auto``, ``cuda``, ``cpu``) và ``fake_value`` (chỉ backend ``fake``).

Kết quả: ``<output_dir>/depth_raw/<key>.npy`` (``float16``, mét, ``h×w`` sau khi co) và
``depth_raw/index.json`` (``{key: [h, w]}``, cùng ``backend``, ``model_id``, ``peak_vram_mb``).
Tiến độ in ra stdout dạng một JSON mỗi dòng (``event: progress``). Lỗi vẫn ghi ``result.json``
``status: failed``.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from drive2sim.core import files
from drive2sim.core.schema import SCHEMA_VERSIONS, ErrorInfo, JobResult, JobSpec

STAGE_ID = "init.depth"
RAW_DIR = "depth_raw"
RAW_INDEX = "index.json"


def _emit(event: dict) -> None:
    """In một sự kiện JSON ra stdout (một dòng)."""
    sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _resize_shape(height: int, width: int, max_side: int) -> tuple[int, int]:
    """Kích thước sau khi co để cạnh dài nhất không quá ``max_side`` (giữ tỉ lệ)."""
    scale = min(1.0, max_side / max(height, width))
    return max(1, round(height * scale)), max(1, round(width * scale))


def _resolve(root: Path, path: str) -> Path:
    """Đường dẫn ảnh: tuyệt đối giữ nguyên, tương đối tính từ ``root``."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def run_job(job: JobSpec, root: Path, out: Path) -> int:
    """Suy depth cho mọi ảnh của job, ghi ``depth_raw/``.

    Returns:
        VRAM cao nhất (megabyte), 0 nếu chạy CPU.
    """
    import numpy as np
    from PIL import Image

    from drive2sim.external.depth.backends import BACKENDS, load_backend

    params = job.params
    name = str(params.get("backend", ""))
    backend = load_backend(
        name, str(params.get("device", "auto")), float(params.get("fake_value", 10.0))
    )
    items = list(params.get("items", []))
    max_side = int(params.get("output_max_side", 640))
    raw = out / RAW_DIR
    raw.mkdir(parents=True, exist_ok=True)
    shapes: dict[str, list[int]] = {}
    for index, item in enumerate(items):
        image = np.asarray(Image.open(_resolve(root, str(item["image"]))).convert("RGB"))
        depth = np.asarray(backend.predict(image), dtype=np.float32)
        height, width = _resize_shape(depth.shape[0], depth.shape[1], max_side)
        if (height, width) != depth.shape:
            depth = np.asarray(
                Image.fromarray(depth, mode="F").resize((width, height), Image.BILINEAR),
                dtype=np.float32,
            )
        np.save(raw / f"{item['key']}.npy", depth.astype(np.float16))
        shapes[str(item["key"])] = [height, width]
        _emit(
            {
                "event": "progress",
                "fraction": (index + 1) / max(1, len(items)),
                "message": f"depth {index + 1}/{len(items)}",
            }
        )
    peak = _peak_vram_mb()
    index_data = {
        "backend": name,
        "model_id": BACKENDS[name].model_id,
        "peak_vram_mb": peak,
        "shapes": shapes,
    }
    (raw / RAW_INDEX).write_text(json.dumps(index_data, indent=1), encoding="utf-8")
    return peak


def _peak_vram_mb() -> int:
    """VRAM cao nhất PyTorch đã cấp phát (MB); 0 nếu không có PyTorch hoặc CUDA."""
    try:
        import torch
    except ImportError:
        return 0
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.max_memory_allocated() / (1 << 20))


def execute(job_path: Path, result_path: Path, root: Path) -> None:
    """Kiểm job, chạy, và luôn ghi ``result.json`` (kể cả khi lỗi)."""
    job = files.load(job_path, JobSpec)
    start = time.monotonic()
    shared = {"schema_version": SCHEMA_VERSIONS["result"], "job_id": job.job_id}
    try:
        if job.kind != "stage" or job.stage_id != STAGE_ID or job.env != "depth":
            raise ValueError("loại job depth chưa được hỗ trợ")
        if Path(job.output_dir).is_absolute() or ".." in Path(job.output_dir).parts:
            raise ValueError("đường dẫn job phải tương đối với workdir")
        out = root / job.output_dir
        if out.resolve() != result_path.resolve().parent:
            raise ValueError("thư mục kết quả khác thư mục stage")
        peak = run_job(job, root, out)
    except Exception as exc:
        files.dump(
            JobResult(
                **shared,
                status="failed",
                duration_s=time.monotonic() - start,
                peak_vram_mb=0,
                error=ErrorInfo(code="stage_failed", message=f"worker depth gặp lỗi: {exc}"),
            ),
            result_path,
        )
        raise
    files.dump(
        JobResult(
            **shared,
            status="succeeded",
            outputs={"depth": job.output_dir},
            duration_s=time.monotonic() - start,
            peak_vram_mb=peak,
        ),
        result_path,
    )


def main() -> None:
    """Đọc đường dẫn job/result và chạy trong ``D2S_WORKDIR``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    execute(args.job, args.result, Path(os.environ["D2S_WORKDIR"]))


if __name__ == "__main__":
    main()
