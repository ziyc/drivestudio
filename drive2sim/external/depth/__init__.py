"""Ước lượng độ sâu đơn mắt (G2, ``init.depth``) chạy trong môi trường riêng qua ``d2s-worker``.

File này chứa:
- ``depth_dir``, ``depth_python``: chỗ cài môi trường depth (``D2S_DEPTH_DIR``, mặc định
  ``~/.cache/drive2sim/depth``, do ``envs/install_depth.sh`` dựng) và Python của venv đó
  (``D2S_DEPTH_PYTHON`` đặt thẳng, ví dụ khi test dùng Python hiện tại với backend giả).
- ``WORKER_ENV``: biến môi trường cho tiến trình worker.

Backend (``backends.py``) chạy trong venv riêng vì cần ``transformers`` mới (Depth Anything V2
metric có từ 4.45), còn môi trường chính chốt bản cũ cho SegFormer của DriveStudio. Stage
``init.depth`` (``drive2sim/stages/init/depth.py``) ghi ``job.json``, chạy
``python -m drive2sim.external.depth.worker`` bằng Python của venv này, đọc ``result.json``
(CONTRACTS mục 9.1), rồi hợp nhất depth thành điểm 3D ở môi trường chính.
"""

import os
from pathlib import Path

DEPTH_DIR_ENV = "D2S_DEPTH_DIR"
DEPTH_PYTHON_ENV = "D2S_DEPTH_PYTHON"
WORKER_ENV_NAME = "depth"
# Lưu weights trong thư mục môi trường để người dùng có thể quản lý dung lượng riêng.
HF_SUBDIR = "hf"
WORKER_ENV: dict[str, str] = {"TOKENIZERS_PARALLELISM": "false"}


def depth_dir() -> Path:
    """Thư mục cài môi trường depth: ``$D2S_DEPTH_DIR`` hoặc ``~/.cache/drive2sim/depth``."""
    default = Path.home() / ".cache" / "drive2sim" / "depth"
    return Path(os.environ.get(DEPTH_DIR_ENV, default)).expanduser()


def depth_python() -> Path:
    """Python của worker depth: ``$D2S_DEPTH_PYTHON`` nếu có, không thì ``<thư mục cài>/.venv``.

    Raises:
        RuntimeError: Nếu môi trường chưa được cài.
    """
    override = os.environ.get(DEPTH_PYTHON_ENV)
    if override:
        return Path(override).expanduser()
    python = depth_dir() / ".venv" / "bin" / "python"
    if not python.is_file():
        raise RuntimeError(
            f"chưa cài môi trường depth ở {depth_dir()}: chạy `bash envs/install_depth.sh` "
            "(hoặc `d2s libraries install env-depth`), hoặc đặt D2S_DEPTH_PYTHON"
        )
    return python


def worker_environment() -> dict[str, str]:
    """Biến môi trường cho tiến trình worker: cache Hugging Face trong thư mục cài.

    ``HF_HOME`` đã đặt sẵn (ví dụ trên Kaggle) thì giữ nguyên.
    """
    env = dict(WORKER_ENV)
    env["HF_HOME"] = os.environ.get("HF_HOME", str(depth_dir() / HF_SUBDIR))
    return env
