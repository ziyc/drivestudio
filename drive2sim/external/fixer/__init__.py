"""Fixer (NVIDIA, Difix3D+ trên Cosmos 0,6B): vá ảnh render của cảnh Gaussian.

File này chứa:
- ``fixer_home``, ``fixer_python``: chỗ cài Fixer (``D2S_FIXER_HOME``, mặc định
  ``~/.cache/drive2sim/fixer``, do ``envs/install_fixer.sh`` dựng) và python của venv riêng.
- ``fixer_command``: câu lệnh vá mọi ảnh của một thư mục (script gốc, hoặc vòng lặp chọn kiểu
  số khi truyền ``dtype``, cho GPU không có bf16 như T4).

Fixer chạy trong venv riêng (torch 2.6, cosmos-predict2 1.0.9), không dùng container của NVIDIA:
``te_shim/`` thay Transformer Engine (cần biên dịch CUDA) bằng PyTorch, và ``run_fixer.py`` thay
phần text encoder không dùng tới. ``train.nurec_refine`` và ``render.novel`` gọi nó khi
``fixer: true``.
Xem docs/methods/fixer.md.
"""

import os
from pathlib import Path
from typing import Optional

PACKAGE_DIR = Path(__file__).resolve().parent
RUNNER = PACKAGE_DIR / "run_fixer.py"


def fixer_home() -> Path:
    """Thư mục cài Fixer: ``$D2S_FIXER_HOME`` hoặc ``~/.cache/drive2sim/fixer``."""
    return Path(os.environ.get("D2S_FIXER_HOME", "~/.cache/drive2sim/fixer")).expanduser()


def fixer_python() -> Path:
    """Python của venv Fixer.

    Raises:
        RuntimeError: Fixer chưa được cài (thiếu venv hoặc weights).
    """
    python = fixer_home() / "venv" / "bin" / "python"
    weights = fixer_home() / "src" / "models" / "pretrained" / "pretrained_fixer.pkl"
    if not python.is_file() or not weights.is_file():
        raise RuntimeError(
            f"chưa cài Fixer ở {fixer_home()}: cài ở trang Thư viện của Studio (mục Fixer), "
            "`d2s libraries install env-fixer` hoặc `bash envs/install_fixer.sh` (cần GPU NVIDIA)"
        )
    return python


def fixer_command(
    input_dir: Path, output_dir: Path, timestep: int = 250, dtype: Optional[str] = None
) -> list[str]:
    """Câu lệnh vá mọi ảnh PNG/JPG của ``input_dir`` vào ``output_dir`` (cùng tên).

    Args:
        input_dir: Thư mục ảnh render.
        output_dir: Thư mục ghi ảnh đã vá.
        timestep: Bước nhiễu của diffusion một bước (Fixer khuyên 250).
        dtype: ``None`` chạy script gốc của Fixer (bf16, ``torch.compile``; GPU từ Ampere).
            ``auto``, ``bf16``, ``fp16``, ``fp32``: chạy vòng lặp của ``run_fixer.py`` không
            ``torch.compile``; ``auto`` chọn bf16 nếu GPU hỗ trợ, không thì fp16 rồi fp32 khi ảnh
            đầu ra NaN. Ghi ``fixer_run.json`` vào ``output_dir``.
    """
    command = [
        str(fixer_python()), "-u", str(RUNNER), "--home", str(fixer_home()),
        "--input", str(input_dir), "--output", str(output_dir), "--timestep", str(timestep),
    ]  # fmt: skip
    if dtype is None:
        return command + ["--batch_size", "1"]
    return command + ["--dtype", dtype]
